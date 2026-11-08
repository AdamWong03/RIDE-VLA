"""pi0.5 (PI05) instantiation of the RIDE-VLA / ECSD training recipe.

Why this is a separate framework rather than a ``base_vlm`` swap
---------------------------------------------------------------
``IntentVLA`` assumes the GR00T decomposition: a Qwen VLM produces a *memory*
tensor (latent ``<|action_i|>`` queries + visual tokens) that a DiT action head
consumes through **cross attention**.  pi0.5 has no such decomposition -- the
PaliGemma prefix and the Gemma action expert run one **shared, joint** attention
stack layer by layer (``PI0.forward_shared_gemma_layer``), and there is no
cross-attention module to attach ECSD's evidence recorder to.

The port therefore keeps the recipe and moves only the evidence locus:

    Qwen + GR00T (IntentVLA)      pi0.5 (this module)
    --------------------------    ------------------------------------------
    memory = action queries +     prefix = SigLIP image tokens + prompt
      expanded visual tokens      suffix = state/action expert tokens
    evidence = cross-attn output  evidence = action-expert (suffix) hidden
      at action positions in        states *after attention* in the last N
      the last N DiT blocks         shared Gemma layers

Everything else is model agnostic and reused verbatim:

* EMA teacher = frozen full-policy copy (PaliGemma + action expert).  A teacher
  that is only a VLM copy cannot be distilled for a joint-attention policy,
  because the student's action expert consumes VLM states *inside* the same
  layers.
* Pair-task-preserving perturbations (:mod:`ride_vla.frameworks.ride_perturbation`):
  the teacher sees the clean pair, the student sees the perturbed pair.  Robot
  state and action labels are never perturbed.
* One shared flow sample (noise, time, action target) per step, so teacher and
  student are compared at the *same* point of the probability-flow path.  pi0.5
  uses the opposite time convention from GR00T (``x_t = t*noise + (1-t)*action``
  vs. ``x_t = (1-t)*noise + t*action``); the shared sample is produced by the
  upstream ``action_head.prepare_flow_targets`` sampler, never re-derived here.
* Cosine evidence distillation with a warmup ramp, teacher detached.

Deliberate deviations from upstream StarVLA PI05 are documented in
``docs/PI05.md`` (discrete state input on, action horizon matched to the data
chunk, teacher out of the optimizer via ``freeze_modules: ecsd_teacher``).
"""

from __future__ import annotations

import contextlib
import copy
import os
import time as _time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.VLM4A.PI0 import (
    JOINT_ATTN,
    PI0,
    _norm,
    joint_layers_impl,
    joint_rope,
    make_joint_mask,
)
from starVLA.model.framework.VLM4A.PI05 import PI05

from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch

from ride_vla.frameworks.ecsd_core import ema_update_modules, evidence_distillation_loss
from ride_vla.frameworks.ride_perturbation import PairedPerturbationSampler

logger = initialize_overwatch(__name__)

TRAIN_VARIANTS = frozenset({"base", "aug_only", "output_consistency", "ecsd", "paired_flow_sd", "certified_sd"})

#: Sentinel for "not resolved yet" so ``None`` can keep meaning "no real-dim restriction".
_UNSET = object()


def _self_distillation_weight(train_variant: str, sd_cfg) -> float:
    """Resolve ``framework.self_distillation.weight``, refusing to invent one.

    ``null`` is the documented "not calibrated yet" state, and a formal run must not
    start from a guessed number: the weight is sized once from a measured
    ``distill_grad_ratio`` (docs/PAIRED_FLOW_SD.md §Calibration). ``0.0`` is the
    explicit way to run the dual-view FM arm without the consistency term.
    """
    declared = sd_cfg.get("weight", None)
    if train_variant == "paired_flow_sd" and declared is None:
        raise ValueError(
            "train_variant=paired_flow_sd requires framework.self_distillation.weight, and it "
            "is null on purpose: the value comes from one gradient-scale calibration (run with "
            "weight: 0.0 and calibrate_grad_ratio_steps: 50, read distill_grad_ratio, then pick "
            "the weight). Guessing it here would make the run unauditable."
        )
    weight = 0.0 if declared is None else float(declared)
    if weight < 0:
        raise ValueError(f"self_distillation.weight must be >= 0, got {weight}")
    return weight

#: Where the distilled "evidence" is read from inside the shared joint stack.
#: ``hidden``            – the action-expert hidden state after the layer (original ECSD).
#: ``visual_attention``  – the visual columns' contribution to the action rows after
#:                         that stream's ``o_proj`` (see ``PI0.joint_attention``).
EVIDENCE_SOURCES = frozenset({"hidden", "visual_attention"})


class _PolicyView:
    """Run upstream PI0 helpers against an arbitrary ``(vlm, action_head)`` pair.

    ``PI0.forward_shared_gemma_layer`` / ``PI0.embed_prefix`` only touch
    ``self.vlm`` and ``self.action_head``, so an unbound call with this proxy as
    ``self`` executes the *exact* upstream layer code for the frozen EMA teacher
    as well as for the student.  Copying that code would let the teacher path
    drift away from the student path -- the distiller would then be measuring a
    layer mismatch instead of perturbation robustness.
    """

    __slots__ = ("vlm", "action_head")

    def __init__(self, vlm: nn.Module, action_head: nn.Module):
        self.vlm = vlm
        self.action_head = action_head


def _joint_forward_with_evidence(
    view: _PolicyView,
    *,
    prefix_embs: torch.Tensor,
    suffix_embs: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.LongTensor,
    adarms_cond: torch.Tensor | None,
    record_layers: frozenset[int] | set[int] = frozenset(),
    evidence_mode: str = "hidden",
    visual_tokens: int = 0,
    action_horizon: int = 0,
    group_bounds: tuple[int, ...] | None = None,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
    """Upstream joint prefix+suffix stack, optionally returning per-layer suffix states.

    Returns ``(suffix_out, evidence)``. With ``evidence_mode="hidden"`` (the original
    ECSD locus) each evidence tensor is the action-expert hidden state *after* the
    attention + MLP residual of the requested layers, i.e. the states that later
    become the flow-matching velocity. With ``evidence_mode="visual_attention"`` each
    tensor is instead what the *visual columns alone* of the same joint attention
    contribute to the action rows, after that stream's ``o_proj`` — the pi0.5 analogue
    of "vision reaching the action expert" rather than the full hidden state.
    """
    models = [view.vlm.language_model, view.action_head.model]
    streams = [prefix_embs, suffix_embs]
    conds = [None, adarms_cond]
    num_layers = int(view.vlm.config.text_config.num_hidden_layers)

    # cos/sin depend only on position_ids: hoist them out of the 18-layer loop.
    rope = joint_rope(view.vlm.language_model.rotary_emb, prefix_embs, position_ids)
    streams, evidence, masses = joint_layers_impl()(
        view,
        models,
        streams,
        conds,
        attention_mask,
        position_ids,
        rope,
        record_layers,
        evidence_mode,
        visual_tokens,
        action_horizon,
        group_bounds,
    )
    suffix_out, _ = _norm(models[1].norm, streams[1], conds[1])
    return suffix_out, tuple(evidence), tuple(masses)


def _mixture_action_dim(data_mix: str | None) -> int | None:
    """Width of the action vector the registered dataset mixture emits, if known.

    The registered ``DataConfig.action_keys`` *are* the action space: they decide
    which channels the normalization transform writes, and therefore what
    ``policy_norm_processor.unapply_actions`` expects back.  Reading the width
    from there keeps this correct for whichever embodiment the mixture names
    (7 for LIBERO's x/y/z/roll/pitch/yaw/gripper) instead of hard-coding it.
    """
    if not data_mix:
        return None
    try:
        from starVLA.dataloader.gr00t_lerobot.registry import (
            DATASET_NAMED_MIXTURES,
            ROBOT_TYPE_CONFIG_MAP,
        )
    except Exception as exc:  # pragma: no cover - environment/import failures
        logger.warning(
            f"[PI05Intent] could not import the data registry ({exc}); "
            "predict_action will keep pi0.5's padded action width."
        )
        return None

    mixture = DATASET_NAMED_MIXTURES.get(str(data_mix))
    if not mixture:
        logger.warning(
            f"[PI05Intent] data mix {data_mix!r} is not registered; "
            "predict_action will keep pi0.5's padded action width."
        )
        return None

    widths = set()
    for _dataset, _weight, robot_type in mixture:
        keys = getattr(ROBOT_TYPE_CONFIG_MAP.get(robot_type), "action_keys", None)
        if keys:
            widths.add(len(keys))
    if len(widths) > 1:
        # Slicing one width would corrupt the others, so refuse to guess.
        logger.warning(
            f"[PI05Intent] data mix {data_mix!r} mixes action widths {sorted(widths)}; "
            "set framework.action_dim_output explicitly."
        )
        return None
    return widths.pop() if widths else None


@FRAMEWORK_REGISTRY.register("PI05Intent")
@FRAMEWORK_REGISTRY.register("Pi05Intent")
class PI05Intent(PI05):
    """pi0.5 policy trained with the RIDE-VLA paired-perturbation self-distillation recipe.

    ``train_variant``:
        ``base``               – clean input, flow-matching action loss only.
        ``aug_only``           – perturbed input, action loss only (same sampler).
        ``output_consistency`` – clean + perturbed, velocity MSE between them
                                 (no EMA teacher, no representation target).
                                 Historical: the clean branch runs under
                                 ``torch.no_grad()``, so its FM term is a constant and
                                 the clean branch never trains. Superseded by
                                 ``paired_flow_sd``.
        ``ecsd``               – clean EMA full-policy teacher + perturbed student,
                                 cosine evidence distillation on action-expert states.
        ``paired_flow_sd``     – clean + perturbed, *both* with real action supervision
                                 and gradients, plus a one-sided stop-gradient
                                 consistency term on the real action channels. No
                                 teacher copy, no EMA, no new parameters. See
                                 ``docs/PAIRED_FLOW_SD.md``.

    Config keys (all optional, defaults below):
        ``framework.train_variant``                  – see above, default ``ecsd``
        ``framework.w_action_student``               – default 1.0
        ``framework.w_action_teacher``               – default 0.3 (output_consistency only)
        ``framework.w_distill``                      – default 0.5 (unused: ecsd distills at
                                                       ``ecsd.distill_weight`` like ECSD)
        ``framework.w_output_consistency``           – default 0.5
        ``framework.ema_decay_init`` / ``_final``    – default 0.99 / 0.9995
        ``framework.ema_rampup_steps``               – default 5000
        ``framework.ecsd.evidence_layers``           – default 2 (last N shared layers)
        ``framework.ecsd.evidence_source``           – ``hidden`` (default, action-expert
                                                       hidden states) or ``visual_attention``
                                                       (visual columns' contribution to the
                                                       action rows, after ``o_proj``)
        ``framework.ecsd.distill_weight``            – default 0.5
        ``framework.ecsd.distill_warmup_steps``      – default 1000
        ``framework.perturbation``                   – see PairedPerturbationSampler
        ``framework.paraphrase_bank``                – verified paraphrase bank path
        ``framework.self_distillation``              – paired_flow_sd knobs: ``weight``
                                                       (required; ``null`` refuses to
                                                       guess), ``joint_batch`` (default
                                                       true), ``real_action_dim``
                                                       (default: derived from the data
                                                       mix), ``calibrate_grad_ratio_steps``
        ``framework.action_dim_output``              – unpadded action width returned by
                                                       ``predict_action``; default: derived from
                                                       the registered ``data_mix``
    """

    # ``PI0._init_runtime_config`` writes this into ``config.framework.name`` and the
    # trainer saves that config next to every checkpoint. Inheriting "PI05" from the
    # upstream class would make a saved run rebuild as plain PI05 on reload -- a class
    # with no EMA teacher -- and then reject its own checkpoint's `ecsd_teacher.*`
    # entries. Keeping the registry name makes checkpoints self-describing.
    model_name = "PI05Intent"

    def __init__(self, config=None, **kwargs):
        super().__init__(config=config, **kwargs)
        fw = self.config.framework

        # Must run before the teacher copy so both policies share one dtype layout.
        self._align_adarms_precision()

        self.train_variant = str(fw.get("train_variant", "ecsd")).lower()
        assert self.train_variant in TRAIN_VARIANTS, (
            f"Unknown train_variant: {self.train_variant}. Expected one of: {sorted(TRAIN_VARIANTS)}"
        )
        logger.info(f"[PI05Intent] train_variant = {self.train_variant}")

        # ----- loss weights -----
        self.w_action_student = float(fw.get("w_action_student", 1.0))
        self.w_action_teacher = float(fw.get("w_action_teacher", 0.3))
        self.w_distill = float(fw.get("w_distill", 0.5))
        self.w_output_consistency = float(fw.get("w_output_consistency", 0.5))

        # ----- paired-flow self-distillation (train_variant=paired_flow_sd) -----
        sd_cfg = fw.get("self_distillation", {}) or {}
        self.sd_weight = _self_distillation_weight(self.train_variant, sd_cfg)
        # One forward over [clean; perturbed] instead of two: identical parameters by
        # construction, one compiled graph invocation, one output-buffer lifetime.
        self.sd_joint_batch = bool(sd_cfg.get("joint_batch", True))
        self._sd_real_dim_override = sd_cfg.get("real_action_dim", None)
        self._sd_real_dim_cache = _UNSET
        self.sd_calib_steps = int(sd_cfg.get("calibrate_grad_ratio_steps", 0))
        self._sd_calib_left = self.sd_calib_steps
        self._sd_calib_disabled = False
        self._pfsd_steps = 0
        if self.train_variant == "paired_flow_sd":
            logger.info(
                f"[PI05Intent] paired_flow_sd: weight = {self.sd_weight}, "
                f"joint_batch = {self.sd_joint_batch}, "
                f"grad-ratio calibration steps = {self.sd_calib_steps}"
            )
        elif self.train_variant == "output_consistency":
            logger.warning(
                "[PI05Intent] train_variant=output_consistency evaluates the clean branch under "
                "torch.no_grad(), so its flow-matching term contributes no gradient and the "
                "clean branch never trains. This is the historical variant kept for "
                "reproducibility; train_variant=paired_flow_sd is the corrected objective "
                "(docs/PAIRED_FLOW_SD.md)."
            )

        # ----- evidence locus: last N shared Gemma layers -----
        ecsd_cfg = fw.get("ecsd", {}) or {}
        self.evidence_layers = int(ecsd_cfg.get("evidence_layers", 2))
        num_layers = int(self.vlm.config.text_config.num_hidden_layers)
        if self.evidence_layers < 1 or self.evidence_layers > num_layers:
            raise ValueError(
                f"ecsd.evidence_layers must be in [1, {num_layers}], got {self.evidence_layers}"
            )
        self._record_layers = frozenset(range(num_layers - self.evidence_layers, num_layers))
        self.distill_weight = float(ecsd_cfg.get("distill_weight", 0.5))
        self.distill_warmup = int(ecsd_cfg.get("distill_warmup_steps", 1000))

        # ----- what exactly is distilled at the evidence locus -----
        self.evidence_mode = str(ecsd_cfg.get("evidence_source", "hidden")).lower()
        if self.evidence_mode not in EVIDENCE_SOURCES:
            raise ValueError(
                f"ecsd.evidence_source must be one of {sorted(EVIDENCE_SOURCES)}, got {self.evidence_mode!r}"
            )
        if self.evidence_mode == "visual_attention" and JOINT_ATTN != "eager":
            # Slicing a visual-only re-normalised softmax would report a contribution
            # the model never computes, so the recording layers always run the eager
            # (upstream) softmax. Say so, because that makes those two layers take a
            # different attention kernel than the other sixteen.
            logger.warning(
                f"[PI05Intent] ecsd.evidence_source=visual_attention forces the eager attention path "
                f"on evidence layers {sorted(self._record_layers)} even though PI05_JOINT_ATTN={JOINT_ATTN}."
            )
        logger.info(
            f"[PI05Intent] evidence layers = {sorted(self._record_layers)} "
            f"(={self.evidence_mode}), distill_weight = {self.distill_weight}, "
            f"warmup = {self.distill_warmup}"
        )
        # ECSD's visual-token memory budget has no pi0.5 counterpart: the prefix
        # already runs joint attention with the action expert, so every visual
        # token is reachable by every action token.
        if ecsd_cfg.get("visual_budget") is not None:
            logger.info("[PI05Intent] ecsd.visual_budget is ignored on pi0.5 (joint attention, no memory tensor).")

        # ----- EMA teacher (only for distillation) -----
        self.ema_decay_init = float(fw.get("ema_decay_init", 0.99))
        self.ema_decay_final = float(fw.get("ema_decay_final", 0.9995))
        self.ema_rampup_steps = int(fw.get("ema_rampup_steps", 5000))
        # Registered so the ramp survives checkpointing and so the teacher is
        # excluded from the optimizer through ``freeze_modules: ecsd_teacher``.
        self.register_buffer("ecsd_ema_step", torch.zeros((), dtype=torch.long))
        # The teacher is a copy of the *randomly initialised* student: the pi0.5
        # weights are loaded later by the trainer (``trainer.pretrained_checkpoint``
        # -> ``TrainerUtils.load_pretrained_backbones``), which only touches the
        # student's keys. This flag drives a one-shot resync on the first forward so
        # the student is never distilled towards a random-init teacher. It is a
        # buffer, so a resumed run does not clobber the EMA-updated teacher.
        self.register_buffer("teacher_ready", torch.zeros((), dtype=torch.long))

        self.ecsd_teacher = None
        certified_cfg = dict((fw.get("physical_state", {}) or {}).get("certified", None) or {})
        self.certified_teacher_velocity = bool(certified_cfg.get("teacher_velocity", True))
        self._certified_steps = 0
        if self.train_variant == "ecsd" or (
            self.train_variant == "certified_sd" and self.certified_teacher_velocity
        ):
            teacher = nn.ModuleDict(
                {
                    "vlm": copy.deepcopy(self.vlm),
                    "action_head": copy.deepcopy(self.action_head),
                }
            )
            teacher.requires_grad_(False)
            teacher.eval()
            self.ecsd_teacher = teacher
            logger.info("[PI05Intent] EMA full-policy teacher initialized (PaliGemma + action expert).")

        # ----- paired, task-preserving perturbations -----
        self.perturb_sampler = PairedPerturbationSampler(
            config=fw.get("perturbation", None),
            paraphrase_bank=fw.get("paraphrase_bank", None),
        )
        self.latest_perturbation_meta: List[dict] = []
        self._perturb_batches_seen = 0

        # ----- Level-1 (physical state) sampling: off unless asked for -----
        # Deliberately lazy: building it starts one simulator thread per task, which must
        # not happen at instantiation time (every DDP rank builds its own, and a rank that
        # never runs a forward would hold an EGL context for nothing).
        self._physical_state_cfg = dict(fw.get("physical_state", {}) or {})
        self.online_state_share = float(self._physical_state_cfg.get("share", 0.0) or 0.0)
        if not 0.0 <= self.online_state_share <= 1.0:
            raise ValueError(
                f"physical_state.share must be in [0, 1], got {self.online_state_share}"
            )
        self.online_states = None
        self._online_states_error: Optional[str] = None
        if self.online_state_share > 0 and self.train_variant in ("paired_flow_sd", "certified_sd"):
            logger.info(
                f"[PI05Intent] physical_state: share={self.online_state_share}, mix="
                f"{self._physical_state_cfg.get('mix', {'robot_init': 0.5, 'object_layout': 0.5})}"
            )
        elif self.online_state_share > 0:
            # Serving and evaluation build with `train_variant=base`, and they inherit the
            # run's config -- which carries the share. Raising here killed all eight eval
            # servers of the first cached arm with "only wired for paired_flow_sd", so the
            # share is inert outside training instead: only the paired-flow forward path
            # ever asks for the sampler.
            logger.info(
                f"[PI05Intent] physical_state.share={self.online_state_share} is inert for "
                f"train_variant={self.train_variant} (no generated samples at inference)"
            )

    # --------------------------------------------------------------- teacher
    @torch.no_grad()
    def _sync_teacher_from_student(self) -> None:
        """One-shot: make the teacher a copy of the (now pretrained) student.

        Loading order forces this: ``PI0.__init__`` builds the teacher as a copy of a
        randomly initialised student, and the pi0.5 weights arrive afterwards via the
        trainer's ``pretrained_checkpoint`` load, which only sees student keys.
        Without the resync the distilled target would be random weights for the first
        hundreds of steps (exactly while ``ecsd.distill_warmup_steps`` ramps in).
        """
        if self.ecsd_teacher is None or int(self.teacher_ready.item()) != 0:
            return
        self.ecsd_teacher["vlm"].load_state_dict(self.vlm.state_dict())
        self.ecsd_teacher["action_head"].load_state_dict(self.action_head.state_dict())
        self.ecsd_teacher.eval()
        self.teacher_ready.fill_(1)
        logger.info("[PI05Intent] EMA teacher initialised from the loaded student weights.")

    @classmethod
    def _load_checkpoint_state_dict(cls, checkpoint_path):
        """Load with ``mmap`` so untouched tensors are never read off disk.

        An ECSD checkpoint stores the student *and* the frozen EMA teacher (16.5 GiB at
        bf16). Evaluation only ever needs the student, and ``ride_vla.serve`` builds with
        ``train_variant=base``, so the teacher's ~8 GiB are pure load latency on a
        network filesystem: mmap turns that into pages nobody faults in.
        """
        from pathlib import Path

        path = cls._resolve_checkpoint_path(checkpoint_path)
        if str(path).endswith(".safetensors"):
            return super()._load_checkpoint_state_dict(checkpoint_path)
        state_dict = torch.load(Path(path), map_location="cpu", mmap=True)
        if isinstance(state_dict, dict):
            for key in ("state_dict", "model_state_dict", "module", "model"):
                if key in state_dict and isinstance(state_dict[key], dict):
                    state_dict = state_dict[key]
                    break
        return state_dict

    def load_pretrained_checkpoint(self, checkpoint_path, reload_modules: str | None = None):
        """Load pi0.5 weights, then resync the teacher (covers non-trainer callers)."""
        model = super().load_pretrained_checkpoint(checkpoint_path, reload_modules=reload_modules)
        self._sync_teacher_from_student()
        return model

    # ------------------------------------------------------------------ mode
    def train(self, mode: bool = True):
        # The frozen teacher must never inherit dropout/BN train mode from the
        # student: teacher and student would then see different functions.
        super().train(mode)
        if self.ecsd_teacher is not None:
            self.ecsd_teacher.eval()
        return self

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _as_image_list(image) -> List[Image.Image]:
        images = to_pil_preserve(image)
        if isinstance(images, tuple):
            images = list(images)
        elif not isinstance(images, list):
            images = [images]
        return images

    def _online_state_sampler(self):
        """Build (once) the Level-1 sampler, or return ``None`` when the arm is off.

        Failing loudly is the point: a silently absent pool would leave the configured share
        unfilled and the run would look exactly like one that never asked for generated
        samples (docs/PAIRED_FLOW_SD.md §2.5).
        """
        if getattr(self, "online_state_share", 0.0) <= 0:
            return None
        if self.online_states is not None:
            return self.online_states
        if self._online_states_error is not None:
            raise RuntimeError(self._online_states_error)
        try:
            from ride_vla.data.online_state_sampler import build_sampler

            datasets = self.config.datasets.vla_data
            cfg = self._physical_state_cfg
            cache_dir = str(cfg.get("cache", None) or "")
            # Every rank builds its own pool, so each needs its own EGL device: MuJoCo reads
            # MUJOCO_EGL_DEVICE_ID once, when the first context is created, and eight ranks
            # sharing device 0 would serialise eight simulators onto one GPU's renderer.
            if not cache_dir:
                rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
                if not os.environ.get("MUJOCO_EGL_DEVICE_ID"):
                    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(rank)
                    logger.info(f"[PI05Intent] MUJOCO_EGL_DEVICE_ID={rank} (from LOCAL_RANK)")
            libero_home = str(cfg.get("libero_home", None) or os.environ.get("LIBERO_HOME", ""))
            if not libero_home and not cache_dir:
                raise ValueError(
                    "physical_state needs LIBERO for the bddl files and the init states: set "
                    "LIBERO_HOME or framework.physical_state.libero_home (or point "
                    "physical_state.cache at episodes generated offline, which needs neither)"
                )
            bddl_root = str(
                cfg.get("bddl_root", None)
                or (Path(libero_home) / "libero" / "libero" / "bddl_files" if libero_home else ".")
            )
            sampler = build_sampler(
                config=cfg,
                data_root_dir=Path(str(datasets.data_root_dir)),
                data_mix=str(datasets.data_mix),
                libero_root=Path(libero_home),
                bddl_root=Path(bddl_root),
                run_root_dir=Path(str(self.config.get("run_root_dir", "."))),
                run_id=str(self.config.get("run_id", "")),
                seed=int(self.config.get("seed", 0)),
                per_rank_offset=int(os.environ.get("RANK", "0")),
            )
            if sampler is not None:
                sampler.start()
            self.online_states = sampler
            return sampler
        except Exception as exc:  # noqa: BLE001 - re-raised on every call, never swallowed
            self._online_states_error = (
                "physical_state.share > 0 but the Level-1 sampler could not be built: "
                f"{type(exc).__name__}: {exc}"
            )
            raise RuntimeError(self._online_states_error) from exc

    def _perturb_examples(self, examples: Sequence[dict]) -> List[dict]:
        """Return examples with perturbed images/wording; labels and state untouched.

        A sample that arrives with ``_paired_image`` already carries its second view: the
        Level-1 pool re-rendered the *same* state under a different camera, light or scene
        material, which is the only way to perturb the camera at all (the recorded frames
        have no MuJoCo state to re-render from). Those pairs are not drawn from the PIL
        sampler, so they are counted through ``note_prepaired`` -- otherwise
        ``perturb_effective_rate`` would silently ignore a growing share of the batch.
        """
        prepaired = {index for index, ex in enumerate(examples) if ex.get("_paired_image")}
        rest = [index for index in range(len(examples)) if index not in prepaired]
        pairs = dict.fromkeys(range(len(examples)))
        if rest:
            simulated = self.perturb_sampler.sample_batch(
                [self._as_image_list(examples[i]["image"]) for i in rest],
                [str(examples[i].get("lang", examples[i].get("language", ""))) for i in rest],
            )
            for index, pair in zip(rest, simulated):
                pairs[index] = pair
        for index in prepaired:
            self.perturb_sampler.note_prepaired(
                str(examples[index].get("_paired_category", "camera"))
            )
        self.latest_perturbation_meta = [
            pair.metadata if pair is not None else {"source": "rendered_pair",
                                                   "category": examples[index].get("_paired_category")}
            for index, pair in pairs.items()
        ]
        self._perturb_batches_seen += 1
        if self._perturb_batches_seen % 500 == 0:
            logger.info(
                "[RIDE perturbation] cumulative per-process stats: %s",
                self.perturb_sampler.stats_dict(),
            )
        perturbed = []
        for index, example in enumerate(examples):
            item = dict(example)
            pair = pairs.get(index)
            if pair is None:
                item["image"] = list(example["_paired_image"])
                item["lang"] = str(example.get("lang", example.get("language", "")))
            else:
                item["image"] = pair.student_images
                item["lang"] = pair.student_instruction
            perturbed.append(item)
        return perturbed

    def _prepare_batch(self, examples: Sequence[dict]):
        """Examples -> (Observation, action targets [B,H,A])."""
        batch = self._prepare_examples(list(examples), include_actions=True)
        observation = self._build_observation_from_batch(batch)
        actions = batch["action"].to(
            device=self.action_head.action_in_proj.weight.device, dtype=torch.float32
        )
        return observation, actions

    def _sample_shared_flow(self, actions: torch.Tensor):
        """One (noise, time) draw, shared by teacher and student in the same step."""
        noise = self.action_head.sample_action_noise(actions.shape, actions.device)
        time = self.action_head.sample_flow_time(actions.shape[0], actions.device)
        return noise.to(torch.float32), time.to(torch.float32)

    def _align_adarms_precision(self) -> None:
        """Cast pi0.5's adaRMS modulation projections to the transformer precision.

        ``PI0.to_precision("bfloat16")`` keeps every ``*layernorm*`` parameter in
        fp32, and pi0.5's adaRMS ``dense`` projection is registered *inside* the
        norm, so it stays fp32 too.  The conditioning vector it consumes comes from
        ``time_mlp_*``, which does become bf16 -- upstream therefore evaluates
        ``dense(cond)`` with mixed dtypes, which is a hard error (and, on old
        libstdc++ builds, a bare SIGABRT).  openpi runs the whole pi0.5 stack in one
        precision; matching that here fixes both training and ``predict_action``.
        """
        reference = self.action_head.action_in_proj.weight
        if not reference.is_floating_point() or reference.dtype == torch.float32:
            return
        cast = 0
        for root in (self.vlm, self.action_head):
            for module in root.modules():
                dense = getattr(module, "dense", None)
                if isinstance(dense, nn.Linear) and dense.weight.dtype != reference.dtype:
                    dense.to(dtype=reference.dtype)
                    cast += 1
        if cast:
            logger.info(f"[PI05Intent] cast {cast} adaRMS modulation projections to {reference.dtype}")

    @staticmethod
    def _align_adarms_cond(action_head: nn.Module, cond: torch.Tensor | None):
        """Match the adaRMS conditioning tensor to the modulation weight dtype.

        ``PI0.to_precision("bfloat16")`` keeps every ``*layernorm*`` parameter in
        fp32 (a deliberate precision choice for the norms) -- and that includes the
        adaRMS ``dense`` projection that pi0.5 adds.  The conditioning vector, in
        contrast, comes from ``time_mlp_*``, which does become bf16.  Upstream feeds
        the two straight into ``GemmaRMSNorm``'s ``self.dense(cond)``, i.e. a bf16
        matmul against an fp32 weight; on some torch/libstdc++ builds that surfaces
        as a bare SIGABRT instead of a dtype error.  Casting here keeps the fp32
        modulation math and makes the path well defined.
        """
        if cond is None:
            return None
        layers = getattr(getattr(action_head, "model", None), "layers", None)
        if not layers:
            return cond
        dense = getattr(getattr(layers[0], "input_layernorm", None), "dense", None)
        if dense is None:
            return cond
        weight_dtype = dense.weight.dtype
        return cond if cond.dtype == weight_dtype else cond.to(weight_dtype)

    def _policy_forward(
        self,
        vlm: nn.Module,
        action_head: nn.Module,
        observation,
        actions: torch.Tensor,
        noise: torch.Tensor | None,
        time: torch.Tensor | None,
        record_layers: frozenset[int] | set[int] = frozenset(),
        no_grad: bool = False,
        return_mass: bool = False,
    ):
        """Mirror of ``PI0.forward_from_observation`` with explicit modules + evidence.

        Keeping this as one function is what guarantees the teacher is evaluated
        by exactly the same code path as the student.
        """
        ctx = torch.no_grad() if no_grad else contextlib.nullcontext()
        with ctx:
            view = _PolicyView(vlm, action_head)
            images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation)
            prefix_embs, prefix_pad_masks, prefix_att_masks = PI0.embed_prefix(
                view, images, img_masks, lang_tokens, lang_masks
            )
            x_t, u_t, _noise, _time = action_head.prepare_flow_targets(actions, noise=noise, time=time)
            suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = action_head.embed_action_suffix(
                state.squeeze(1), x_t, _time
            )
            adarms_cond = self._align_adarms_cond(action_head, adarms_cond)
            if vlm.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
                prefix_embs = prefix_embs.to(torch.bfloat16)
                suffix_embs = suffix_embs.to(torch.bfloat16)

            pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
            att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
            attention_mask = make_joint_mask(pad_masks, att_masks)
            position_ids = torch.cumsum(pad_masks, dim=1) - 1

            # Joint layout, derived from the tensors rather than hard-coded: the
            # prefix is [view0 tokens, view1 tokens, ...] followed by the prompt, the
            # suffix is [state tokens] followed by the action tokens. Only the visual
            # columns and the last `action_horizon` rows are needed for evidence.
            num_prefix = int(prefix_embs.shape[1])
            num_lang = int(lang_tokens.shape[1])
            num_visual = num_prefix - num_lang
            num_suffix = int(suffix_embs.shape[1])
            horizon_rows = min(self.action_horizon, num_suffix)
            group_bounds = None
            if self.evidence_mode == "visual_attention":
                if num_visual <= 0:
                    raise RuntimeError(
                        f"visual evidence needs visual tokens in the joint prefix, got "
                        f"prefix={num_prefix} lang={num_lang}"
                    )
                # column groups: visual | language | state | action (drop empty ones)
                ends = [num_visual, num_visual + num_lang, num_visual + num_lang + (num_suffix - horizon_rows), num_prefix + num_suffix]
                group_bounds = tuple(b for i, b in enumerate(ends) if b > (ends[i - 1] if i else 0))

            suffix_out, evidence, masses = _joint_forward_with_evidence(
                view,
                prefix_embs=prefix_embs,
                suffix_embs=suffix_embs,
                attention_mask=attention_mask,
                position_ids=position_ids,
                adarms_cond=adarms_cond,
                record_layers=record_layers,
                evidence_mode=self.evidence_mode,
                visual_tokens=num_visual if self.evidence_mode == "visual_attention" else 0,
                action_horizon=horizon_rows if self.evidence_mode == "visual_attention" else 0,
                group_bounds=group_bounds,
            )
            v_t = action_head.decode_action_velocity(suffix_out)
            action_loss = F.mse_loss(u_t, v_t, reduction="none").mean()
        if return_mass:
            return action_loss, v_t, evidence, masses
        return action_loss, v_t, evidence

    # ---------------------------------------------------------------- variants
    def _forward_single(self, examples, perturb: bool) -> Dict[str, torch.Tensor]:
        """``base`` / ``aug_only``: one forward, action loss only."""
        if perturb:
            examples = self._perturb_examples(examples)
        observation, actions = self._prepare_batch(examples)
        noise, time = self._sample_shared_flow(actions)
        action_loss, _, _ = self._policy_forward(
            self.vlm, self.action_head, observation, actions, noise, time, frozenset()
        )
        zero = action_loss.detach().new_zeros(())
        return {
            "loss": action_loss,
            "action_loss": action_loss.detach(),
            "action_loss_teacher": zero,
            "distill_loss": zero,
            "output_consistency_loss": zero,
        }

    def _forward_output_consistency(self, examples) -> Dict[str, torch.Tensor]:
        observation_clean, actions = self._prepare_batch(examples)
        observation_pert, actions_pert = self._prepare_batch(self._perturb_examples(examples))
        if not torch.equal(actions, actions_pert):
            raise RuntimeError("Perturbation must never change action labels.")

        noise, time = self._sample_shared_flow(actions)
        loss_act_pert, v_pert, _ = self._policy_forward(
            self.vlm, self.action_head, observation_pert, actions, noise, time, frozenset()
        )
        with torch.no_grad():
            loss_act_clean, v_clean, _ = self._policy_forward(
                self.vlm, self.action_head, observation_clean, actions, noise, time, frozenset()
            )
        # Both velocities come from the same flow state, so the only source of
        # divergence is the perturbation; gradient flows through the perturbed
        # branch only.
        loss_out = F.mse_loss(v_pert.float(), v_clean.detach().float())
        total = (
            self.w_action_student * loss_act_pert
            + self.w_action_teacher * loss_act_clean
            + self.w_output_consistency * loss_out
        )
        zero = total.detach().new_zeros(())
        return {
            "loss": total,
            "action_loss": loss_act_pert.detach(),
            "action_loss_teacher": loss_act_clean.detach(),
            "distill_loss": zero,
            "output_consistency_loss": loss_out.detach(),
        }

    # --------------------------------------------------- paired flow + distill
    def _resolve_sd_real_dim(self) -> int | None:
        """How many of the head's channels are robot action rather than zero padding.

        pi0.5 pads LIBERO's 7-dim action into a 32-wide head. The padded channels have
        the target ``noise - 0 = noise``, which is a function of the flow state alone and
        is therefore *identical across views by construction* -- a consistency term over
        them measures nothing about robustness and rescales the loss by 32/7. The
        distillation is restricted to the real channels; the flow-matching term keeps
        the upstream convention (all 32, padded ones included) so ``fm_clean`` /
        ``fm_perturbed`` stay comparable with the ``base`` variant.
        """
        if self._sd_real_dim_cache is not _UNSET:
            return self._sd_real_dim_cache
        if self._sd_real_dim_override is not None:
            dim = int(self._sd_real_dim_override)
            source = "framework.self_distillation.real_action_dim"
        else:
            dim = self.output_action_dim()
            source = "the data mix's action_keys"
        if dim is not None and not 1 <= dim <= int(self.action_dim):
            raise ValueError(
                f"real action width {dim} (from {source}) is outside [1, {self.action_dim}]."
            )
        if dim is None or dim == int(self.action_dim):
            logger.warning(
                "[PI05Intent] could not isolate the real action channels (from %s); the "
                "consistency term will cover all %d head channels, including the zero "
                "padding where the target is view-independent noise.",
                source, self.action_dim,
            )
            dim = None
        else:
            logger.info(
                f"[PI05Intent] consistency term restricted to the first {dim} of "
                f"{self.action_dim} action channels (from {source})."
            )
        self._sd_real_dim_cache = dim
        return dim

    @staticmethod
    def _assert_same_actions(clean: torch.Tensor, pert: torch.Tensor) -> None:
        if clean.shape != pert.shape or not torch.equal(clean, pert):
            raise RuntimeError(
                "Perturbation must never change action labels, but the paired branches "
                f"carry different action chunks ({tuple(clean.shape)} vs {tuple(pert.shape)})."
            )

    def _distill_grad_ratio(self, fm: torch.Tensor, distill: torch.Tensor):
        """``||d distill / d W_out|| / ||d fm / d W_out||``, used to size the weight.

        Only the action output projection is probed: it is the last tensor both terms
        depend on and it is 1024x32, so two extra graph traversals are cheap enough to
        run for a few dozen steps. A full second backward would double step time and
        make the calibration run unrepresentative of the real one.
        """
        weight = getattr(getattr(self.action_head, "action_out_proj", None), "weight", None)
        if weight is None or not weight.requires_grad:
            return None
        try:
            g_distill = torch.autograd.grad(distill, weight, retain_graph=True, allow_unused=True)[0]
            g_fm = torch.autograd.grad(fm, weight, retain_graph=True, allow_unused=True)[0]
        except RuntimeError as exc:  # sharded params, no graph, ...
            logger.warning(f"[PI05Intent] gradient-ratio probe disabled: {exc}")
            self._sd_calib_disabled = True
            return None
        if g_distill is None or g_fm is None:
            return None
        return (g_distill.float().norm() / g_fm.float().norm().clamp_min(1e-12)).detach()

    def _forward_paired_flow_sd(self, examples: Sequence[dict]) -> Dict[str, torch.Tensor]:
        """Dual-view flow matching + one-sided action-flow self-distillation.

        Both branches carry the same physical state, expert action chunk, flow noise and
        flow time; they differ only in the observation. Both are evaluated by the same
        parameters *with* an autograd graph, so each branch's flow-matching term trains
        the policy (this is the difference from ``output_consistency``).

        ``L = 0.5*(FM_clean + FM_perturbed) + weight * ||P(v_p) - sg(P(v_c))||^2``

        The consistency term is one-sided and acts only on the real action channels.
        Note what it can and cannot do: at the joint optimum ``v_c = v_p = u`` both terms
        vanish, so the objective does not change *what* the policy fits, only the path it
        takes there -- the claim that it helps is an optimisation claim, not a loss-value
        claim (docs/PAIRED_FLOW_SD.md).
        """
        clean_examples = list(examples)
        generated_info = {"requested": 0.0, "realized": 0.0}
        sampler = self._online_state_sampler()
        t_substitute = _time.perf_counter()
        if sampler is not None:
            # Level 1 first, then the observation transform: the physical state (and its
            # expert actions) is fixed before the pair is built, which is the ordering the
            # method requires. A replacement swaps one sample for one sample.
            clean_examples, generated_info = sampler.substitute(
                clean_examples, self.online_state_share
            )
        # Microseconds normally; if this ever reads milliseconds the pool is on the critical
        # path again, which is what cost the first physical-state arm 11x (doc §12.4).
        substitute_ms = (_time.perf_counter() - t_substitute) * 1000.0
        pert_examples = self._perturb_examples(clean_examples)
        if len(pert_examples) != len(clean_examples):
            raise RuntimeError("Perturbation must be 1:1 with the batch.")
        n = len(clean_examples)

        if self.sd_joint_batch:
            observation, actions_all = self._prepare_batch(clean_examples + pert_examples)
            actions_clean, actions_pert = actions_all[:n], actions_all[n:]
            self._assert_same_actions(actions_clean, actions_pert)
            noise, time = self._sample_shared_flow(actions_clean)
            _, velocity_all, _ = self._policy_forward(
                self.vlm,
                self.action_head,
                observation,
                actions_all,
                torch.cat([noise, noise], dim=0),
                torch.cat([time, time], dim=0),
                frozenset(),
            )
            v_clean, v_pert = velocity_all[:n], velocity_all[n:]
        else:
            observation_clean, actions_clean = self._prepare_batch(clean_examples)
            observation_pert, actions_pert = self._prepare_batch(pert_examples)
            self._assert_same_actions(actions_clean, actions_pert)
            noise, time = self._sample_shared_flow(actions_clean)
            _, v_clean, _ = self._policy_forward(
                self.vlm, self.action_head, observation_clean, actions_clean, noise, time, frozenset()
            )
            _, v_pert, _ = self._policy_forward(
                self.vlm, self.action_head, observation_pert, actions_pert, noise, time, frozenset()
            )

        # Same (noise, time) the forwards used, so this is the target they regressed
        # against; taken from the head rather than re-derived here.
        _, u_t, _, _ = self.action_head.prepare_flow_targets(actions_clean, noise=noise, time=time)
        fm_clean = F.mse_loss(u_t, v_clean, reduction="none").mean()
        fm_perturbed = F.mse_loss(u_t, v_pert, reduction="none").mean()
        fm = 0.5 * (fm_clean + fm_perturbed)

        dim = self._resolve_sd_real_dim()
        real = slice(None, dim)
        v_clean_act, v_pert_act, u_act = v_clean[..., real], v_pert[..., real], u_t[..., real]
        # fp32 on both sides: decode_action_velocity already casts up from bf16, and the
        # gap is small, so nothing here may be re-cast down by autocast.
        distill = F.mse_loss(
            v_pert_act.float(), v_clean_act.detach().float(), reduction="none"
        ).mean()

        total = fm + self.sd_weight * distill
        zero = total.detach().new_zeros(())
        with torch.no_grad():
            err_clean = (v_clean_act.float() - u_act.float()).pow(2).mean(dim=(1, 2))
            err_perturbed = (v_pert_act.float() - u_act.float()).pow(2).mean(dim=(1, 2))
            flow_gap = (v_pert_act.float() - v_clean_act.float()).pow(2).mean()
            # The term only helps while the clean branch is the more accurate one: with a
            # stop-gradient target, the perturbed branch's stationary point is
            # (u + weight*v_c)/(1+weight), so a worse clean branch is a worse teacher.
            clean_is_better = (err_clean < err_perturbed).float().mean()

        metrics = {
            "loss": total,
            "action_loss": fm.detach(),
            "fm_clean": fm_clean.detach(),
            "fm_perturbed": fm_perturbed.detach(),
            "distill_loss": distill.detach(),
            "distill_weight": total.detach().new_tensor(self.sd_weight),
            "flow_gap": flow_gap,
            "clean_is_better_frac": clean_is_better,
            "perturb_effective_rate": total.detach().new_tensor(
                self.perturb_sampler.effective_perturbation_rate
            ),
            # Zero here means the language axis is training nothing, whatever the config
            # claims -- see PairedPerturbationSampler.language_perturbation_rate.
            "perturb_language_rate": total.detach().new_tensor(
                self.perturb_sampler.language_perturbation_rate
            ),
            "action_loss_teacher": zero,
            "output_consistency_loss": zero,
        }
        if sampler is not None:
            metrics["generated_sample_share"] = total.detach().new_tensor(
                sampler.generated_sample_share
            )
            demo_stats = sampler.stats_dict()
            metrics["generated_demo_success_rate"] = total.detach().new_tensor(
                float(demo_stats["generated_demo_success_rate"])
            )
            metrics["generated_requested_share"] = total.detach().new_tensor(
                float(generated_info.get("requested", 0.0))
            )
            metrics["generated_render_pairs"] = total.detach().new_tensor(
                float(demo_stats.get("generated_render_pairs", 0))
            )
            metrics["generated_substitute_ms"] = total.detach().new_tensor(substitute_ms)
            metrics["generated_parked"] = total.detach().new_tensor(
                float(len(demo_stats.get("generated_parked", [])))
            )
        if self._pfsd_steps == 0:
            logger.info(
                f"[pfsd] first forward: training={self.training} calib_left={self._sd_calib_left} "
                f"weight={self.sd_weight} real_dim={dim} joint_batch={self.sd_joint_batch}"
            )
        if self._sd_calib_left > 0 and not self._sd_calib_disabled:
            self._sd_calib_left -= 1
            ratio = self._distill_grad_ratio(fm, distill)
            if ratio is not None:
                metrics["distill_grad_ratio"] = ratio
                # Console, not only wandb: the weight calibration has to be readable
                # from the job log, and wandb runs offline in this setup.
                logger.info(
                    f"[pfsd] calib {self.sd_calib_steps - self._sd_calib_left}"
                    f"/{self.sd_calib_steps} distill_grad_ratio={float(ratio):.4f}"
                    f" -> weight={self.sd_weight}"
                    + (f" (weight for a 15% share = {0.15 / max(float(ratio), 1e-9):.4f})"
                       if self.sd_weight == 0 else "")
                )
        self._pfsd_steps += 1
        if self._pfsd_steps % 100 == 0:
            logger.info(
                f"[pfsd] step {self._pfsd_steps}: fm_clean={float(fm_clean):.4f} "
                f"fm_pert={float(fm_perturbed):.4f} flow_gap={float(flow_gap):.4f} "
                f"sd={float(distill):.4f} clean_better={float(clean_is_better):.3f} "
                f"eff_pert={float(self.perturb_sampler.effective_perturbation_rate):.3f} "
                f"lang_pert={float(self.perturb_sampler.language_perturbation_rate):.3f}"
            )
        return metrics

    def _forward_certified_sd(self, examples: Sequence[dict]) -> Dict[str, torch.Tensor]:
        """Student regression on demonstrations and on the teacher's certified rollouts.

        ``docs/CERTIFIED_SD.md``. A rollout sample carries the teacher's executed chunk at a
        state no demonstration visited. Its target is the teacher's velocity at the standard
        view where every unmodified repeat from that start succeeded, and the flow label of
        the successful chunk everywhere else (see ``CertifiedStateSampler.is_trusted``).

        One loss, one scale: padded channels keep the flow label, so a sample's target has the
        same units whichever way it was decided, and no weight has to be tuned between them.
        """
        sampler = self._online_state_sampler()
        if sampler is None:
            raise RuntimeError("train_variant=certified_sd needs physical_state.share > 0 and a cache")
        self._sync_teacher_from_student()

        mixed, generated_info = sampler.substitute(list(examples), self.online_state_share)
        demos = [ex for ex in mixed if "_certified" not in ex]
        rollouts = [ex for ex in mixed if "_certified" in ex]
        n = len(demos)
        student_rollouts = self._perturb_examples(rollouts) if rollouts else []

        observation, actions = self._prepare_batch(demos + student_rollouts)
        noise, time = self._sample_shared_flow(actions)
        _, velocity, _ = self._policy_forward(
            self.vlm, self.action_head, observation, actions, noise, time, frozenset()
        )
        _, u_t, _, _ = self.action_head.prepare_flow_targets(actions, noise=noise, time=time)
        target = u_t.detach().float().clone()
        dim = self._resolve_sd_real_dim()
        real = slice(None, dim)

        trusted = (
            [i for i, ex in enumerate(rollouts) if ex["_certified"].get("trust")]
            if self.certified_teacher_velocity
            else []
        )
        teacher_label_gap = target.new_zeros(())
        if trusted:
            positions = torch.as_tensor([n + i for i in trusted], device=actions.device)
            obs_teacher, actions_teacher = self._prepare_batch([rollouts[i] for i in trusted])
            self._assert_same_actions(actions_teacher, actions[positions])
            with torch.no_grad():
                _, v_teacher, _ = self._policy_forward(
                    self.ecsd_teacher["vlm"],
                    self.ecsd_teacher["action_head"],
                    obs_teacher,
                    actions_teacher,
                    noise[positions],
                    time[positions],
                    frozenset(),
                    no_grad=True,
                )
                # Clone: compiled CUDA-graph layers reuse their output buffers on the next call.
                v_teacher = v_teacher.detach().float().clone()
                teacher_label_gap = (v_teacher[..., real] - target[positions][..., real]).pow(2).mean()
            target[positions, :, :dim] = v_teacher[..., real]

        per_sample = (velocity.float() - target).pow(2).mean(dim=(1, 2))
        total = per_sample.mean()
        fm_demo = per_sample[:n].mean() if n else total.detach().new_zeros(())
        rollout_loss = per_sample[n:].mean() if rollouts else total.detach().new_zeros(())

        metrics = {
            "loss": total,
            "action_loss": total.detach(),
            "fm_demo": fm_demo.detach(),
            "rollout_loss": rollout_loss.detach(),
            "trust_frac": total.detach().new_tensor(len(trusted) / max(len(rollouts), 1)),
            "teacher_label_gap": teacher_label_gap,
            "clean_view_frac": total.detach().new_tensor(
                sum(ex.get("_paired_category") == "clean" for ex in rollouts) / max(len(rollouts), 1)
            ),
            "generated_sample_share": total.detach().new_tensor(sampler.generated_sample_share),
            "generated_requested_share": total.detach().new_tensor(float(generated_info.get("requested", 0.0))),
            "perturb_effective_rate": total.detach().new_tensor(self.perturb_sampler.effective_perturbation_rate),
            "perturb_language_rate": total.detach().new_tensor(self.perturb_sampler.language_perturbation_rate),
            "action_loss_teacher": total.detach().new_zeros(()),
            "distill_loss": rollout_loss.detach(),
            "output_consistency_loss": total.detach().new_zeros(()),
        }
        if n and rollouts and self._sd_calib_left > 0 and not self._sd_calib_disabled:
            self._sd_calib_left -= 1
            ratio = self._distill_grad_ratio(fm_demo, rollout_loss)
            if ratio is not None:
                metrics["distill_grad_ratio"] = ratio
                logger.info(f"[csd] ||d rollout|| / ||d demo|| = {float(ratio):.4f}")
        self._certified_steps += 1
        if self._certified_steps % 100 == 1:
            logger.info(
                f"[csd] step {self._certified_steps}: demo={float(fm_demo):.4f} rollout={float(rollout_loss):.4f} "
                f"n_demo={n} n_rollout={len(rollouts)} trusted={len(trusted)} "
                f"teacher_label_gap={float(teacher_label_gap):.5f}"
            )
        return metrics

    def _forward_ecsd(self, examples) -> Dict[str, torch.Tensor]:
        """Evidence-coupled self-distillation on action-expert states."""
        assert self.ecsd_teacher is not None, "ecsd variant requires the EMA teacher."
        self._sync_teacher_from_student()

        observation_clean, actions = self._prepare_batch(examples)
        observation_pert, actions_pert = self._prepare_batch(self._perturb_examples(examples))
        if not torch.equal(actions, actions_pert):
            raise RuntimeError("Perturbation must never change action labels.")

        # One flow sample for both policies: identical epsilon, timestep, state,
        # and action chunk, so the only difference between the two branches is
        # the perturbation.
        noise, time = self._sample_shared_flow(actions)

        # The visual-attention locus is the only one whose magnitude can collapse
        # (cosine is scale invariant), so its mass and norm have to be logged or the
        # run cannot tell "the student ignores the images" from "nothing happened".
        watch_mass = self.evidence_mode == "visual_attention"
        with torch.no_grad():
            teacher_out = self._policy_forward(
                self.ecsd_teacher["vlm"],
                self.ecsd_teacher["action_head"],
                observation_clean,
                actions,
                noise,
                time,
                self._record_layers,
                no_grad=True,
                return_mass=watch_mass,
            )
            loss_teacher, _, evidence_teacher = teacher_out[:3]
            mass_teacher = teacher_out[3] if watch_mass else ()
            # Clone: with PI05_COMPILE_MODE=reduce-overhead the compiled layer stack
            # runs under CUDA graphs, whose output buffers are reused by the next
            # invocation (the student) -- holding the teacher's views would silently
            # distil from overwritten memory. 2 x (4, 8, 1024) bf16 = 64 KiB, free.
            evidence_teacher = tuple(e.detach().clone() for e in evidence_teacher)

        student_out = self._policy_forward(
            self.vlm,
            self.action_head,
            observation_pert,
            actions,
            noise,
            time,
            self._record_layers,
            return_mass=watch_mass,
        )
        loss_student, _, evidence_student = student_out[:3]
        mass_student = student_out[3] if watch_mass else ()
        loss_distill = evidence_distillation_loss(evidence_student, evidence_teacher)

        # A short ramp stops a randomly initialised teacher from dominating the
        # action objective. The counter is a state_dict buffer, so a resumed run
        # keeps the same ramp.
        ramp = min((int(self.ecsd_ema_step.item()) + 1) / max(self.distill_warmup, 1), 1.0)
        current_weight = self.distill_weight * ramp
        total = self.w_action_student * loss_student + current_weight * loss_distill
        zero = total.detach().new_zeros(())
        metrics = {
            "loss": total,
            "action_loss": loss_student.detach(),
            "action_loss_teacher": loss_teacher.detach(),
            "distill_loss": loss_distill.detach(),
            "output_consistency_loss": zero,
            "distill_ramp": total.detach().new_tensor(ramp),
        }
        if watch_mass and mass_student and mass_teacher:
            def _scalar(values) -> torch.Tensor:
                return torch.stack([v.detach().float().mean() for v in values]).mean()

            student_mass, teacher_mass = _scalar(mass_student), _scalar(mass_teacher)
            metrics["visual_mass_student"] = student_mass
            metrics["visual_mass_teacher"] = teacher_mass
            metrics["visual_mass_ratio"] = student_mass / teacher_mass.clamp_min(1e-9)
            metrics["evidence_norm_student"] = _scalar(
                [e.detach().float().norm(dim=-1).mean() for e in evidence_student]
            )
            metrics["evidence_norm_teacher"] = _scalar(
                [e.detach().float().norm(dim=-1).mean() for e in evidence_teacher]
            )
        return metrics

    # ----------------------------------------------------------------- forward
    def forward(self, examples: List[dict] = None, **kwargs) -> Dict[str, torch.Tensor]:
        """Training forward.

        ``examples`` is the raw StarVLA batch: a list of dicts with ``image``
        (list of PIL), ``lang``, ``action`` and, when ``include_state: true``,
        ``state``.  It is *not* the collated tensor dict, which is why the
        perturbation is applied per example before ``_prepare_examples``.
        """
        if isinstance(examples, dict):
            examples = [examples]
        if not examples:
            raise ValueError("PI05Intent.forward requires a non-empty list of examples.")

        if self.train_variant == "base":
            return self._forward_single(examples, perturb=False)
        if self.train_variant == "aug_only":
            return self._forward_single(examples, perturb=True)
        if self.train_variant == "output_consistency":
            return self._forward_output_consistency(examples)
        if self.train_variant == "paired_flow_sd":
            return self._forward_paired_flow_sd(examples)
        if self.train_variant == "certified_sd":
            return self._forward_certified_sd(examples)
        return self._forward_ecsd(examples)

    # --------------------------------------------------------------------- EMA
    def _current_ema_decay(self) -> float:
        ratio = min(self._ema_step() / max(self.ema_rampup_steps, 1), 1.0)
        return self.ema_decay_init + (self.ema_decay_final - self.ema_decay_init) * ratio

    def _ema_step(self) -> int:
        return int(self.ecsd_ema_step.item())

    @torch.no_grad()
    def update_ema(self):
        """Call AFTER ``optimizer.step()``, once per optimizer step.

        ``RideVLATrainer`` already guards this against gradient accumulation and
        runs it on the unwrapped model.  ZeRO-2 keeps parameters unsharded, so
        the local EMA in :func:`ema_update_modules` is safe; under ZeRO-3 it
        fails closed instead of silently updating shards.
        """
        # The certified teacher is the checkpoint that generated the data. It must stay that
        # checkpoint: an average drifting towards the student would no longer be the policy
        # whose rollouts the task predicate certified.
        if self.ecsd_teacher is None or self.train_variant == "certified_sd":
            return
        decay = self._current_ema_decay()
        ema_update_modules(self.ecsd_teacher["vlm"], self.vlm, decay)
        ema_update_modules(self.ecsd_teacher["action_head"], self.action_head, decay)
        self.ecsd_ema_step.add_(1)
        self.ecsd_teacher.eval()

    # --------------------------------------------------------------- inference
    def output_action_dim(self) -> int | None:
        """Number of action dims that are actually part of the dataset's action space.

        ``framework.action_dim`` is the *head* width (32), because the released
        pi0.5 ``action_in_proj``/``action_out_proj`` are 32-wide and every action
        vector is zero-padded to fit.  The padding is not a robot action: the
        training targets are zero there, the dataset's ground-truth chunks stop
        at 7, and the q99 un-normalization only has statistics for the real
        channels.  So predictions have to be sliced back before they leave the
        framework -- openpi does the same (``actions[..., : action_dim]``).

        Resolution order: ``framework.action_dim_output`` if set, else the
        ``action_keys`` of the registered ``data_mix``, else ``None`` (keep the
        padded width; eval will then compare 32 dims against 7 and fail loudly).
        """
        if hasattr(self, "_output_action_dim_cache"):
            return self._output_action_dim_cache

        fw = self.config.framework
        declared = fw.get("action_dim_output", None)
        dim = None if declared is None else int(declared)
        source = "framework.action_dim_output"
        if dim is None:
            vla_data = self.config.get("datasets", None)
            vla_data = vla_data.get("vla_data", None) if vla_data is not None else None
            data_mix = vla_data.get("data_mix", None) if vla_data is not None else None
            dim = _mixture_action_dim(data_mix)
            source = f"data_mix={data_mix!r} action_keys"

        if dim is not None and not 1 <= dim <= int(self.action_dim):
            raise ValueError(
                f"output action width {dim} (from {source}) is outside [1, {self.action_dim}]; "
                "framework.action_dim must stay at the pi0.5 head width (32)."
            )
        if dim is None:
            logger.warning(
                "[PI05Intent] could not resolve the unpadded action width; "
                f"predict_action will return all {self.action_dim} dims (set "
                "framework.action_dim_output to fix)."
            )
        elif dim != int(self.action_dim):
            logger.info(
                f"[PI05Intent] predict_action returns {dim} of {self.action_dim} action dims "
                f"(from {source})."
            )

        self._output_action_dim_cache = dim
        return dim

    @torch.inference_mode()
    def predict_action(self, examples: list[dict] | dict = None, **kwargs):
        """Sampled actions in the dataset's action space (padded dims sliced off).

        Upstream ``PI0.predict_action`` returns the full head width, which breaks
        two consumers that speak the *dataset* action space: the trainer's
        ``mse_score`` (compares against raw 8x7 chunks) and
        ``policy_norm_processor.unapply_actions`` (asserts the width matches its
        q99 statistics).
        """
        noise_scale = float(kwargs.pop("noise_scale", 1.0) or 1.0)
        if noise_scale != 1.0 and kwargs.get("noise") is None:
            # Widens the sampler's prior. The rollouts this produces only ever become data
            # after the task predicate accepts them.
            batch = len(examples) if isinstance(examples, list) else 1
            device = self.action_head.action_in_proj.weight.device
            kwargs["noise"] = noise_scale * torch.randn(batch, int(self.action_horizon), int(self.action_dim), device=device)
        out = super().predict_action(examples=examples, **kwargs)
        actions = out["normalized_actions"]
        dim = self.output_action_dim()
        if dim is None or actions.shape[-1] == dim:
            return out
        if actions.shape[-1] < dim:
            raise ValueError(
                f"predict_action produced {actions.shape[-1]} action dims but the dataset needs "
                f"{dim}; framework.action_dim is too small for this data mix."
            )
        out["normalized_actions"] = actions[..., :dim]
        return out
