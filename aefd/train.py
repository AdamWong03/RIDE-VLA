"""Train the direct-from-Base arms from pi05 Base.

Historical arms (``aefd``, ``augfm``, ``same_view``) keep the single perturbed student and the
optional full-model FP32 EMA teacher:

    L = mean_32(FM) + lambda(u) * mean_7(SD).

The paired-protocol arms (``clean_fm``, ``pert_fm``, ``paired_fm``, ``paired_mse``,
``paired_msd``) supervise the clean and perturbed views of one physical state with the online
model, no EMA teacher, one batched forward per pair and the wrist-masked fixed-parity data
contract; see ``aefd/arms.py`` and the December 18 design document.  For the SD arms lambda is
0 for updates 1..2000, ramps to 0.07 over updates 2001..4000, then stays fixed.

The three paired *_v3 arms share a per-pair instruction draw, independent
sensor and color augmentation, and K=2 flows per camera pair. Their D/E
coefficient ramps from update 1 to 0.10 at update 500.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import functools
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from aefd.arms import ARMS, MAIN_ARM, SD_VIEW, V3_DEFAULTS, arm_spec
from aefd.checkpoint import save_ema, save_student
from aefd.data.axes_v3 import (
    AXES,
    AXIS_STAT_FIELDS,
    DEFAULT_AXIS_PROBS,
    AxisStatsTracker,
    axes_config,
    parse_axis_probs,
    parse_photometric_params,
    summarize_axis_sums,
    validate_axis_probs,
    validate_photometric_params,
)
from aefd.data.paired_protocol import LEGACY, PROTOCOL, PROTOCOL_V3
from aefd.data.pairset import CAMERAS, WRIST_MASKED_CAMERAS, PairedDataset, collate
from aefd.data.sensor_v3 import SENSOR_OPS, sensor_config
from aefd.data.space import DatasetSpace
from aefd.diagnostics import run_diagnostics, run_paired_diagnostics, run_paired_diagnostics_v3
from aefd.ema import ModelEMA
from aefd.flow import VelocityNet
from aefd.model import (
    ACTION_DIM_REAL,
    CAMERA_SLOTS,
    Inputs,
    build_model,
    camera_keys,
    compact_prompt_embeddings,
    freeze_unused_parameters,
    load_norm_stats,
    model_config,
)
from aefd.objective import (  # noqa: F401  (re-exported for tests and tools)
    AEFD_CAMERAS,
    DirectTerms,
    PairedTerms,
    PairedTermsV3,
    demo_row_loss,
    direct_step,
    flow_terms,
    paired_step,
    paired_step_v3,
    reference_observation,
    sd_row_loss,
    student_observation,
    total_row_loss,
)
from aefd.optim import FlatShards, MasterWeightAdamW, clip_grad_norm_fp32

LOG = logging.getLogger("aefd.train")

#: full-model FP32 EMA decay, one update per optimizer step
EMA_DECAY = 0.999
WEIGHT_DECAY = 1e-10
#: default SD schedule: updates 1..2000 FM-only, then a 2000-step ramp to 0.07
SD_START = 2_000
SD_RAMP = 2_000
SD_LAMBDA = 0.07
#: all bank/cache prompts are <=32 tokens; keep a static 48-token training shape, evaluation stays 200
TRAIN_TOKEN_LIMIT = 48
#: substrings of every action-expert parameter
EXPERT_PARTS = ("gemma_expert", "action_in_proj", "action_out_proj",
                "time_mlp_in", "time_mlp_out", "state_proj")


def is_expert_param(name: str) -> bool:
    return any(part in name for part in EXPERT_PARTS)


# --------------------------------------------------------------------------- arguments

def _requested_arm(argv: Sequence[str] | None) -> str:
    raw = list(sys.argv[1:] if argv is None else argv)
    for index, token in enumerate(raw):
        if token == "--arm" and index + 1 < len(raw):
            return raw[index + 1]
        if token.startswith("--arm="):
            return token.split("=", 1)[1]
    return MAIN_ARM


def parse_args(argv: Sequence[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--arm", choices=ARMS, default=MAIN_ARM,
                   help="Training arm, including paired_fm_v3, paired_mse_v3 and paired_msd_v3")
    p.add_argument("--init", required=True, type=Path, help="released pi05_base_jax2pt checkpoint directory")
    p.add_argument("--norm-stats", required=True, type=Path, help="LIBERO norm_stats.json")
    p.add_argument("--data", required=True, type=Path,
                   help="pairs_camera_v3_min10/train, pairs_fixed_v2/train or historical pairs_v2")
    p.add_argument("--paraphrase-file", required=True, type=Path, help="verified paraphrase bank")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", type=int, default=30_000)
    p.add_argument("--batch", type=int, default=64, help="global microbatch (8 rows/rank at world 8)")
    p.add_argument("--accum", type=int, default=4, help="microbatches per optimizer step")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup", type=int, default=1_000, help="learning-rate warmup steps")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--action-horizon", type=int, default=10)
    p.add_argument("--online-aug-prob", type=float, default=0.6)
    p.add_argument("--paraphrase-prob", type=float, default=0.5)
    p.add_argument("--sensor-aug-prob", type=float, default=0.0,
                   help="v3 only: independently draw one sensor operation per view with this probability")
    p.add_argument("--pair-axes", action=argparse.BooleanOptionalAction, default=False,
                   help="v3 only: use the single-factor 4-axis pairing pool (Phase 2A/2B)")
    p.add_argument("--axis-probs", default=None,
                   help="JSON mapping of single-factor axis probabilities (implies --pair-axes)")
    p.add_argument("--photometric-params", default=None,
                   help="JSON mapping of photometric (low, high) ranges")
    p.add_argument("--perturbed-fm-weight", type=float, default=1.0,
                   help="Phase 2B perturbed-branch GT FM weight in [0, 1] (default 1.0)")
    p.add_argument("--train-max-token-len", type=int, default=TRAIN_TOKEN_LIMIT,
                   help="static padded prompt length used during training; evaluation keeps max_token_len")
    p.add_argument("--sd-start", type=int, default=SD_START,
                   help="updates of FM-only training before SD becomes nonzero")
    p.add_argument("--sd-ramp", type=int, default=SD_RAMP, help="linear ramp after --sd-start")
    p.add_argument("--sd-lambda", type=float, default=SD_LAMBDA, help="full SD coefficient")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=10_000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compact-vocab", action=argparse.BooleanOptionalAction, default=True,
                   help="Train only reachable embedding rows for fixed pairs and export the full vocabulary")
    p.add_argument("--packed-attention", action=argparse.BooleanOptionalAction, default=True,
                   help="Use variable-length FlashAttention for fixed pairs on Ampere or newer CUDA GPUs")
    p.add_argument("--paired-sync", choices=("ddp", "all-gather", "reduce-scatter"), default="reduce-scatter",
                   help="Gradient and weight synchronization for distributed fixed pairs")
    p.add_argument("--benchmark", action="store_true",
                   help="Log timings every update and skip diagnostics and all checkpoint writes")
    p.add_argument("--fused-ema", action=argparse.BooleanOptionalAction, default=True,
                   help="Fuse the FP32 EMA update and optional BF16 teacher copy on CUDA")
    p.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=True,
                   help="log view errors, paired sampled-action errors and SD/FM gradient geometry")
    requested = _requested_arm(argv)
    try:
        default_spec = arm_spec(requested)
    except ValueError:
        default_spec = arm_spec(MAIN_ARM)
    if default_spec.is_v3:
        valid = {action.dest for action in p._actions}
        p.set_defaults(**{key: value for key, value in V3_DEFAULTS.items() if key in valid})
    args = p.parse_args(argv)

    if Path(args.init).resolve().name != "pi05_base_jax2pt":
        p.error(f"direct-from-Base must start from pi05_base_jax2pt, got {args.init}")
    if not 0 <= args.seed < 2**32:
        p.error("--seed must be a nonnegative 32-bit integer")
    if args.steps <= 0:
        p.error("--steps must be positive")
    if args.batch <= 0 or args.accum <= 0:
        p.error("--batch and --accum must be positive")
    if args.workers < 0:
        p.error("--workers must be nonnegative")
    if args.log_every < 1:
        p.error("--log-every must be positive")
    if args.save_every < 0:
        p.error("--save-every must be nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0:
        p.error("--lr must be finite and positive")
    if not math.isfinite(args.min_lr) or args.min_lr < 0 or args.min_lr > args.lr:
        p.error("--min-lr must be finite, nonnegative and at most --lr")
    if args.warmup < 0:
        p.error("--warmup must be nonnegative")
    if not math.isfinite(args.clip) or args.clip <= 0:
        p.error("--clip must be finite and positive")
    if args.action_horizon <= 0:
        p.error("--action-horizon must be positive")
    if not 1 <= args.train_max_token_len <= 200:
        p.error("--train-max-token-len must be in [1, 200]")
    for name in ("online_aug_prob", "paraphrase_prob", "sensor_aug_prob"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            p.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    spec = arm_spec(args.arm)
    if args.sensor_aug_prob and not spec.is_v3:
        p.error("--sensor-aug-prob requires a paired v3 arm")
    if not math.isfinite(args.perturbed_fm_weight) or not 0.0 <= args.perturbed_fm_weight <= 1.0:
        p.error("--perturbed-fm-weight must be in [0, 1]")
    axes_requested = (
        args.pair_axes
        or args.axis_probs is not None
        or args.photometric_params is not None
        or args.perturbed_fm_weight != 1.0
    )
    if axes_requested and not spec.is_v3:
        p.error("--pair-axes and axis options require a paired v3 arm")
    if axes_requested:
        args.pair_axes = True
        try:
            args.axis_probs = parse_axis_probs(args.axis_probs)
            args.photometric_params = parse_photometric_params(args.photometric_params)
        except ValueError as exc:
            p.error(str(exc))
        if args.axis_probs is None:
            args.axis_probs = validate_axis_probs(DEFAULT_AXIS_PROBS)
        if args.photometric_params is None:
            args.photometric_params = validate_photometric_params(None)
        # Single-factor isolation: the axis sampler owns all sensor changes.
        args.sensor_aug_prob = 0.0
    args.compact_vocab = args.compact_vocab and spec.fixed_pairing and not spec.uses_teacher
    if not spec.fixed_pairing:
        args.paired_sync = "ddp"
        args.packed_attention = False
    if args.benchmark:
        args.log_every = 1
        args.save_every = 0
        args.diagnostics = False
    if not spec.needs_sd:
        args.sd_lambda = 0.0
    else:
        if not math.isfinite(args.sd_lambda) or args.sd_lambda <= 0:
            p.error("--sd-lambda must be finite and positive for an SD arm")
        if args.sd_start < 0 or args.sd_start >= args.steps:
            p.error("--sd-start must be inside the run")
        if args.sd_ramp < 1:
            p.error("--sd-ramp must be at least 1 update")
    # Paired-protocol arms have a fixed data contract: no historical online photometric
    # augmentation. V3 independently augments both views and shares one
    # instruction draw. V2 fixes a perturbed-side paraphrase per demonstration.
    if not spec.online_aug:
        args.online_aug_prob = 0.0
    if spec.fixed_pairing and not spec.shared_prompt:
        args.paraphrase_prob = 1.0
    return args


# --------------------------------------------------------------------------- schedule & losses

def sd_weight(step: int, *, lam: float, start: int, ramp: int) -> float:
    """SD coefficient for zero-indexed optimizer step ``step`` (update number ``step + 1``).

    With the contract defaults ``lam=0.07, start=2000, ramp=2000`` the coefficients at update
    numbers 2000, 2001, 3000, 4000 and 30000 are 0, 0.000035, 0.035, 0.07 and 0.07.
    """
    if step < start or lam <= 0:
        return 0.0
    return lam * min(1.0, (step - start + 1) / ramp)


def lr_at(step: int, args) -> float:
    # v3 specifies one-based update numbers for the peak and final LR.
    # Historical arms retain their original zero-based schedule.
    offset = int(arm_spec(getattr(args, "arm", MAIN_ARM)).is_v3)
    peak = max(0, args.warmup - offset)
    if step < peak:
        return args.lr * (step + 1) / (peak + 1)
    progress = min(1.0, (step - peak) / max(1, args.steps - offset - peak))
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


# --------------------------------------------------------------------------- distributed & model setup

def setup_distributed():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo",
                                timeout=datetime.timedelta(minutes=30))
    rank = dist.get_rank() if dist.is_initialized() else 0
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return world, rank, device


def ddp(module, static_graph: bool, kwargs):
    # All unused parameters are frozen before DDP, so the reducer never needs graph search.
    return torch.nn.parallel.DistributedDataParallel(
        module, find_unused_parameters=False, static_graph=static_graph,
        broadcast_buffers=False, **kwargs)


def no_sync(ddp_net):
    return ddp_net.no_sync() if ddp_net is not None else contextlib.nullcontext()


def _prepare_accumulation_buckets(ddp_net) -> None:
    """Move DDP's one-time bucket reorder ahead of Adam's lazy moment allocation.

    With retained gradient views, both bucket layouts coexist during the
    reorder. PyTorch normally does this on the next forward, when the FP32
    moments already occupy device memory. Alternate reducers can omit it.
    """
    if getattr(ddp_net, "_use_python_reducer", False):
        return
    rebuild = getattr(getattr(ddp_net, "reducer", None), "_rebuild_buckets", None)
    if callable(rebuild) and rebuild():
        ddp_net._has_rebuilt_buckets = True


def build_reference_model(student):
    """Copy Base before enabling student checkpointing. No second load or random draw."""
    return copy.deepcopy(student).requires_grad_(False).eval()


def optimizer_ema_step(optim, ema: ModelEMA, decay: float, reference_model=None,
                       reference_synced: bool = False, *, fused_ema: bool = False,
                       keep_grad_buffers: bool = False, mark=None) -> None:
    """Advance the EMA only after the optimizer has synchronized the student weights."""
    optim.step(mark=mark)
    optim.zero_grad(set_to_none=not keep_grad_buffers)
    ema.update(decay, reference=reference_model if reference_synced else None, fused=fused_ema)
    if mark is not None:
        mark("zero_and_ema")


def checkpoint_identity(path: Path) -> dict:
    path = Path(path).resolve()
    file = path / "model.safetensors"
    stat = file.stat()
    identity = {"path": str(path), "file": str(file), "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns}
    meta_file = path / "aefd.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text())
        source = meta.get("source")
        if isinstance(source, Mapping):
            expected = source.get("weights_bytes")
            if expected is not None and int(expected) != stat.st_size:
                raise RuntimeError(
                    f"{file}: size {stat.st_size} disagrees with {meta_file} weights_bytes {expected}")
            if source.get("checkpoint"):
                identity["source"] = source["checkpoint"]
        elif isinstance(source, str):
            identity["source"] = source
    return identity


def training_fingerprints(norm_stats: Path) -> dict[str, str]:
    """Include uncommitted Python changes in the training source fingerprint."""
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    stats = Path(norm_stats)
    file = (stats if stats.is_dir() else stats.parent) / "norm_stats.json"
    return {"aefd_source_sha256": digest.hexdigest(),
            "norm_stats_sha256": hashlib.sha256(file.read_bytes()).hexdigest()}


def trainable_parameter_report(model, frozen_unused: list[str] | tuple[str, ...] = ()) -> dict[str, int]:
    frozen = {name for name, parameter in model.named_parameters() if not parameter.requires_grad}
    unexpected = frozen - set(frozen_unused)
    if unexpected:
        raise RuntimeError(f"direct-from-Base trains every used parameter; frozen: {sorted(unexpected)}")
    counts = {"vlm": 0, "action_expert": 0}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            counts["action_expert" if is_expert_param(name) else "vlm"] += parameter.numel()
    if counts["vlm"] == 0 or counts["action_expert"] == 0:
        raise RuntimeError(f"unexpected parameter partition: {counts}")
    return counts


def load_paraphrases(path: Path) -> dict[str, list[str]]:
    bank: Mapping[str, Iterable[str]] = json.loads(Path(path).read_text())
    return {str(canonical): [str(option) for option in options] for canonical, options in bank.items()}


def _seed_worker(_worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    if info is not None:
        info.dataset.reseed(int(info.seed) % (2**63 - 1))


def _tensor_collate(samples, *, pack_views: bool = False):
    """Keep the dataset NumPy-only, then expose the stacked arrays to DataLoader pinning."""
    if torch.utils.data.get_worker_info() is not None:
        # NumPy IPC packed the old arrays in C order. Stack directly into a shared tensor
        # with the same strides so the GPU augmentation keeps its reduction order.
        return collate(samples, stack=torch.utils.data.default_collate, pack_views=pack_views)
    batch = collate(samples, pack_views=pack_views)
    return {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
            for key, value in batch.items()}


def paired_loader(dataset: PairedDataset, batch: int, *, workers: int, seed: int, pack_views: bool = False):
    generator = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=2**62, generator=generator)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch, sampler=sampler, num_workers=workers,
        collate_fn=functools.partial(_tensor_collate, pack_views=pack_views),
        pin_memory=True, drop_last=True, persistent_workers=workers > 0,
        worker_init_fn=_seed_worker if workers > 0 else None, generator=generator)
    return iter(loader)


# --------------------------------------------------------------------------- diagnostics

def rng_fingerprint() -> str:
    digest = hashlib.sha256()
    digest.update(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_available():
        digest.update(torch.cuda.get_rng_state(torch.cuda.current_device()).numpy().tobytes())
    numpy_state = np.random.get_state()
    digest.update(numpy_state[1].tobytes())
    digest.update(str(numpy_state[2:]).encode())
    digest.update(repr(random.getstate()).encode())
    return digest.hexdigest()[:16]


def _rank_log_values(local):
    if not dist.is_initialized():
        return [local]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    return gathered


def rank_fingerprints() -> list[str]:
    return _rank_log_values(rng_fingerprint())


class _StepTimer:
    """Sample one update. Read the current-stream events after the normal log sync."""

    def __init__(self):
        self.events = []
        self.next_host_ms = 0.0
        self("start")

    def __call__(self, stage):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((stage, event))

    def result(self):
        previous = self.events[0][1]
        out = {}
        for name, end in self.events[1:]:
            out[name] = out.get(name, 0.0) + previous.elapsed_time(end)
            previous = end
        # CPU time spent in next() can overlap GPU work. Keep the two clocks separate.
        return {"stream_ms": out, "next_host_ms": self.next_host_ms}


# --------------------------------------------------------------------------- main

def configure_rank_caches() -> None:
    """Point compile caches at a per-rank directory before torch.compile runs."""
    rank = os.environ.get("RANK", "0")
    base = Path(os.environ.get("AEFD_CACHE") or Path(os.environ.get("TMPDIR", "/tmp")) / "ranks")
    for variable, subdirectory in (("XDG_CACHE_HOME", "xdg"), ("TORCH_HOME", "torch"),
                                   ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton")):
        path = base / subdirectory / f"rank{rank}"
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_rank_caches()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    world, rank, device = setup_distributed()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    np.random.seed((args.seed + rank) % 2**32)
    random.seed(args.seed + rank)

    config = model_config(action_horizon=args.action_horizon)
    if config.discrete_state_input:
        raise SystemExit("direct-from-Base pins pi05_libero: discrete state input must be off")
    norm_stats = load_norm_stats(args.norm_stats)
    spec = arm_spec(args.arm)
    pair_axes = bool(args.pair_axes)
    axes_cfg = (axes_config(args.axis_probs, args.photometric_params,
                            perturbed_fm_weight=args.perturbed_fm_weight)
                if pair_axes else None)
    inputs = Inputs(norm_stats=norm_stats, action_dim=config.action_dim,
                    max_token_len=args.train_max_token_len, discrete_state=False,
                    wrist_mask=spec.wrist_mask, reject_truncation=True)
    space = DatasetSpace.from_norm_stats(norm_stats)
    init_identity = checkpoint_identity(args.init)
    paraphrases = load_paraphrases(args.paraphrase_file)
    out = Path(args.out)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        try:
            with (out / "args.json").open("x") as stream:
                json.dump(vars(args), stream, indent=1, default=str)
        except FileExistsError as exc:
            raise SystemExit(f"existing run at {out}; choose a fresh --out or --tag") from exc
    camera_names = WRIST_MASKED_CAMERAS if spec.wrist_mask else CAMERAS
    dataset = PairedDataset(
        args.data, space=space, horizon=args.action_horizon, seed=args.seed * 1000 + rank,
        max_resident=128, max_bytes=1 * 2**30, paraphrases=paraphrases,
        paraphrase_prob=args.paraphrase_prob, sensor_aug_prob=args.sensor_aug_prob,
        axis_probs=args.axis_probs, photometric_params=args.photometric_params,
        include_clean=spec.needs_clean,
        include_perturbed="perturbed" in spec.views, fixed_pairing=spec.fixed_pairing,
        strict_training=spec.fixed_pairing, camera_names=camera_names,
        expected_protocol=(PROTOCOL_V3 if spec.is_v3
                           else (PROTOCOL, LEGACY) if spec.fixed_pairing else None))
    prompt_bank = paraphrases
    if spec.is_v3:
        # Derive the reachable bank from the manifest, including originals
        # even when rewrites are disabled for an ablation. The language axis
        # always draws a rewrite, so keep its bank even if paraphrase_prob=0.
        tasks = sorted({header.task for header in dataset.headers})
        language_axis = bool(pair_axes and args.axis_probs.get("language", 0.0) > 0.0)
        use_rewrites = language_axis if pair_axes else bool(args.paraphrase_prob)
        prompt_bank = {task: paraphrases[task] if use_rewrites else [] for task in tasks}
        inputs.bank_arrays(prompt_bank, check_limit=True)
    if is_main and spec.fixed_pairing and dataset.manifest_identity["data_protocol"] == LEGACY:
        LOG.warning("Legacy pairs_fixed_v1 uses the original state arrays and lacks full scene XML replay "
                    "and camera/visibility audits. Use pairs_fixed_v2/train for new comparisons.")
    if args.batch % world:
        raise SystemExit(f"--batch {args.batch} is not divisible by world size {world}")
    micro_batch = args.batch // world
    batches = paired_loader(dataset, micro_batch, workers=args.workers, seed=args.seed * 1000 + rank,
                            pack_views=spec.two_view)
    diagnostic_batches = None
    diagnostic_steps: set[int] = set()
    if args.diagnostics and (spec.uses_teacher or spec.fixed_pairing):
        # Reuse the immutable index instead of opening every NPZ a second time per rank.
        # Reseeding replaces both samplers, keeping diagnostic draws independent.
        diagnostic_dataset = copy.copy(dataset)
        diagnostic_dataset.reseed(args.seed * 104729 + 7919 + rank)
        diagnostic_batches = paired_loader(diagnostic_dataset, micro_batch, workers=0,
                                           seed=args.seed * 104729 + rank + 1, pack_views=spec.two_view)
        if spec.needs_sd:
            diagnostic_steps = {update for update in (args.sd_start + 1, args.sd_start + args.sd_ramp)
                                if 1 <= update <= args.steps}
        elif spec.fixed_pairing:
            diagnostic_steps = {args.steps}
    if is_main:
        data_summary = dataset.cache_summary() | {
            "paraphrase_prob": (axes_cfg["axis_probs"]["language"] if pair_axes
                                else args.paraphrase_prob),
            "online_aug_prob": args.online_aug_prob,
            "color_aug": bool(spec.color_aug and not pair_axes),
            "sensor_aug_prob": args.sensor_aug_prob,
            **dataset.manifest_identity}
        if axes_cfg is not None:
            data_summary["axes"] = axes_cfg
        LOG.info("data: %s", json.dumps(data_summary))

    student = build_model(config, args.init, device)
    reference_model = None
    reference_net = None
    if spec.uses_teacher:
        reference_model = build_reference_model(student)
        reference_net = VelocityNet(reference_model, image_keys=CAMERA_SLOTS).eval()

    if args.grad_checkpoint:
        student.gradient_checkpointing_enable()
    frozen_unused = freeze_unused_parameters(student)
    if args.compact_vocab:
        inputs = compact_prompt_embeddings(student, inputs, prompt_bank,
                                           max_lr=args.lr, weight_decay=WEIGHT_DECAY)
    packed = (args.packed_attention and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
              and torch.backends.cuda.is_flash_attention_available() and torch.backends.cuda.flash_sdp_enabled()
              and config.pi05)
    if packed:
        inputs = inputs.with_packed_prompts(prompt_bank)
        if is_main:
            LOG.info("Packed attention, static text width %d", inputs.packed_token_len)
    elif args.packed_attention and is_main:
        LOG.warning("Packed attention unavailable on this device, using SDPA")
    vocabulary = getattr(student, "_training_vocabulary", None)
    if is_main and vocabulary is not None:
        LOG.info("Training %d/%d embedding rows, retaining the full checkpoint vocabulary",
                 len(vocabulary.rows), len(vocabulary.full))
    parameter_report = trainable_parameter_report(student, frozen_unused)

    sync = args.paired_sync if world > 1 else "ddp"
    reduce_scatter = sync == "reduce-scatter"
    flat = None
    if sync != "ddp":
        flat = FlatShards(student.parameters(), reduce_scatter=reduce_scatter)
        if is_main:
            LOG.info("%s, %.3f GiB per rank shard", sync, flat.weights[0].nbytes / 2**30)
    # Paired arms only read the EMA at export. After weight sync each rank can
    # advance its own FP32 shard from the same BF16 student as the full EMA.
    ema = ModelEMA(student, shard=spec.fixed_pairing and not spec.uses_teacher)
    fused_ema = args.fused_ema and device.type == "cuda" and (spec.fixed_pairing or spec.uses_teacher)
    student_net = VelocityNet(student, image_keys=camera_keys(spec.wrist_mask), packed=packed)
    net = student_net
    ddp_net = None
    if world > 1 and not reduce_scatter:
        ddp_net = ddp(net, args.accum == 1, {
            "device_ids": [device.index] if device.type == "cuda" else None,
            "gradient_as_bucket_view": True, "bucket_cap_mb": 100})
        net = ddp_net
    # no_sync() microbatches accumulate outside the reducer. Keep their
    # existing bucket views or a second full gradient set is allocated.
    paired_ddp = spec.fixed_pairing and ddp_net is not None
    if args.compile:
        net = torch.compile(net, mode="default", dynamic=False)
        if reference_net is not None:
            reference_net = torch.compile(reference_net, mode="default", dynamic=False)
    net.train()

    optim = MasterWeightAdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                              flat_shards=flat,
                              weight_decay=WEIGHT_DECAY, max_buffer_bytes=512 * 2**20 if spec.fixed_pairing else None)
    objective = (spec.name if spec.fixed_pairing
                 else ("fm_only" if args.arm == "augfm" else "sd"))
    sd_schedule = (None if not spec.needs_sd else {
        "start_update": args.sd_start + 1, "ramp_updates": args.sd_ramp, "lambda": args.sd_lambda})
    color_aug_meta = ({
        "enabled": True, "brightness": 0.3, "contrast": 0.4, "saturation": 0.5,
        "independent_views": True, "gamma": False, "spatial": False,
    } if spec.color_aug else None)
    if spec.color_aug and pair_axes:
        color_aug_meta = {**color_aug_meta, "enabled": False, "independent_views": False}
    meta = {
        "objective": objective,
        "arm": args.arm,
        "views": list(spec.views),
        "paired_loss": spec.paired_loss,
        "reference_teacher": spec.teacher,
        "wrist_mask": spec.wrist_mask,
        "fixed_pairing": spec.fixed_pairing,
        "pairing_version": spec.version,
        "flow_samples": spec.flow_samples if spec.is_v3 else 1,
        "time_beta": list(spec.time_beta) if spec.time_beta is not None else None,
        "color_aug": color_aug_meta,
        "sensor_aug": (sensor_config(args.sensor_aug_prob)
                       if spec.is_v3 and not pair_axes else None),
        "shared_prompt": False if pair_axes else spec.shared_prompt,
        "consistency_shrink": spec.consistency_shrink,
        "consistency_average": "valid_samples_over_k" if spec.is_v3 else "single_sample",
        "data_protocol": PROTOCOL_V3 if spec.is_v3 else None,
        "sd_view": SD_VIEW[args.arm],
        "sd_schedule": sd_schedule,
        "camera_slots_replaced": list(AEFD_CAMERAS) if args.arm == MAIN_ARM else [],
        "init": init_identity,
        "norm_stats": str(Path(args.norm_stats).resolve()),
        "data": str(Path(args.data).resolve()),
        "paraphrase_file": str(Path(args.paraphrase_file).resolve()),
        "seed": args.seed,
        "world_size": world,
        "train_max_token_len": args.train_max_token_len,
        "ema_decay": EMA_DECAY,
        "ema_shards": ema.world,
        "ema_dtype": "fp32",
        "ema_cadence": "every_optimizer_update",
        "fused_ema_enabled": fused_ema,
        "fused_reference_enabled": fused_ema and spec.uses_teacher,
        "freeze_expert": False,
        "frozen_unused_parameters": frozen_unused,
        "trainable_parameters": parameter_report,
        "training_embedding_rows": len(vocabulary.rows) if vocabulary is not None else None,
        "paired_sync": sync,
        "packed_attention": packed,
        "training_text_width": inputs.packed_token_len or inputs.max_token_len,
        "online_aug_prob": args.online_aug_prob,
        "paraphrase_prob": (axes_cfg["axis_probs"]["language"] if pair_axes
                            else args.paraphrase_prob),
        "clean_fm_prob": float("clean" in spec.views),
        "clean_fm_weight": float("clean" in spec.views) / len(spec.views),
        "paired_distance_mask": "recorded_steps_first_7" if spec.fixed_pairing else None,
        "optimizer_precision": "fp32_master",
        "input_contract": {
            "discrete_state": False,
            "state": "raw_simulator",
            "state_normalization": "inputs_quantile_once",
            "action_horizon": config.action_horizon,
            "action_dim": config.action_dim,
            "real_action_dim": ACTION_DIM_REAL,
            "max_token_len": config.max_token_len,
            "wrist_mask": spec.wrist_mask,
        },
        "args": vars(args),
    }
    if axes_cfg is not None:
        meta["axes"] = axes_cfg
    if spec.fixed_pairing:
        meta.update(dataset.manifest_identity,
                    paraphrase_file_sha256=hashlib.sha256(args.paraphrase_file.read_bytes()).hexdigest())
    if is_main and spec.is_v3:
        meta.update(training_fingerprints(args.norm_stats))
        (out / "training.json").write_text(json.dumps(meta, indent=1, default=str))

    metrics_file = (out / "metrics.jsonl").open("a", buffering=1) if is_main else None
    started = run_started = time.perf_counter()
    diagnostic_forwards = 0
    window_steps = 0
    window_fm = torch.zeros((), device=device)
    window_sd = torch.zeros((), device=device)
    window_rows = torch.zeros((), device=device)
    window_views = torch.zeros((), device=device)
    window_ref = torch.zeros((), device=device)
    pair_names = ("fm_clean", "fm_perturbed", "gap", "w_sum", "w_sq", "w_zero", "w_one",
                  "w_interior", "w_active", "gap_active", "gap_interior",
                  "alpha_sum", "alpha_sq", "active_samples", "both_active", "direction_agree",
                  "alpha_zero", "alpha_one")
    window_pair = {name: torch.zeros((), device=device) for name in pair_names}
    aug_keys = ["paraphrased", *(f"{side}_{op}" for side in ("clean", "perturbed") for op in SENSOR_OPS)]
    aug_counts = Counter()
    window_clip = 0.0
    axis_rows = []
    reference_forwards_total = 0
    reference_synced = reference_model is None
    was_active = False
    model_color_jitter = bool(spec.color_aug and not pair_axes)
    timing = device.type == "cuda" and (args.benchmark or os.environ.get("AEFD_TIMING") == "1")

    def save(update: int, name: str) -> None:
        info = meta | {"step": update}
        if is_main:
            save_student(student, out, name, norm_stats, info | {"weights": "student"})
        if is_main or ema.world > 1:
            save_ema(ema, student, out, f"{name}_ema", norm_stats, info)
        if is_main:
            LOG.info("saved %s and %s", out / name, out / f"{name}_ema")

    try:
        for step in range(args.steps):
            weight = sd_weight(step, lam=args.sd_lambda, start=args.sd_start, ramp=args.sd_ramp)
            active = weight > 0.0
            should_log = ((step + 1) % args.log_every == 0 or step == args.steps - 1
                          or (active and not was_active) or step + 1 in diagnostic_steps)
            mark = _StepTimer() if timing and should_log else None
            if reference_model is not None and active and not reference_synced:
                ema.copy_into(reference_model)
                reference_synced = True
                if mark is not None:
                    mark("reference_init")
            for group in optim.param_groups:
                group["lr"] = lr_at(step, args)

            fm_sum = torch.zeros((), device=device)
            sd_sum = torch.zeros((), device=device)
            rows = 0
            step_ref = 0
            for micro in range(args.accum):
                if mark is not None:
                    mark("bookkeeping")
                    before_next = time.perf_counter()
                batch = next(batches)
                if mark is not None:
                    mark.next_host_ms += 1000 * (time.perf_counter() - before_next)
                    mark("next_gap")
                batch_axes = None
                with no_sync(None if micro == args.accum - 1 else ddp_net):
                    if spec.is_v3:
                        if pair_axes:
                            batch_axes = []
                        for sample in batch["meta"]:
                            aug_counts["paraphrased"] += int(sample["paraphrased"])
                            for side in ("clean", "perturbed"):
                                op = sample.get(f"sensor_{side}", "none")
                                aug_counts[f"{side}_{op}"] += 1
                            if batch_axes is not None:
                                batch_axes.append(str(sample["pair_axis"]))
                        terms = paired_step_v3(
                            net, student, inputs, batch, device, views=spec.views,
                            paired_loss=spec.paired_loss, weight=weight if active else 0.0,
                            samples=spec.flow_samples,
                            time_beta=spec.time_beta or (2.0, 3.0),
                            shrink=spec.consistency_shrink if spec.consistency_shrink is not None else 0.5,
                            color_jitter=model_color_jitter, dual_prompt=pair_axes,
                            perturbed_fm_weight=args.perturbed_fm_weight,
                            mark=mark)
                        micro_loss = terms.fm_row.mean() / args.accum
                        if spec.paired_loss is not None and active:
                            micro_loss = micro_loss + weight * terms.sd_row.mean() / args.accum
                    elif spec.fixed_pairing:
                        terms = paired_step(
                            net, student, inputs, batch, device, views=spec.views,
                            paired_loss=spec.paired_loss, weight=weight if active else 0.0, mark=mark)
                        micro_loss = terms.fm_row.mean() / args.accum
                        if spec.paired_loss is not None and active:
                            micro_loss = micro_loss + weight * terms.sd_row.mean() / args.accum
                    else:
                        terms = direct_step(
                            net, reference_net, student, inputs, batch, device, arm=args.arm,
                            weight=weight if active else 0.0, online_aug_prob=args.online_aug_prob,
                            mark=mark)
                        micro_loss = terms.demo_row.mean() / args.accum
                        if terms.reference_forward:
                            micro_loss = micro_loss + weight * terms.sd_row.mean() / args.accum
                    micro_loss.backward()
                if mark is not None:
                    mark("loss_backward_sync" if micro == args.accum - 1 else "loss_backward_local")
                if spec.fixed_pairing:
                    count = terms.fm_row.numel()
                    fm_sum += terms.fm_row.detach().float().sum()
                    sd_sum += terms.sd_row.detach().float().sum()
                    window_pair["fm_clean"].add_(terms.clean_row.detach().float().sum())
                    window_pair["fm_perturbed"].add_(terms.perturbed_row.detach().float().sum())
                    window_pair["gap"].add_(terms.gap_row.detach().float().sum())
                    rows += count
                    window_views += count * terms.views
                    if pair_axes:
                        axis_rows.append((
                            batch_axes,
                            terms.weight_row.detach(),
                            terms.alpha_row.detach(),
                            terms.active_row.detach(),
                            terms.gap_row.detach(),
                            terms.direction_agree_row.detach(),
                        ))
                    if spec.paired_loss == "msd" and active:
                        w = terms.weight_row.detach()
                        on = terms.active_row
                        on_float = on.float()
                        interior = on & (w > 0) & (w < 1)
                        gap = terms.gap_row.detach()
                        window_pair["w_active"].add_(on_float.sum())
                        window_pair["w_sum"].add_((w * on_float).sum())
                        window_pair["w_sq"].add_((w * w * on_float).sum())
                        window_pair["w_zero"].add_(((w == 0) & on).float().sum())
                        window_pair["w_one"].add_(((w == 1) & on).float().sum())
                        window_pair["w_interior"].add_(interior.float().sum())
                        window_pair["gap_active"].add_((gap * on_float).sum())
                        window_pair["gap_interior"].add_((gap * interior.float()).sum())
                        if spec.is_v3:
                            alpha = terms.alpha_row.detach()
                            both = terms.both_active_row
                            window_pair["alpha_sum"].add_((alpha * on_float).sum())
                            window_pair["alpha_sq"].add_((alpha * alpha * on_float).sum())
                            window_pair["alpha_zero"].add_(((alpha == 0) & on).sum())
                            window_pair["alpha_one"].add_(((alpha == 1) & on).sum())
                            window_pair["active_samples"].add_(terms.active_samples.detach().float().sum())
                            window_pair["both_active"].add_(both.float().sum())
                            window_pair["direction_agree"].add_(terms.direction_agree_row.detach().float().sum())
                else:
                    fm_sum += terms.demo_row.detach().float().sum()
                    sd_sum += terms.sd_row.detach().float().sum()
                    rows += terms.demo_row.numel()
                    window_views += terms.demo_row.numel()
                    if terms.reference_forward:
                        step_ref += 1

            if mark is not None:
                mark("bookkeeping")
            if step == 0 and paired_ddp and args.accum > 1:
                _prepare_accumulation_buckets(ddp_net)
            if reduce_scatter:
                flat.average_gradients()
                if mark is not None:
                    mark("reduce_scatter")
                clip_norm = flat.clip_grad_norm(args.clip)
            else:
                clip_norm = clip_grad_norm_fp32(student.parameters(), max_norm=args.clip)
            if mark is not None:
                mark("clip")
            diagnostic_due = step + 1 in diagnostic_steps
            keep_grads = ((paired_ddp and (args.accum > 1 or diagnostic_due))
                          or (reduce_scatter and args.accum > 1))
            optimizer_ema_step(optim, ema, EMA_DECAY, reference_model, reference_synced,
                               fused_ema=fused_ema and reference_synced, mark=mark,
                               keep_grad_buffers=keep_grads)
            diagnostic = None
            if diagnostic_due:
                if spec.is_v3:
                    diagnostic = run_paired_diagnostics_v3(
                        student=student, student_net=student_net, model=student, inputs=inputs,
                        batches=diagnostic_batches, device=device, world=world, accum=args.accum,
                        views=spec.views, paired_loss=spec.paired_loss, weight=weight,
                        samples=spec.flow_samples, time_beta=spec.time_beta or (2.0, 3.0),
                        shrink=spec.consistency_shrink if spec.consistency_shrink is not None else 0.5,
                        gradient_net=net if ddp_net is None else None,
                        color_jitter=model_color_jitter, dual_prompt=pair_axes,
                        perturbed_fm_weight=args.perturbed_fm_weight)
                    passes = 2 + diagnostic["sampled"]["num_steps"] + int(spec.needs_sd and active)
                    # Velocity and gradient forwards batch both flow samples.
                    # Euler sampling uses a single shared starting noise.
                    diagnostic_forwards += passes * args.accum * world
                    if reduce_scatter:
                        flat.reset_gradients()
                elif spec.fixed_pairing:
                    diagnostic = run_paired_diagnostics(
                        student=student, student_net=student_net, model=student, inputs=inputs,
                        batches=diagnostic_batches, device=device, world=world, accum=args.accum,
                        views=spec.views, paired_loss=spec.paired_loss, weight=weight,
                        gradient_net=net if ddp_net is None else None)
                    # Per microbatch: velocity, Euler samples, FM gradient, optional SD gradient.
                    passes = 2 + diagnostic["sampled"]["num_steps"] + int(spec.needs_sd and active)
                    diagnostic_forwards += passes * args.accum * world
                    if reduce_scatter:
                        flat.reset_gradients()
                else:
                    diagnostic = run_diagnostics(
                        student=student, student_net=student_net, reference_net=reference_net,
                        model=student, inputs=inputs, batches=diagnostic_batches, device=device,
                        world=world, accum=args.accum, arm=args.arm, weight=weight,
                        online_aug_prob=args.online_aug_prob)
                if mark is not None:
                    mark("diagnostic")
            window_fm += fm_sum
            window_sd += sd_sum
            window_rows += rows
            window_ref += step_ref
            window_clip += clip_norm
            window_steps += 1
            reference_forwards_total += step_ref * world

            was_active = active
            should_save = args.save_every and (step + 1) % args.save_every == 0 and step + 1 < args.steps
            if not should_log:
                if should_save:
                    save(step + 1, f"step_{step + 1}")
                continue

            stats = torch.stack([window_fm, window_sd, window_rows, window_views, window_ref,
                                 *(window_pair[name] for name in pair_names)])
            if spec.is_v3:
                aug_stats = torch.tensor([aug_counts[key] for key in aug_keys], dtype=stats.dtype, device=device)
                stats = torch.cat((stats, aug_stats))
            axis_offset = int(stats.numel())
            if pair_axes:
                axis_tracker = AxisStatsTracker()
                if axis_rows:
                    axes_flat = [axis for row in axis_rows for axis in row[0]]
                    weights = torch.cat([row[1] for row in axis_rows]).cpu().numpy()
                    alphas = torch.cat([row[2] for row in axis_rows]).cpu().numpy()
                    active_rows = torch.cat([row[3] for row in axis_rows]).cpu().numpy()
                    gaps = torch.cat([row[4] for row in axis_rows]).cpu().numpy()
                    agrees = torch.cat([row[5] for row in axis_rows]).cpu().numpy()
                    axis_tracker.update(
                        axes_flat, weight_row=weights, alpha_row=alphas,
                        active_row=active_rows, gap_row=gaps, direction_agree_row=agrees)
                axis_tensor = torch.tensor(axis_tracker.sums_array(), dtype=stats.dtype, device=device)
                stats = torch.cat((stats, axis_tensor.flatten()))
            if dist.is_initialized():
                dist.all_reduce(stats)
            stats = stats.cpu()
            fm_value = float(stats[0] / stats[2]) if float(stats[2]) else 0.0
            sd_value = float(stats[1] / stats[2]) if float(stats[2]) else 0.0
            global_ref = int(float(stats[4]))
            now = time.perf_counter()
            record = {
                "step": step + 1,
                "lr": lr_at(step, args),
                "arm": args.arm,
                "sd_view": SD_VIEW[args.arm],
                "fm_demo": fm_value,
                "sd": sd_value,
                "sd_weight": weight,
                "reference_forwards": global_ref,
                "reference_forwards_total": reference_forwards_total,
                "ema_updates": ema.updates,
                "ema_decay": EMA_DECAY,
                "grad_norm": window_clip / max(1, window_steps),
                "step_s": (now - started) / max(1, window_steps),
            }
            if spec.fixed_pairing:
                values = dict(zip(pair_names, stats[5:5 + len(pair_names)].tolist(), strict=True))
                total_rows = float(stats[2])
                microbatches = (step + 1) * args.accum
                record |= {
                    "objective": objective,
                    "pairs": int(total_rows),
                    "supervised_views": int(float(stats[3])),
                    "pairs_per_second": args.batch * args.accum / record["step_s"],
                    "views_per_second": args.batch * args.accum * len(spec.views) / record["step_s"],
                    "pairs_total": microbatches * args.batch,
                    "supervised_views_total": microbatches * args.batch * len(spec.views),
                    "training_forwards_total": microbatches * world,
                    "diagnostic_forwards_total": diagnostic_forwards,
                    "elapsed_wall_s": now - run_started,
                    "rank_seconds": (now - run_started) * world,
                    "fm_clean": values["fm_clean"] / total_rows if total_rows else 0.0,
                    "fm_perturbed": values["fm_perturbed"] / total_rows if total_rows else 0.0,
                    "sd_gap": values["gap"] / total_rows if total_rows else 0.0,
                }
                if spec.is_v3:
                    aug_start = 5 + len(pair_names)
                    counts = dict(zip(
                        aug_keys, stats[aug_start:aug_start + len(aug_keys)].int().tolist(), strict=True))
                    record["shared_rewrite_rate"] = counts["paraphrased"] / total_rows
                    for side in ("clean", "perturbed"):
                        drawn = {op: counts[f"{side}_{op}"] for op in SENSOR_OPS}
                        record[f"sensor_{side}_counts"] = drawn
                        record[f"sensor_{side}_rate"] = sum(drawn.values()) / total_rows
                    aug_counts.clear()
                if spec.paired_loss == "msd":
                    on = values["w_active"]
                    record["sd_active_rows"] = int(on)
                    if spec.is_v3:
                        both = values["both_active"]
                        active_samples = values["active_samples"]
                        record["sd_active_samples"] = int(active_samples)
                        record["sd_both_active_rows"] = int(both)
                        record["sd_direction_agree_rate"] = (
                            values["direction_agree"] / both if both > 0 else 0.0)
                    if on > 0:
                        mean = values["w_sum"] / on
                        variance = max(values["w_sq"] / on - mean * mean, 0.0)
                        record |= {
                            "sd_weight_mean": mean,
                            "sd_weight_std": variance ** 0.5,
                            "sd_weight_zero_share": values["w_zero"] / on,
                            "sd_weight_one_share": values["w_one"] / on,
                            "sd_weight_interior_share": values["w_interior"] / on,
                            "sd_gap_interior_share": (
                                values["gap_interior"] / values["gap_active"]
                                if values["gap_active"] > 0 else 0.0),
                        }
                        if spec.is_v3:
                            alpha_mean = values["alpha_sum"] / on
                            alpha_var = max(values["alpha_sq"] / on - alpha_mean * alpha_mean, 0.0)
                            record |= {
                                "sd_alpha_mean": alpha_mean,
                                "sd_alpha_std": alpha_var ** 0.5,
                                "sd_alpha_zero_share": values["alpha_zero"] / on,
                                "sd_alpha_one_share": values["alpha_one"] / on,
                            }
            if pair_axes:
                axis_sums = stats[axis_offset:].numpy().reshape(len(AXES), AXIS_STAT_FIELDS)
                record.update(summarize_axis_sums(axis_sums, AXES))
                axis_rows.clear()
            if mark is None:
                record["rng_fingerprints"] = rank_fingerprints()
            else:
                per_rank = _rank_log_values((rng_fingerprint(), mark.result()))
                record["rng_fingerprints"] = [fingerprint for fingerprint, _ in per_rank]
                record["sampled_step_by_rank"] = [values for _, values in per_rank]
            if diagnostic is not None:
                record["diagnostics"] = diagnostic
            if device.type == "cuda":
                record["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
                if is_main:
                    torch.cuda.reset_peak_memory_stats()
            if is_main:
                LOG.info(json.dumps(record))
                metrics_file.write(json.dumps(record) + "\n")
                metrics_file.flush()
            window_fm.zero_()
            window_sd.zero_()
            window_rows.zero_()
            window_views.zero_()
            window_ref.zero_()
            for value in window_pair.values():
                value.zero_()
            window_clip = 0.0
            window_steps = 0
            started = time.perf_counter()

            if should_save:
                save(step + 1, f"step_{step + 1}")

        if not args.benchmark:
            save(args.steps, "final")
        if dist.is_initialized():
            dist.barrier()
    finally:
        if metrics_file is not None:
            metrics_file.close()
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
