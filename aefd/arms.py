"""Training arms: which observation views each arm supervises and what its auxiliary term is.

An arm is more than a name: each one states which observations the online model sees, whether
a frozen EMA reference model supplies a teacher view, which between-branch term is added, and
whether the wrist-masked paired protocol applies. Keeping those as data is what keeps the
historical arms bit-for-bit reproducible while adding the paired arms of the December 18 design.
"""
from __future__ import annotations

from dataclasses import dataclass

#: the default arm; must stay a valid historical arm
MAIN_ARM = "aefd"


@dataclass(frozen=True)
class Arm:
    """One controlled training arm.

    ``views``    observations the online model is supervised on, in order: ``"clean"`` and/or
                 ``"perturbed"``. Two views are run as one batched forward and averaged.
    ``teacher``  frozen EMA reference view: ``None``, ``"nominal"`` or ``"same"``. Historical
                 arms only; the paired arms have no EMA teacher.
    ``paired_loss`` auxiliary between-branch term: ``None``, ``"mse"`` (plain bidirectional MSE)
                 or ``"msd"`` (demonstration-guided mutual self-distillation).
    ``wrist_mask`` the wrist camera slot is zeroed and marked invalid in training and evaluation.
    ``online_aug`` the historical perturbed-only photometric augmentation.
    ``fixed_pairing`` each demonstration keeps one fixed offline variant.
    ``version`` selects the data/objective contract: ``"v2"`` is the historical joint
    perturbation protocol, ``"v3"`` is the camera-only full-training protocol.  v3 adds
    ``shared_prompt`` (one original or verified rewrite per pair), ``color_aug``
    (independent per-view RGB color jitter), ``flow_samples`` (K flow samples per pair
    sharing noise/time across views), ``time_beta`` and ``consistency_shrink``.
    """

    name: str
    views: tuple[str, ...]
    teacher: str | None = None
    paired_loss: str | None = None
    wrist_mask: bool = False
    online_aug: bool = True
    fixed_pairing: bool = False
    version: str = "v2"
    flow_samples: int = 1
    time_beta: tuple[float, float] | None = None
    color_aug: bool = False
    shared_prompt: bool = False
    consistency_shrink: float | None = None

    @property
    def uses_teacher(self) -> bool:
        return self.teacher is not None

    @property
    def needs_clean(self) -> bool:
        """Whether the loader must keep ``images_clean``: a clean view or a nominal teacher."""
        return "clean" in self.views or self.teacher == "nominal"

    @property
    def two_view(self) -> bool:
        return len(self.views) == 2

    @property
    def needs_sd(self) -> bool:
        """Whether the run requires a positive ``sd_lambda`` schedule."""
        return self.uses_teacher or self.paired_loss is not None

    @property
    def is_v3(self) -> bool:
        """Whether this arm uses the camera-only v3 data/objective contract."""
        return self.version == "v3"


_SPECS = (
    # historical direct-from-Base arms (docs/AEFD.md)
    Arm(MAIN_ARM, ("perturbed",), teacher="nominal"),
    Arm("augfm", ("perturbed",)),
    Arm("same_view", ("perturbed",), teacher="same"),
    # paired protocol, December 18 design (A..E)
    Arm("clean_fm", ("clean",), wrist_mask=True, online_aug=False, fixed_pairing=True),
    Arm("pert_fm", ("perturbed",), wrist_mask=True, online_aug=False, fixed_pairing=True),
    Arm("paired_fm", ("clean", "perturbed"), wrist_mask=True, online_aug=False, fixed_pairing=True),
    Arm("paired_mse", ("clean", "perturbed"), paired_loss="mse",
        wrist_mask=True, online_aug=False, fixed_pairing=True),
    Arm("paired_msd", ("clean", "perturbed"), paired_loss="msd",
        wrist_mask=True, online_aug=False, fixed_pairing=True),
    # paired camera-only v3, full training set, shared prompt, K=2 flow samples
    Arm("paired_fm_v3", ("clean", "perturbed"), wrist_mask=True, online_aug=False,
        fixed_pairing=True, version="v3", flow_samples=2, time_beta=(2.0, 3.0),
        color_aug=True, shared_prompt=True),
    Arm("paired_mse_v3", ("clean", "perturbed"), paired_loss="mse",
        wrist_mask=True, online_aug=False, fixed_pairing=True, version="v3",
        flow_samples=2, time_beta=(2.0, 3.0), color_aug=True, shared_prompt=True),
    Arm("paired_msd_v3", ("clean", "perturbed"), paired_loss="msd",
        wrist_mask=True, online_aug=False, fixed_pairing=True, version="v3",
        flow_samples=2, time_beta=(2.0, 3.0), color_aug=True, shared_prompt=True,
        consistency_shrink=0.5),
)


#: Defaults of the camera-only v3 paired protocol (overrides historical train.yaml defaults for v3 arms).
V3_DEFAULTS = {
    "steps": 30_000,
    "batch": 64,
    "accum": 3,
    "lr": 5e-5,
    "min_lr": 5e-6,
    "warmup": 1_000,
    "clip": 1.0,
    "action_horizon": 10,
    "online_aug_prob": 0.0,
    "paraphrase_prob": 0.5,
    "sensor_aug_prob": 0.30,
    "train_max_token_len": 48,
    "sd_start": 0,
    "sd_ramp": 500,
    "sd_lambda": 0.10,
    "seed": 42,
    "log_every": 20,
    "save_every": 10_000,
    "workers": 6,
    "grad_checkpoint": False,
    "compile": True,
    "compact_vocab": True,
    "packed_attention": True,
    "paired_sync": "reduce-scatter",
    "fused_ema": True,
    "diagnostics": True,
    # Phase 2 single-factor 4-axis options; off by default to preserve paired_*_v3.
    "pair_axes": False,
    "axis_probs": None,
    "photometric_params": None,
    "perturbed_fm_weight": 1.0,
}

ARM_SPECS: dict[str, Arm] = {arm.name: arm for arm in _SPECS}
ARMS: tuple[str, ...] = tuple(ARM_SPECS)

#: value recorded in ``aefd.json`` and metrics under ``sd_view`` (historical spelling kept)
SD_VIEW = {arm.name: (arm.teacher if arm.teacher is not None else arm.paired_loss or "none")
           for arm in _SPECS}


def arm_spec(name: str) -> Arm:
    try:
        return ARM_SPECS[name]
    except KeyError:
        raise ValueError(f"unknown arm {name!r}; known: {', '.join(ARMS)}") from None
