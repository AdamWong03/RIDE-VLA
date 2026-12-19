"""Training arms: which observation views each arm supervises and what its auxiliary term is.

An arm is more than a name: each one states which observations the online model sees, whether
a frozen EMA reference model supplies a teacher view, which between-branch term is added, and
whether the paired protocol (wrist masked, online augmentation off, fixed per-demonstration
pairs) applies.  Keeping those as data rather than ``if arm == ...`` branches is what keeps the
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
    ``online_aug`` the perturbed stream receives the online photometric augmentation.
    ``fixed_pairing`` each demonstration keeps one fixed perturbed variant and paraphrase.
    """

    name: str
    views: tuple[str, ...]
    teacher: str | None = None
    paired_loss: str | None = None
    wrist_mask: bool = False
    online_aug: bool = True
    fixed_pairing: bool = False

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
)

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
