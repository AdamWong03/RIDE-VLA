"""The registered LIBERO post-training experiment. Only the arm and training seed vary."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

STATS = Path("assets/physical-intelligence/libero/norm_stats.json")
INPUT_CONTRACT = {"action_horizon": 10, "discrete_state": False, "max_token_len": 200}
HORIZON = INPUT_CONTRACT["action_horizon"]
ACTION_DIM = 32
CONTROL_DIM = 7
SEEDS = (42, 43, 44)


class Arm(StrEnum):
    FM = "G1"
    DIRECT_VEL = "G2"
    SAME_VIEW = "G3"
    LONG_FM = "G1b"

    @property
    def distilled(self) -> bool:
        return self in (Arm.DIRECT_VEL, Arm.SAME_VIEW)

    @property
    def updates(self) -> int:
        return 12_000 if self is Arm.LONG_FM else 10_000


@dataclass(frozen=True)
class Recipe:
    batch: int = 64
    clean_fm_prob: float = 0.3
    online_aug_prob: float = 0.6
    warmup: int = 500
    peak_lr: float = 1e-5
    end_lr: float = 1e-6
    weight_decay: float = 1e-10
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    calibration_steps: int = 50
    grad_share: float = 0.5


RECIPE = Recipe()
