"""Training entrypoint: register IntentVLA, then run StarVLA's trainer.

Usage is identical to the upstream entrypoint:

    python -m ride_vla.train --config_yaml configs/libero_ecsd.yaml \
        --run_root_dir /path/to/ckpt --run_id libero_ecsd
"""

import argparse

from omegaconf import OmegaConf

from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.trainer_utils.trainer_tools import normalize_dotlist_args
import starVLA.training.train_starvla as starvla_train

from ride_vla.frameworks import IntentVLA  # noqa: F401  (registers "IntentVLA")
from ride_vla.trainer import RideVLATrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", required=True)
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(normalize_dotlist_args(clipargs)))
    cfg = apply_config_compat(cfg)
    cfg.config_yaml = args.config_yaml

    starvla_train.VLATrainer = RideVLATrainer
    starvla_train.main(cfg)


if __name__ == "__main__":
    main()
