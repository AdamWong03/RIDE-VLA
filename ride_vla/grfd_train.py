"""GRFD entrypoint. Does NOT modify vanilla RIDE-VLA training or its checkpoints.

The pinned upstream LIBERO dataloader defaults to 16 PAST state frames.
GRFD instead needs precisely [t,...,t+H] from the *training demonstration*.
Changing the data config instance before the dataloader is constructed is
mandatory; otherwise the goal could unknowingly be a past pose.
"""
import argparse
from omegaconf import OmegaConf
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.trainer_utils.trainer_tools import normalize_dotlist_args
from starVLA.dataloader.gr00t_lerobot.registry import ROBOT_TYPE_CONFIG_MAP
import starVLA.training.train_starvla as starvla_train

from ride_vla.frameworks import IntentVLA  # noqa F401
from ride_vla.trainer import RideVLATrainer


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config_yaml',default='configs/libero_ecsd.yaml')
    parser.add_argument('--grfd_yaml',default='configs/grfd_override.yaml')
    args,others=parser.parse_known_args()
    cfg=OmegaConf.merge(OmegaConf.load(args.config_yaml), OmegaConf.load(args.grfd_yaml),
                        OmegaConf.from_dotlist(normalize_dotlist_args(others)))
    cfg=apply_config_compat(cfg)
    if str(cfg.framework.train_variant).lower()!='grfd':
        raise ValueError('GRFD entrypoint requires framework.train_variant=grfd')
    if cfg.datasets.vla_data.get('data_mix')!='libero_all':
        raise ValueError('The supplied future-pose dataset hook is only audited for libero_all')
    if not bool(cfg.datasets.vla_data.get('include_state',False)):
        raise ValueError('GRFD cannot train without future EEF state labels')
    horizon=int(cfg.framework.action_model.action_horizon)
    if horizon<1 or horizon>64:
        raise ValueError('Unsupported action_horizon')
    cfg.datasets.vla_data.state_action_dtype='float32'
    # This is the actual (registered) Libero4in1DataConfig instance used by
    # the loader, not a dead class definition or unconsumed YAML key.
    data_cfg=ROBOT_TYPE_CONFIG_MAP.get('libero_franka')
    if data_cfg is None:
        raise ValueError('No libero_franka DataConfig in pinned StarVLA')
    data_cfg.state_indices=list(range(horizon+1))
    state_cfg=data_cfg.modality_config().get('state')
    if state_cfg is None or list(state_cfg.delta_indices)!=list(range(horizon+1)):
        raise RuntimeError('Failed to configure future state indices')
    cfg.config_yaml=args.config_yaml
    starvla_train.VLATrainer=RideVLATrainer
    starvla_train.main(cfg)

if __name__=='__main__':
    main()
