"""AEFD from pi05 Base with perturbed-only student data and two matched ablations.

L = mean_32(FM) + lambda(u) * mean_7(SD).  The teacher is a full-model FP32 EMA of the student;
lambda is 0 for updates 1..2000, ramps to 0.07 over updates 2001..4000, then stays fixed.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import logging
import math
import os
import random
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from aefd.arms import ARMS, MAIN_ARM, SD_VIEW
from aefd.checkpoint import save_ema, save_student
from aefd.data.pairset import PairedDataset, collate
from aefd.data.space import DatasetSpace
from aefd.diagnostics import run_diagnostics
from aefd.ema import ModelEMA
from aefd.flow import VelocityNet
from aefd.model import (
    ACTION_DIM_REAL,
    CAMERA_SLOTS,
    Inputs,
    build_model,
    freeze_unused_parameters,
    load_norm_stats,
    model_config,
)
from aefd.objective import (  # noqa: F401  (re-exported for tests and tools)
    AEFD_CAMERAS,
    DirectTerms,
    demo_row_loss,
    direct_step,
    flow_terms,
    reference_observation,
    sd_row_loss,
    student_observation,
    total_row_loss,
)
from aefd.optim import MasterWeightAdamW, clip_grad_norm_fp32
from aefd.real_robot_contract import (
    REAL_ACTION_DIM,
    REAL_ROBOT_AUGMENT_SLOTS,
    REAL_STATE_DIM,
    RealRobotPairedDataset,
    load_real_robot_norm_stats,
    validate_formal_real_robot_dataset,
    STATE_LAYOUT,
    ACTION_LAYOUT,
)
from aefd.real_robot_inputs import RealRobotInputs

LOG = logging.getLogger("aefd.train")

#: full-model FP32 EMA decay, one update per optimizer step
EMA_DECAY = 0.999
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

def parse_args(argv: Sequence[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--arm", choices=ARMS, default=MAIN_ARM,
                   help="aefd (default), augfm without distillation, or same_view with a matched teacher input")
    p.add_argument("--dataset-kind", choices=("libero", "real_robot"), default="libero",
                   help="libero: original pairs_v2 cache + DatasetSpace; real_robot: formal real-robot converter output with the 7-D state/action contract")
    p.add_argument("--init", required=True, type=Path, help="released pi05_base_jax2pt checkpoint directory")
    p.add_argument("--norm-stats", type=Path, default=None,
                   help="norm_stats.json (required for libero; for real_robot defaults to <data>/norm_stats.json)")
    p.add_argument("--data", required=True, type=Path,
                   help="libero pairs_v2 cache directory, or real_robot formal converter output directory")
    p.add_argument("--paraphrase-file", type=Path, default=None,
                   help="verified LIBERO paraphrase bank (required for libero; unused for real_robot)")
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
    p.add_argument("--fused-ema", action=argparse.BooleanOptionalAction, default=True,
                   help="Fuse FP32 EMA and BF16 teacher updates on supported CUDA devices")
    p.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=True,
                   help="log teacher view errors and SD/FM gradient geometry at activation/full weight")
    args = p.parse_args(argv)

    if Path(args.init).resolve().name != "pi05_base_jax2pt":
        p.error(f"direct-from-Base must start from pi05_base_jax2pt, got {args.init}")
    if args.dataset_kind == "libero":
        if args.norm_stats is None:
            p.error("--norm-stats is required for --dataset-kind libero")
        if args.paraphrase_file is None:
            p.error("--paraphrase-file is required for --dataset-kind libero")
    else:
        # Real-robot data has its own 7-D quantile statistics shipped with the converter output;
        # the LIBERO paraphrase bank is never used (student and teacher keep one shared prompt).
        if args.norm_stats is None:
            args.norm_stats = args.data / "norm_stats.json"
        if args.paraphrase_file is not None:
            p.error("--paraphrase-file is not used for --dataset-kind real_robot; remove it")
        args.paraphrase_prob = 0.0
    if not 0 <= args.seed < 2**32:
        p.error("--seed must be a nonnegative 32-bit integer")
    if args.steps <= 0:
        p.error("--steps must be positive")
    if args.batch <= 0 or args.accum <= 0:
        p.error("--batch and --accum must be positive")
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
    for name in ("online_aug_prob", "paraphrase_prob"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            p.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    if args.arm == "augfm":
        args.sd_lambda = 0.0
    else:
        if not math.isfinite(args.sd_lambda) or args.sd_lambda <= 0:
            p.error("--sd-lambda must be finite and positive for an SD arm")
        if args.sd_start < 0 or args.sd_start >= args.steps:
            p.error("--sd-start must be inside the run")
        if args.sd_ramp < 1:
            p.error("--sd-ramp must be at least 1 update")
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
    if step < args.warmup:
        return args.lr * (step + 1) / (args.warmup + 1)
    progress = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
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


def build_reference_model(student):
    """Copy Base before enabling student checkpointing. No second load or random draw."""
    return copy.deepcopy(student).requires_grad_(False).eval()


def optimizer_ema_step(optim, ema: ModelEMA, decay: float, reference_model=None,
                       reference_synced: bool = False, *, fused_ema: bool = False, mark=None) -> None:
    """Advance the EMA only after the optimizer has synchronized the student weights."""
    optim.step(mark=mark)
    optim.zero_grad(set_to_none=True)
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


def _tensor_collate(samples):
    """Keep the dataset NumPy-only, then expose the stacked arrays to DataLoader pinning."""
    if torch.utils.data.get_worker_info() is not None:
        # NumPy IPC packed the old arrays in C order. Stack directly into a shared tensor
        # with the same strides so the GPU augmentation keeps its reduction order.
        return collate(samples, stack=torch.utils.data.default_collate)
    batch = collate(samples)
    return {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
            for key, value in batch.items()}


def paired_loader(dataset: PairedDataset, batch: int, *, workers: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=2**62, generator=generator)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch, sampler=sampler, num_workers=workers, collate_fn=_tensor_collate,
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

    real_robot = args.dataset_kind == "real_robot"
    config = model_config(action_horizon=args.action_horizon)
    if config.discrete_state_input:
        raise SystemExit("direct-from-Base pins pi05_libero: discrete state input must be off")
    if real_robot:
        # Formal contract is checked before loading the 3.6B model: refuses test_only, mock,
        # dry-run, rejected/unqualified episodes and malformed camera/view/norm contracts.
        dataset_contract = validate_formal_real_robot_dataset(args.data)
        if int(dataset_contract["action_horizon"]) != int(args.action_horizon):
            raise SystemExit(
                f"--action-horizon {args.action_horizon} does not match converter dataset horizon "
                f"{dataset_contract['action_horizon']}; re-convert with the matching horizon"
            )
        dataset_norm_stats = (Path(args.data) / "norm_stats.json").resolve()
        if Path(args.norm_stats).resolve() != dataset_norm_stats:
            raise SystemExit(
                f"real-robot training must use the converter's norm_stats.json at {dataset_norm_stats}, got {args.norm_stats}"
            )
        norm_stats = load_real_robot_norm_stats(dataset_norm_stats, expected_test_only=False)
        inputs = RealRobotInputs(norm_stats=norm_stats, action_dim=config.action_dim,
                                 max_token_len=args.train_max_token_len, discrete_state=False, reject_truncation=True)
        space = None
        paraphrases = None
        augment_slots = REAL_ROBOT_AUGMENT_SLOTS
    else:
        dataset_contract = None
        norm_stats = load_norm_stats(args.norm_stats)
        inputs = Inputs(norm_stats=norm_stats, action_dim=config.action_dim,
                        max_token_len=args.train_max_token_len, discrete_state=False, reject_truncation=True)
        space = DatasetSpace.from_norm_stats(norm_stats)
        paraphrases = load_paraphrases(args.paraphrase_file)
        augment_slots = None
    init_identity = checkpoint_identity(args.init)

    out = Path(args.out)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        try:
            with (out / "args.json").open("x") as stream:
                json.dump(vars(args), stream, indent=1, default=str)
        except FileExistsError as exc:
            raise SystemExit(f"existing run at {out}; choose a fresh --out or --tag") from exc
    if real_robot:
        dataset = RealRobotPairedDataset(
            args.data, horizon=args.action_horizon, seed=args.seed * 1000 + rank,
            split="train", include_clean=args.arm == MAIN_ARM, contract=dataset_contract)
    else:
        dataset = PairedDataset(
            args.data, space=space, horizon=args.action_horizon, seed=args.seed * 1000 + rank,
            max_resident=128, max_bytes=1 * 2**30, paraphrases=paraphrases,
            paraphrase_prob=args.paraphrase_prob, include_clean=args.arm == MAIN_ARM)
    if args.batch % world:
        raise SystemExit(f"--batch {args.batch} is not divisible by world size {world}")
    micro_batch = args.batch // world
    batches = paired_loader(dataset, micro_batch, workers=args.workers, seed=args.seed * 1000 + rank)
    diagnostic_batches = None
    diagnostic_steps: set[int] = set()
    if args.diagnostics and args.arm != "augfm":
        if real_robot:
            diagnostic_dataset = RealRobotPairedDataset(
                args.data, horizon=args.action_horizon, seed=args.seed * 104729 + 7919 + rank,
                split="train", include_clean=args.arm == MAIN_ARM, contract=dataset_contract)
        else:
            diagnostic_dataset = PairedDataset(
                args.data, space=space, horizon=args.action_horizon,
                seed=args.seed * 104729 + 7919 + rank, max_resident=32, max_bytes=1 * 2**30,
                paraphrases=paraphrases, paraphrase_prob=args.paraphrase_prob, include_clean=args.arm == MAIN_ARM)
        diagnostic_batches = paired_loader(diagnostic_dataset, micro_batch, workers=0,
                                           seed=args.seed * 104729 + rank + 1)
        diagnostic_steps = {update for update in (args.sd_start + 1, args.sd_start + args.sd_ramp)
                            if 1 <= update <= args.steps}
    if is_main:
        LOG.info("data: %s", json.dumps(dataset.cache_summary() | {
            "paraphrase_prob": args.paraphrase_prob, "online_aug_prob": args.online_aug_prob}))

    student = build_model(config, args.init, device)
    reference_model = None
    reference_net = None
    if args.arm != "augfm":
        reference_model = build_reference_model(student)
        reference_net = VelocityNet(reference_model, image_keys=CAMERA_SLOTS).eval()

    if args.grad_checkpoint:
        student.gradient_checkpointing_enable()
    frozen_unused = freeze_unused_parameters(student)
    parameter_report = trainable_parameter_report(student, frozen_unused)

    ema = ModelEMA(student)
    fused_ema = args.fused_ema and reference_model is not None and device.type == "cuda"
    student_net = VelocityNet(student, image_keys=CAMERA_SLOTS)
    net = student_net
    ddp_net = None
    if world > 1:
        ddp_net = ddp(net, args.accum == 1, {
            "device_ids": [device.index] if device.type == "cuda" else None,
            "gradient_as_bucket_view": True, "bucket_cap_mb": 100})
        net = ddp_net
    if args.compile:
        net = torch.compile(net, mode="default", dynamic=False)
        if reference_net is not None:
            reference_net = torch.compile(reference_net, mode="default", dynamic=False)
    net.train()

    optim = MasterWeightAdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                              weight_decay=1e-10)
    meta = {
        "objective": "fm_only" if args.arm == "augfm" else "sd",
        "arm": args.arm,
        "sd_view": SD_VIEW[args.arm],
        "sd_schedule": None if args.arm == "augfm" else {
            "start_update": args.sd_start + 1, "ramp_updates": args.sd_ramp, "lambda": args.sd_lambda},
        "camera_slots_replaced": list(AEFD_CAMERAS) if args.arm == MAIN_ARM else [],
        "init": init_identity,
        "norm_stats": str(Path(args.norm_stats).resolve()),
        "data": str(Path(args.data).resolve()),
        "paraphrase_file": None if args.paraphrase_file is None else str(Path(args.paraphrase_file).resolve()),
        "dataset_kind": args.dataset_kind,
        "seed": args.seed,
        "train_max_token_len": args.train_max_token_len,
        "ema_decay": EMA_DECAY,
        "ema_dtype": "fp32",
        "ema_cadence": "every_optimizer_update",
        "fused_reference_enabled": fused_ema,
        "freeze_expert": False,
        "frozen_unused_parameters": frozen_unused,
        "trainable_parameters": parameter_report,
        "online_aug_prob": args.online_aug_prob,
        "paraphrase_prob": args.paraphrase_prob,
        "clean_fm_prob": 0.0,
        "optimizer_precision": "fp32_master",
        "input_contract": {
            "discrete_state": False,
            "state": "real_robot_joint_gripper_raw" if real_robot else "raw_simulator",
            "state_normalization": "inputs_quantile_once",
            "state_dim": REAL_STATE_DIM if real_robot else None,
            "action_horizon": config.action_horizon,
            "action_dim": config.action_dim,
            "real_action_dim": ACTION_DIM_REAL,
            "max_token_len": config.max_token_len,
        },
        "args": vars(args),
    }
    if real_robot:
        assert dataset_contract is not None
        meta["real_robot_contract"] = {
            "schema_version": "aefd-real-robot-training/1",
            "real_state_dim": REAL_STATE_DIM,
            "real_action_dim": REAL_ACTION_DIM,
            "model_action_dim": config.action_dim,
            "state_layout": list(STATE_LAYOUT),
            "action_layout": list(ACTION_LAYOUT),
            "normalization": "quantile_q01_q99_no_clip",
            "padding": "zero_after_normalize_to_32",
            "fm_channels": config.action_dim,
            "sd_channels": ACTION_DIM_REAL,
            "student_cameras": ["external_b", "wrist"],
            "teacher_cameras": ["external_a", "wrist"],
            "shared_wrist_augmented": False,
            "augment_slots": [bool(v) for v in REAL_ROBOT_AUGMENT_SLOTS],
            "same_view_teacher": "reuse_student_observation_verbatim",
            "image_rotation_deg": 0,
            "image_preprocess": "RGB, aspect-preserving bilinear resize + centered black pad to 224, no rotation",
            "paraphrase_bank": None,
            "formal_dataset_only": True,
            "dataset": {
                "mode": dataset_contract["mode"],
                "formal": dataset_contract["formal"],
                "test_only": dataset_contract["test_only"],
                "action_horizon": dataset_contract["action_horizon"],
                "samples_train": dataset_contract["samples_train"],
                "samples_val": dataset_contract["samples_val"],
                "episodes_accepted": dataset_contract["episodes_accepted"],
                "norm_stats_digest": dataset_contract["norm_stats_digest"],
                "task_id": dataset_contract["task_id"],
                "instruction": dataset_contract["instruction"],
            },
        }

    metrics_file = (out / "metrics.jsonl").open("a", buffering=1) if is_main else None
    started = time.time()
    window_steps = 0
    window_fm = torch.zeros((), device=device)
    window_sd = torch.zeros((), device=device)
    window_rows = torch.zeros((), device=device)
    window_ref = torch.zeros((), device=device)
    window_clip = 0.0
    reference_forwards_total = 0
    reference_synced = reference_model is None
    was_active = False
    timing = device.type == "cuda" and os.environ.get("AEFD_TIMING") == "1"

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
                with no_sync(None if micro == args.accum - 1 else ddp_net):
                    terms = direct_step(
                        net, reference_net, student, inputs, batch, device, arm=args.arm,
                        weight=weight if active else 0.0, online_aug_prob=args.online_aug_prob, mark=mark,
                        augment_slots=augment_slots)
                    micro_loss = terms.demo_row.mean() / args.accum
                    if terms.reference_forward:
                        micro_loss = micro_loss + weight * terms.sd_row.mean() / args.accum
                        step_ref += 1
                    micro_loss.backward()
                if mark is not None:
                    mark("loss_backward_sync" if micro == args.accum - 1 else "loss_backward_local")
                fm_sum += terms.demo_row.detach().float().sum()
                sd_sum += terms.sd_row.detach().float().sum()
                rows += terms.demo_row.numel()

            if mark is not None:
                mark("bookkeeping")
            clip_norm = clip_grad_norm_fp32(student.parameters(), max_norm=args.clip)
            if mark is not None:
                mark("clip")
            optimizer_ema_step(optim, ema, EMA_DECAY, reference_model, reference_synced,
                               fused_ema=fused_ema, mark=mark)
            diagnostic = None
            if (step + 1) in diagnostic_steps:
                diagnostic = run_diagnostics(
                    student=student, student_net=student_net, reference_net=reference_net,
                    model=student, inputs=inputs, batches=diagnostic_batches, device=device,
                    world=world, accum=args.accum, arm=args.arm, weight=weight,
                    online_aug_prob=args.online_aug_prob, augment_slots=augment_slots)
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
            if not should_log:
                if args.save_every and is_main and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
                    save_student(student, out, f"step_{step + 1}", norm_stats,
                                 meta | {"step": step + 1, "weights": "student"})
                    save_ema(ema, student, out, f"step_{step + 1}_ema", norm_stats,
                             meta | {"step": step + 1})
                continue

            stats = torch.stack([window_fm, window_sd, window_rows, window_ref])
            if dist.is_initialized():
                dist.all_reduce(stats)
            fm_value = float(stats[0] / stats[2]) if float(stats[2]) else 0.0
            sd_value = float(stats[1] / stats[2]) if float(stats[2]) else 0.0
            global_ref = int(float(stats[3]))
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
                "step_s": (time.time() - started) / max(1, window_steps),
            }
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
            window_ref.zero_()
            window_clip = 0.0
            window_steps = 0
            started = time.time()

            if args.save_every and is_main and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
                save_student(student, out, f"step_{step + 1}", norm_stats,
                             meta | {"step": step + 1, "weights": "student"})
                save_ema(ema, student, out, f"step_{step + 1}_ema", norm_stats,
                         meta | {"step": step + 1})

        if is_main:
            student_path = save_student(student, out, "final", norm_stats,
                                        meta | {"step": args.steps, "weights": "student"})
            ema_path = save_ema(ema, student, out, "final_ema", norm_stats, meta | {"step": args.steps})
            LOG.info("saved %s and %s", student_path, ema_path)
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
