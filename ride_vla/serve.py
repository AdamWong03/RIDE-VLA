"""Policy-server entrypoint: batched + compiled inference, same wire protocol.

``deployment.model_server.server_policy`` serves one observation at a time: it runs
``predict_action`` *inside the asyncio event loop*, so (a) a second client cannot be
served while the first one is inferring and (b) every request pays the full B=1
dispatch cost. On pi0.5 a B=1 request costs ~330 ms on an A6000, of which only ~15 ms
is GPU time: the 10-step flow sampler issues ~170 tiny ops per step over 8 action
tokens, so the request is CPU-dispatch-bound, and the 18-layer prefix prefill is the
only genuinely compute-bound part.

This entrypoint keeps the wire protocol and the eval protocol identical (same weights,
same sampler, same ``num_inference_steps``) and changes only *how* the requests are
executed:

* **batching** – concurrent clients' observations are collected for
  ``--batch_window_ms`` into one ``predict_action`` call, padded up to a bucket
  (1/2/4/.../``--max_batch``) so torch sees static shapes. Batching is numerically
  per-sample identical: the contraction dim of every GEMM is unchanged, and prompts
  are already padded to ``max_token_len``, so no sample sees another's tokens.
* **compile** – ``torch.compile`` over the vision tower and the denoise step
  (``--compile_mode``), which collapses the per-step dispatch into a few fused kernels
  (optionally CUDA graphs). Fused kernels round differently in the last bits; use
  ``--verify_compile`` to print the max action delta against the eager path.

Usage (drop-in for the old entrypoint):

    python -m ride_vla.serve --ckpt_path CKPT --port 6694 --use_bf16
    python -m ride_vla.serve --ckpt_path CKPT --port 6694 --use_bf16 \
        --max_batch 8 --batch_window_ms 4 --compile_mode reduce-overhead \
        --config_override framework.image_keys="[base_0_rgb,left_wrist_0_rgb]" \
        --config_override framework.max_token_len=150
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import socket
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ride_vla.frameworks import IntentVLA  # noqa: F401  (registers "IntentVLA")
from ride_vla.frameworks import PI05Intent  # noqa: F401  (registers "PI05Intent")

from deployment.model_server.policy_wrapper import PolicyServerWrapper
from deployment.model_server.seed_utils import set_seed_everywhere
from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer  # noqa: F401

logger = logging.getLogger("ride_vla.serve")

try:  # websockets>=12 ships the asyncio implementation used by the upstream server
    from websockets.exceptions import ConnectionClosed as _ConnectionClosed
except Exception:  # pragma: no cover - very old websockets
    class _ConnectionClosed(Exception):  # type: ignore[no-redef]
        pass

# Batch buckets keep torch.compile/CUDA-graph shapes static: at most one graph per
# bucket instead of one per observed batch size.
_BUCKETS = (1, 2, 4, 8, 16, 32)


#: Gripper conventions in checkpoints this stack serves. Every client we have
#: (``eval_libero.py``'s ``_binarize_gripper_open`` and
#: ``sim_adapter.policy_gripper_to_sim``) reads a ``[0, 1]`` channel with ``1 = open``.
#: A checkpoint trained in LeRobot's LIBERO convention emits ``[-1, +1]`` with
#: ``-1 = open``. Mapping at the server keeps the clients free of a per-checkpoint
#: branch and makes the convention a property of the checkpoint, next to its stats.
GRIPPER_CONVENTIONS = ("unsigned", "signed")


def apply_gripper_convention(actions: "np.ndarray", convention: str, index: int = 6):
    """``unsigned``: unchanged. ``signed``: ``-1 = open, +1 = close`` -> ``1 = open, 0 = close``."""
    if convention == "unsigned":
        return actions
    if convention != "signed":
        raise ValueError(f"unknown gripper convention {convention!r}; expected one of {GRIPPER_CONVENTIONS}")
    if actions.shape[-1] <= index:
        raise ValueError(f"cannot remap gripper: action width {actions.shape[-1]} <= {index}")
    remapped = np.array(actions, dtype=np.float64, copy=True)
    remapped[..., index] = (1.0 - remapped[..., index]) / 2.0
    return remapped


def _bucket(n: int) -> int:
    for b in _BUCKETS:
        if n <= b:
            return b
    return _BUCKETS[-1]


# ----------------------------------------------------------------- framework build
def build_serving_framework(
    ckpt_path: str,
    config_overrides: Optional[Sequence[str]] = None,
    framework_name: Optional[str] = None,
    drop_teacher: bool = True,
    bf16: bool = True,
):
    """Build + load exactly the framework the checkpoint was trained with.

    ``baseframework.from_pretrained`` cannot do this for a RIDE-VLA checkpoint: it
    rebuilds from the checkpoint's ``config.yaml`` and *strict*-loads the state dict,
    but a training run rewrites ``framework.name`` to the upstream class
    (``PI0._init_runtime_config`` sets ``config.framework.name = self.model_name``), so
    it would build ``PI05`` -- a class with no EMA teacher -- and then reject the
    ``ecsd_teacher.*``/``ecsd_ema_step``/``teacher_ready`` entries. The tolerant,
    shape-filtering loader the *trainer* uses (``load_pretrained_checkpoint``) is the
    right path here, so this function builds the model and calls it directly.
    """
    from starVLA.model.framework.base_framework import build_framework, merge_config_overrides
    from starVLA.model.framework.share_tools import dict_to_namespace, read_mode_config

    cfg, norm_stats = read_mode_config(ckpt_path)
    overrides: List[str] = list(config_overrides or [])
    if framework_name is None:
        # A training run rewrites `framework.name` to the upstream class
        # (PI0._init_runtime_config), so a pi0.5 ECSD checkpoint says "PI05" and would
        # be rebuilt as the upstream class, which has no EMA teacher and strict-loads.
        cfg_name = str(cfg.get("framework", {}).get("name", ""))
        variant = str(cfg.get("framework", {}).get("train_variant", "") or "")
        if cfg_name in ("PI05", "Pi05") and variant and variant != "base":
            framework_name = "PI05Intent"
            logger.warning(
                "checkpoint config says framework.name=%s with train_variant=%s -> building %s",
                cfg_name, variant, framework_name,
            )
    if framework_name:
        overrides.append(f"framework.name={framework_name}")
    if drop_teacher:
        merged = merge_config_overrides(cfg, overrides)
        variant = merged.get("framework", {}).get("train_variant")
        if variant not in (None, "base"):
            # The teacher is 3.6B frozen parameters that inference never touches.
            logger.info("serving with framework.train_variant=base (was %r); teacher skipped", variant)
            overrides.append("framework.train_variant=base")
    if bf16:
        overrides.append("framework.precision=bfloat16")

    cfg = merge_config_overrides(cfg, overrides)
    cfg["framework"]["name"] = framework_name or cfg["framework"]["name"]
    cfg["trainer"] = {**(cfg.get("trainer") or {}), "pretrained_checkpoint": None}
    model = build_framework(cfg=dict_to_namespace(cfg))
    model.load_pretrained_checkpoint(ckpt_path)
    model.norm_stats = norm_stats
    model.eval()
    return model


# --------------------------------------------------------------------------- compile
def compile_inference_path(framework, mode: str = "reduce-overhead", compile_vision: bool = False) -> List[tuple]:
    """Compile the launch-bound pieces of the pi0.5 inference path, in place.

    ``PI0.sample_actions`` (the eval path) never goes through ``joint_layers_impl``
    (that is the *training* path), so ``PI05_JOINT_COMPILE`` does nothing here. What a
    request actually runs is: SigLIP per camera view, an 18-layer prefix prefill, and
    10 denoise steps over 8 action tokens. A B=1 denoise step costs ~28 ms of CPU
    dispatch for ~5 ms of GPU work (a profile of 3 steps: 40 ms CPU, 14 ms CUDA), so
    the sampler is dispatch-bound; measured on 1x A6000 with the real checkpoint
    (fixed noise, ``num_inference_steps=10``):

        warmup path                        B=1        B=8 (per sample)
        eager                              329 ms     79 ms
        denoise_step compiled (default)    147 ms     59 ms
        denoise_step compiled (graphs)     114 ms     58 ms
        + vision tower compiled            138 ms     55 ms

    Returns ``[(owner, name, original)]`` so ``--verify_compile`` can compare against
    the eager path.
    """
    originals: List[tuple] = []

    def _wrap(owner, name: str):
        fn = getattr(owner, name, None)
        if fn is None or not callable(fn):
            return
        try:
            compiled = torch.compile(fn, mode=mode, dynamic=False)
        except Exception as exc:  # pragma: no cover - compile is optional
            logger.warning("torch.compile(%s.%s) unavailable: %s", type(owner).__name__, name, exc)
            return
        setattr(owner, name, compiled)
        originals.append((owner, name, fn))
        logger.info("compiled %s.%s (mode=%s)", type(owner).__name__, name, mode)

    # The vision tower is only ~10% of the call and, with CUDA graphs, its output
    # tensor is reused by the next replay (the caller keeps it across the prefix
    # prefill), which trips "accessing tensor output of CUDAGraphs that has been
    # overwritten". Opt-in, and only meaningful with --compile_mode default.
    if compile_vision:
        vlm = getattr(framework, "vlm", None)
        if vlm is not None:
            _wrap(vlm, "embed_image")
    _wrap(framework, "denoise_step")
    return originals


# --------------------------------------------------------------------------- server
@dataclass
class _Pending:
    examples: List[dict]
    kwargs: Dict[str, Any]
    key: Tuple
    future: asyncio.Future
    request_id: Any = "default"


class BatchedPolicyServer:
    """websocket policy server that batches concurrent ``infer`` requests."""

    def __init__(
        self,
        policy: PolicyServerWrapper,
        *,
        host: str = "0.0.0.0",
        port: int = 10093,
        metadata: Optional[Dict] = None,
        max_batch: int = 8,
        window_ms: float = 4.0,
        idle_timeout: int = 1800,
        stats_interval: float = 60.0,
        gripper_convention: str = "unsigned",
    ) -> None:
        self._policy = policy
        self._gripper_convention = str(gripper_convention)
        self._host = host
        self._port = port
        self._metadata = dict(metadata or {})
        self._max_batch = max(int(max_batch), 1)
        self._window = max(float(window_ms), 0.0) / 1e3
        self._idle_timeout = int(idle_timeout)
        self._last_active = time.time()
        self._stats_interval = float(stats_interval)
        self._queue: asyncio.Queue = asyncio.Queue()
        # ONE dedicated inference thread, created before the first call: CUDA-graph
        # trees (torch.compile mode="reduce-overhead") keep their state in thread-local
        # storage, so the thread that captures a graph must be the thread that replays
        # it. A per-request `asyncio.to_thread` would land on arbitrary pool threads and
        # trip `assert torch._C._is_key_in_tls(...)` inside cudagraph_trees. One thread
        # also serialises GPU access, which is what a single CUDA context wants.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")
        self.stats = {"requests": 0, "batches": 0, "rows": 0, "infer_seconds": 0.0}

    # ---- lifecycle
    def serve_forever(self) -> None:
        asyncio.run(self._run())

    async def _run(self) -> None:
        import websockets.asyncio.server

        self._queue = asyncio.Queue()
        batcher = asyncio.create_task(self._batcher())
        async with websockets.asyncio.server.serve(
            self._handler, self._host, self._port, compression=None, max_size=None
        ) as server:
            logger.info(
                "batched server listening on %s:%s (max_batch=%d, window=%.1f ms, idle_timeout=%d)",
                self._host,
                self._port,
                self._max_batch,
                self._window * 1e3,
                self._idle_timeout,
            )
            asyncio.create_task(self._stats_logger())
            if self._idle_timeout > 0:
                await self._idle_watchdog(server)
            else:
                await asyncio.Future()
        batcher.cancel()

    async def _stats_logger(self) -> None:
        """Log batch throughput every ``--stats_interval`` seconds (0 = off)."""
        last = dict(self.stats)
        while True:
            await asyncio.sleep(max(self._stats_interval, 1))
            cur = dict(self.stats)
            dr = cur["requests"] - last["requests"]
            db = cur["batches"] - last["batches"]
            d_rows = cur["rows"] - last["rows"]
            d_s = cur["infer_seconds"] - last["infer_seconds"]
            if self._stats_interval > 0 and (dr or db):
                logger.info(
                    "stats: %d req in %d batch(es), mean batch %.1f, %.2f req/s, "
                    "mean batch infer %.0f ms (%.1f ms/sample)",
                    dr, db, (d_rows / db if db else 0.0), dr / self._stats_interval,
                    1e3 * d_s / db if db else 0.0, 1e3 * d_s / d_rows if d_rows else 0.0,
                )
            last = cur

    async def _idle_watchdog(self, server) -> None:
        while True:
            await asyncio.sleep(5)
            if time.time() - self._last_active > self._idle_timeout:
                logger.info("idle timeout (%ss) reached, shutting down", self._idle_timeout)
                server.close()
                return

    # ---- per connection
    async def _handler(self, websocket) -> None:
        from deployment.model_server.tools import msgpack_numpy

        logger.info("connection from %s", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))
        while True:
            try:
                msg = msgpack_numpy.unpackb(await websocket.recv())
                self._last_active = time.time()
                payload = msg.get("payload", msg)
                if msg.get("type") == "ping":
                    await websocket.send(
                        packer.pack({"status": "ok", "ok": True, "type": "ping", "request_id": msg.get("request_id")})
                    )
                    continue
                future: asyncio.Future = asyncio.get_running_loop().create_future()
                examples = payload.get("examples") or []
                kwargs = {k: v for k, v in payload.items() if k != "examples"}
                await self._queue.put(
                    _Pending(
                        examples=list(examples),
                        kwargs=kwargs,
                        key=(
                            kwargs.get("unnorm_key"),
                            bool(kwargs.get("use_ddim", True)),
                            int(kwargs.get("num_ddim_steps", 10) or 10),
                            # A batch shares one sampler call, so one noise scale.
                            float(kwargs.get("noise_scale", 1.0) or 1.0),
                        ),
                        future=future,
                        request_id=msg.get("request_id", "default"),
                    )
                )
                await websocket.send(packer.pack(await future))
            except _ConnectionClosed:
                logger.info("client disconnected")
                break
            except Exception:
                logger.exception("request failed")
                try:
                    await websocket.send(packer.pack({"status": "error", "ok": False, "error": traceback.format_exc()}))
                except Exception:
                    pass
                break

    async def run_in_inference_thread(self, fn, *fn_args, **fn_kwargs):
        """Run ``fn`` on the single inference thread (see ``_executor``)."""
        call = functools.partial(fn, *fn_args, **fn_kwargs)
        return await asyncio.get_running_loop().run_in_executor(self._executor, call)

    def run_in_inference_thread_sync(self, fn, *fn_args, **fn_kwargs):
        """Compile/warmup helper: block until the inference thread is done."""
        return self._executor.submit(fn, *fn_args, **fn_kwargs).result()

    # ---- batching worker
    async def _batcher(self) -> None:
        while True:
            first = await self._queue.get()
            batch = [first]
            deadline = time.monotonic() + self._window
            while len(batch) < self._max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self._queue.get(), remaining))
                except asyncio.TimeoutError:
                    break

            groups: Dict[Tuple, List[_Pending]] = {}
            for pending in batch:
                groups.setdefault(pending.key, []).append(pending)

            for key, group in groups.items():
                try:
                    await self._run_group(group)
                except Exception:
                    logger.exception("batch of %d failed", len(group))
                    tb = traceback.format_exc()
                    for pending in group:
                        if not pending.future.done():
                            pending.future.set_result({"status": "error", "ok": False, "error": {"message": tb}})

    async def _run_group(self, group: List[_Pending]) -> None:
        rows = [ex for pending in group for ex in pending.examples]
        kwargs = dict(group[0].kwargs)
        size = _bucket(len(rows))
        pad = size - len(rows)
        if pad:
            rows = rows + [dict(rows[-1]) for _ in range(pad)]

        started = time.monotonic()
        out = await self.run_in_inference_thread(self._policy.predict_action, rows, **kwargs)
        self.stats["requests"] += len(group)
        self.stats["batches"] += 1
        self.stats["rows"] += len(rows)
        self.stats["infer_seconds"] += time.monotonic() - started
        actions = apply_gripper_convention(np.asarray(out["actions"]), self._gripper_convention)

        cursor = 0
        for pending in group:
            n = len(pending.examples)
            chunk = actions[cursor : cursor + n]
            cursor += n
            if not pending.future.done():
                pending.future.set_result(
                    {
                        "status": "ok",
                        "ok": True,
                        "type": "inference_result",
                        "request_id": pending.request_id,
                        "data": {"actions": chunk},
                    }
                )

    def summary(self) -> Dict[str, int]:
        return dict(self.stats)


# --------------------------------------------------------------------------- warmup
def _warmup(server: "BatchedPolicyServer", wrapper: PolicyServerWrapper, args, examples: List[dict]) -> None:
    """Compile/warm the graphs for every batch bucket before serving."""
    if not args.warmup:
        return
    if args.warmup_buckets:
        sizes = sorted({_bucket(int(x)) for x in str(args.warmup_buckets).split(",") if x.strip()})
    else:
        sizes = sorted({_bucket(n) for n in range(1, int(args.max_batch) + 1)})
    for size in sizes:
        rows = (examples * size)[:size]
        started = time.time()
        try:
            server.run_in_inference_thread_sync(
                wrapper.predict_action, rows, **{"unnorm_key": None, "use_ddim": True, "num_ddim_steps": 10}
            )
        except Exception as exc:  # pragma: no cover - warmup is best effort
            logger.warning("warmup at B=%d failed: %s", size, exc)
            continue
        logger.info("warmup B=%d in %.1fs", size, time.time() - started)
    server._last_active = time.time()


def _dummy_examples(wrapper: PolicyServerWrapper, cfg: dict) -> List[dict]:
    """Synthetic observation matching the served config (only shapes matter)."""
    fw = wrapper._framework
    image_keys = list(getattr(fw, "image_keys", ["base_0_rgb"]))
    res = tuple(int(x) for x in getattr(fw, "image_resolution", (224, 224)))
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (res[0], res[1], 3), dtype=np.uint8)
    state_dim = 8
    try:
        proc = wrapper._get_processor(None)
        state_dim = int(sum(proc.state_key_dims.values())) or 8
    except Exception:
        pass
    return [
        {
            "image": [img.copy() for _ in image_keys],
            "lang": "pick up the black bowl and put it on the plate",
            "state": rng.uniform(-1, 1, size=(1, state_dim)).astype(np.float32),
        }
    ]


def _verify_compile(wrapper: PolicyServerWrapper, originals: List[tuple], examples: List[dict], mode: str, server: "BatchedPolicyServer" | None = None) -> None:
    """Log the action delta between the compiled and the eager inference path.

    The flow sampler draws fresh noise per call, so both paths are fed the *same*
    ``noise`` -- otherwise the delta is just "two different samples" (~2.0).
    """
    fw = wrapper._framework
    horizon, dim = int(fw.action_horizon), int(fw.action_dim)
    noise = torch.randn(len(examples), horizon, dim)
    def _call():
        return np.asarray(wrapper.predict_action([dict(ex) for ex in examples], noise=noise)["actions"])

    compiled = server.run_in_inference_thread_sync(_call) if server is not None else _call()
    for owner, name, fn in originals:
        setattr(owner, name, fn)
    try:
        eager = server.run_in_inference_thread_sync(_call) if server is not None else _call()
    finally:
        for owner, name, fn in originals:
            setattr(owner, name, torch.compile(fn, mode=mode, dynamic=False))
    delta = float(np.abs(compiled - eager).max()) if compiled.shape == eager.shape else float("nan")
    logger.info(
        "[verify_compile] max|compiled - eager| = %.2e on un-normalized actions in [%.3f, %.3f] "
        "(bf16 kernel rounding; the sampler is stochastic per call, so compare distributions "
        "rather than single chunks)",
        delta,
        float(compiled.min()),
        float(compiled.max()),
    )


# --------------------------------------------------------------------------- main
def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RIDE-VLA policy server (batched + compiled)")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--framework_name", type=str, default=None,
                        help="Registry name to build (default: the checkpoint config's framework.name, "
                             "which RIDE-VLA runs rewrite to the upstream class -- pass PI05Intent for a "
                             "pi0.5 ECSD checkpoint)")
    parser.add_argument("--drop_teacher", type=int, default=1,
                        help="1 = serve the student only (skips the frozen EMA teacher at load time)")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--idle_timeout", type=int, default=1800)
    parser.add_argument(
        "--config_override",
        action="append",
        default=[],
        help="key=value config override, repeatable (e.g. framework.max_token_len=150)",
    )
    parser.add_argument("--normalize_state", type=bool, default=True,
                        help="normalize client `state` with the training transform (default: on)")
    parser.add_argument("--max_batch", type=int, default=8,
                        help="max observations per predict_action call (default 8; 1 = old behaviour)")
    parser.add_argument("--batch_window_ms", type=float, default=4.0,
                        help="max extra latency spent collecting a batch (default 4 ms)")
    parser.add_argument("--compile", dest="compile", type=int, default=1,
                        help="1 = torch.compile the vision tower + denoise step (default), 0 = eager")
    parser.add_argument("--compile_mode", type=str, default="reduce-overhead",
                        help="torch.compile mode: reduce-overhead (CUDA graphs, default) | default | max-autotune")
    parser.add_argument("--compile_vision", type=int, default=0,
                        help="1 = also compile the SigLIP vision tower (~10%% of a call; needs --compile_mode default)")
    parser.add_argument("--warmup", type=int, default=1, help="1 = compile/warm batch buckets at startup")
    parser.add_argument("--stats_interval", type=float, default=60.0,
                        help="seconds between throughput log lines (0 = off); use it to size --shards")
    parser.add_argument("--warmup_buckets", type=str, default="",
                        help="comma-separated batch sizes to warm (default: every bucket up to --max_batch). "
                             "Each bucket costs one torch.compile (~1-3 min); un-warmed buckets compile on "
                             "first use.")
    parser.add_argument("--verify_compile", type=int, default=1,
                        help="1 = log max|compiled - eager| action delta at startup")
    parser.add_argument(
        "--gripper_convention", type=str, default=None, choices=GRIPPER_CONVENTIONS,
        help="Gripper channel of the checkpoint's action space. `unsigned` (default) = [0,1] with "
             "1 = open, which is what every client assumes; `signed` = [-1,+1] with -1 = open "
             "(LeRobot's LIBERO datasets, e.g. lerobot/pi05_libero_finetuned_quantiles_v044). "
             "Unset reads `framework.gripper_convention` from the checkpoint config, else unsigned.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = build_argparser().parse_args(argv)

    if args.seed is not None:
        set_seed_everywhere(args.seed)

    wrapper = PolicyServerWrapper(
        ckpt_path=args.ckpt_path,
        device="cuda",
        # The framework is built at the checkpoint's own precision (bf16 via
        # framework.precision); a second blanket `.to(bf16)` would also cast the
        # fp32 RMSNorm parameters that PI0.to_precision deliberately keeps in fp32,
        # i.e. it would serve a numerically different model from the one trained.
        use_bf16=False,
        config_overrides=args.config_override,
        normalize_state=args.normalize_state,
        framework=build_serving_framework(
            args.ckpt_path,
            config_overrides=args.config_override,
            framework_name=args.framework_name,
            drop_teacher=bool(args.drop_teacher),
            bf16=bool(args.use_bf16),
        ),
    )
    logger.warning(
        "[TRAIN/TEST CONSISTENCY CHECK] serving ckpt=%s — image views, image size, state "
        "and action normalization must match training. metadata=%s",
        args.ckpt_path,
        wrapper.metadata,
    )

    metadata = dict(wrapper.metadata)
    metadata["seed"] = args.seed
    # The gripper convention is a property of the checkpoint, so it is read from the run
    # config when the flag is absent. Resolving it here (rather than in the client) keeps
    # one implementation for the eval and the generation paths.
    gripper_convention = args.gripper_convention
    if gripper_convention is None:
        from starVLA.model.framework.share_tools import read_mode_config

        ckpt_cfg, _ = read_mode_config(args.ckpt_path)
        framework_cfg = (ckpt_cfg or {}).get("framework", {}) or {}
        gripper_convention = str(framework_cfg.get("gripper_convention", "unsigned") or "unsigned")
        logger.info("gripper convention from checkpoint config: %s", gripper_convention)
    metadata["gripper_convention"] = gripper_convention
    metadata.update(
        {
            "batched_server": True,
            "max_batch": int(args.max_batch),
            "batch_window_ms": float(args.batch_window_ms),
            "compile": bool(args.compile),
        }
    )
    server = BatchedPolicyServer(
        wrapper,
        host=args.host,
        port=args.port,
        metadata=metadata,
        max_batch=args.max_batch,
        window_ms=args.batch_window_ms,
        idle_timeout=args.idle_timeout,
        stats_interval=args.stats_interval,
        gripper_convention=gripper_convention,
    )

    examples = _dummy_examples(wrapper, {})
    if args.compile:
        originals = compile_inference_path(
            wrapper._framework, mode=args.compile_mode, compile_vision=bool(args.compile_vision)
        )
        if args.verify_compile and originals:
            try:
                _verify_compile(wrapper, originals, examples, args.compile_mode, server)
            except Exception:
                logger.exception("verify_compile failed (continuing)")
    _warmup(server, wrapper, args, examples)

    hostname = socket.gethostname()
    logger.info("serving on %s (%s:%s)", hostname, args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
