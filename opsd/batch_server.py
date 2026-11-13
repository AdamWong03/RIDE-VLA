"""openpi's websocket server, with request batching in front of the policy.

One LIBERO episode is a serial loop of MuJoCo steps, so a client spends most of its time outside
the policy and the GPU idles between single-sample inferences. With a few clients per GPU the
requests arrive in bursts; this server collects everything that lands within a short window into
ONE forward and returns each request's own result. The protocol does not change: the official
`examples/libero/main.py` and openpi's client work as before, only faster (the timing field gains
`batch_ms` and `batch`).

    python -m opsd.serve --ckpt ... --port 8000 --max-batch 8 --batch-window-ms 3
"""
from __future__ import annotations

import asyncio
import logging
import time

import torch

from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets.frames

from openpi.serving.websocket_policy_server import WebsocketPolicyServer

log = logging.getLogger("opsd.batch_server")


class BatchedWebsocketPolicyServer(WebsocketPolicyServer):
    """``WebsocketPolicyServer`` whose ``infer`` calls go through one batching loop."""

    def __init__(self, policy, host: str = "0.0.0.0", port: int | None = None, metadata: dict | None = None,
                 *, max_batch: int = 16, batch_window_ms: float = 3.0) -> None:
        super().__init__(policy, host, port, metadata)
        self._policy = policy
        self._max_batch = max(1, int(max_batch))
        self._window = max(0.0, float(batch_window_ms) / 1000.0)
        self._queue: asyncio.Queue | None = None
        self._stats = {"batches": 0, "requests": 0}

    async def run(self):
        self._queue = asyncio.Queue()
        batcher = asyncio.create_task(self._batch_loop())
        try:
            await super().run()
        finally:
            batcher.cancel()

    async def _batch_loop(self) -> None:
        queue = self._queue
        while True:
            jobs = [await queue.get()]
            deadline = time.monotonic() + self._window
            while len(jobs) < self._max_batch:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                try:
                    jobs.append(await asyncio.wait_for(queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            started = time.monotonic()
            try:
                results = await self._infer([obs for obs, _ in jobs])
            except Exception as exc:  # noqa: BLE001 - forwarded to every waiting client
                for _, future in jobs:
                    if not future.done():
                        future.set_exception(exc)
                continue
            batch_ms = (time.monotonic() - started) * 1000
            self._stats["batches"] += 1
            self._stats["requests"] += len(jobs)
            if self._stats["batches"] % 200 == 0:
                log.info("%d batches, mean %.1f requests/batch", self._stats["batches"],
                         self._stats["requests"] / self._stats["batches"])
            for (_, future), result in zip(jobs, results):
                if not future.done():
                    result["server_timing"] = {"batch_ms": batch_ms, "batch": len(jobs)}
                    future.set_result(result)

    async def _infer(self, obs: list[dict]) -> list[dict]:
        """One forward; on out-of-memory, split the batch rather than failing the clients."""
        try:
            return await asyncio.to_thread(self._policy.infer_batch, obs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(obs) == 1:
                raise
            log.warning("out of memory on a batch of %d requests; splitting it", len(obs))
            middle = len(obs) // 2
            return await self._infer(obs[:middle]) + await self._infer(obs[middle:])

    async def _handler(self, websocket: _server.ServerConnection):
        log.info("connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))
        while True:
            try:
                obs = msgpack_numpy.unpackb(await websocket.recv())
                future = asyncio.get_running_loop().create_future()
                await self._queue.put((obs, future))
                await websocket.send(packer.pack(await future))
            except websockets.ConnectionClosed:
                log.info("connection from %s closed", websocket.remote_address)
                break
            except Exception:
                import traceback

                await websocket.send(traceback.format_exc())
                await websocket.close(code=websockets.frames.CloseCode.INTERNAL_ERROR,
                                      reason="Internal server error. Traceback included in previous frame.")
                raise
