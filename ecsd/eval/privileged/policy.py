"""Replica of the existing inference policy with a request-local Gaussian draw."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ecsd.eval.libero_plus import checkpoint_stats, policy_batch, unnormalize_actions
from ecsd.eval.privileged.weights import checkpoint, describe
from ecsd.flow import sample_with_path
from ecsd.model import Inputs, build_model, load_norm_stats, model_config

WIDTH = 4


class Frozen:
    def __init__(self, name: str, lock_path: Path, pins: Path, *, graph: bool = False):
        torch.set_grad_enabled(False)
        torch.set_num_threads(1)
        self.device = torch.device("cuda:0")
        start = time.monotonic()
        ckpt = checkpoint(name)
        identity = json.loads(pins.read_text())[name]
        # File timestamps are local cache hints and may change when copying runs.
        if any(identity[k] != v for k, v in describe(name).items() if k != "mtime_ns"):
            raise ValueError(f"Changed checkpoint contract or normalization for {name}")
        cfg = model_config(action_horizon=10, discrete_state_input=False)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            print("loading", name, identity["sha256"], flush=True)
            copied = (ckpt / "model.safetensors").stat().st_mtime_ns != identity["mtime_ns"]
            if copied and describe(name, full=True)["sha256"] != identity["sha256"]:
                raise ValueError(f"Changed checkpoint {name}")
            self.model = build_model(cfg, ckpt, self.device).requires_grad_(False).eval()
            torch.cuda.synchronize()
            with contextlib.suppress(OSError, AttributeError), (ckpt / "model.safetensors").open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("Expected a frozen model")
        self.stats = load_norm_stats(checkpoint_stats(ckpt))
        self.inputs = Inputs(norm_stats=self.stats, action_dim=32, max_token_len=200, discrete_state=False)
        self.sampler = None
        self.check_batch(graph)
        print("ready", name, round(time.monotonic() - start, 2), "s", flush=True)

    def noise(self, seeds):
        return torch.stack(
            [
                torch.randn(
                    (10, 32),
                    device=self.device,
                    dtype=torch.float32,
                    generator=torch.Generator(device=self.device).manual_seed(int(s)),
                )
                for s in seeds
            ]
        )

    def inputs_for(self, queries):
        batch = policy_batch([q[:3] for q in queries])
        obs = self.inputs.observation(batch, image_key="images_perturbed", device=self.device)
        return obs, self.noise(q[3] for q in queries)

    @torch.inference_mode()
    def __call__(self, queries):
        # Fixed shape, so a different number of neighbours cannot select a different bf16 kernel.
        if len(queries) > WIDTH:
            return np.concatenate([self(queries[i : i + WIDTH]) for i in range(0, len(queries), WIDTH)])
        obs, noise = self.inputs_for(queries + [queries[0]] * (WIDTH - len(queries)))
        if self.sampler is None:
            prediction, _, _ = sample_with_path(self.model, obs, noise, num_steps=10)
        else:
            prediction = self.sampler(obs, noise)
        x = prediction[: len(queries), :, :7].cpu().numpy()
        return np.concatenate((x, unnormalize_actions(x, self.stats)), axis=-1)

    @torch.inference_mode()
    def check_batch(self, graph):
        rng = np.random.default_rng(42)
        queries = [
            (
                rng.integers(256, size=(2, 3, 224, 224), dtype=np.uint8),
                rng.normal(size=8).astype(np.float32),
                "open the drawer " + "now " * i,
                i + 2**40,
            )
            for i in range(WIDTH)
        ]
        x = self(queries)
        # pi0.5 with discrete_state_input=False carries the numerical state in the API,
        # but neither embeds it in the prompt nor projects it into the suffix.
        if not np.array_equal(x, self([(images, -state, text, key) for images, state, text, key in queries])):
            raise RuntimeError("Unexpected proprioception input path in the pinned pi0.5 contract")
        print("state-only substitution identical", len(queries), flush=True)
        if graph:
            from ecsd.eval.privileged.graph import Sampler

            obs, noise = self.inputs_for(queries)
            reference, _, times = sample_with_path(self.model, obs, noise, num_steps=10)
            self.sampler = Sampler(self.model, obs, noise, times)
            if not torch.equal(reference, self.sampler(obs, noise)):
                raise RuntimeError("CUDA graph changed the reference output")
        if (
            x.shape != (WIDTH, 10, 14)
            or not np.isfinite(x).all()
            or not np.array_equal(self(queries[::-1])[::-1], x)
            or not np.array_equal(self([queries[-1]])[0], x[-1])
        ):
            raise RuntimeError("Batch order or padding changes the policy output")
        print("order and padding checks", hashlib.sha256(x.tobytes()).hexdigest(), flush=True)
