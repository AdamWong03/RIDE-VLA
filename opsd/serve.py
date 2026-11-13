"""Policy server: openpi's websocket protocol, plus what rollout collection needs.

    python -m opsd.serve --ckpt RUN/round0/final --port 8000

Request keys beyond the official client's (all optional, so the official
``examples/libero/main.py`` runs against this server unchanged):

* ``observation/reference``  uint8 frame for the reference slot -> the teacher's view.
* ``record_path``            also return ``noise``, ``path`` (every x_t of the Euler
                             sampler), ``times`` and ``chunk`` (x_0, model space).
* ``noise_seed``             draw the initial noise from this seed (reproducible rollouts).

Without those keys the computation is openpi's ``Policy.infer`` for ``pi05_libero``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from opsd.flow import sample_with_path
from opsd.inputs import (ASSET_ID, build_model, collate, input_transform, load_norm_stats, model_config,
                         norm_stats_digest, output_transform, to_observation)

log = logging.getLogger("opsd.serve")


class OpsdPolicy:
    def __init__(self, ckpt: str | Path, *, device: str = "cuda", num_steps: int = 10, action_horizon: int = 10,
                 paligemma_variant: str = "gemma_2b", action_expert_variant: str = "gemma_300m",
                 attention: str = "sdpa"):
        ckpt = Path(ckpt)
        self.cfg = model_config(action_horizon, paligemma_variant=paligemma_variant,
                                action_expert_variant=action_expert_variant)
        self.device = torch.device(device)
        self.model = build_model(self.cfg, ckpt, self.device, attention=attention).eval()
        self.num_steps = int(num_steps)
        norm_stats = load_norm_stats(ckpt / "assets" / ASSET_ID)
        self.input_fn = input_transform(self.cfg, norm_stats)
        self.output_fn = output_transform(norm_stats)
        self.metadata = {"norm_digest": norm_stats_digest(norm_stats), "action_horizon": action_horizon,
                         "num_steps": self.num_steps, "ckpt": str(ckpt)}

    def infer(self, obs: dict) -> dict:
        return self.infer_batch([obs])[0]

    def infer_batch(self, obs_list: list[dict]) -> list[dict]:
        """One forward for a whole batch of requests, one result per request.

        Requests differ only in their observation, their noise seed and whether they want the flow
        path recorded, so they stack: the transform pads every prompt to the same length and the
        images are already 224x224. Per-request noise is drawn from that request's own generator,
        exactly as a single-request call would, so results do not depend on the batch.
        """
        inputs, record, seeds = [], [], []
        for obs in obs_list:
            obs = dict(obs)
            record.append(bool(obs.pop("record_path", False)))
            seeds.append(obs.pop("noise_seed", None))
            inputs.append(self.input_fn(obs))
        observation = to_observation(collate(inputs), self.device)
        shape = (self.cfg.action_horizon, self.cfg.action_dim)
        noise = torch.cat([
            torch.randn((1, *shape), device=self.device, dtype=torch.float32,
                        generator=None if seed is None else torch.Generator(device=self.device).manual_seed(int(seed)))
            for seed in seeds])
        x0, path, times = sample_with_path(self.model, observation, noise, self.num_steps)
        results = []
        for i, inputs_i in enumerate(inputs):
            chunk = x0[i].float().cpu().numpy()
            out = self.output_fn({"actions": chunk.copy(), "state": np.asarray(inputs_i["state"])})
            result = {"actions": np.asarray(out["actions"])}
            if record[i]:
                result |= {"noise": noise[i].cpu().numpy(),
                           "path": path[:, i].float().cpu().numpy().astype(np.float16),
                           "times": times.float().cpu().numpy(), "chunk": chunk}
            results.append(result)
        return results


def main(argv=None) -> int:
    from opsd.batch_server import BatchedWebsocketPolicyServer
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--action-horizon", type=int, default=10)
    p.add_argument("--paligemma-variant", default="gemma_2b")
    p.add_argument("--action-expert-variant", default="gemma_300m")
    p.add_argument("--attn", choices=("eager", "sdpa"), default="sdpa")
    p.add_argument("--max-batch", type=int, default=16,
                   help="requests per forward; 1 disables batching (openpi's server)")
    p.add_argument("--batch-window-ms", type=float, default=3.0,
                   help="how long to wait for more requests before starting a batch")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    policy = OpsdPolicy(args.ckpt, num_steps=args.num_steps, action_horizon=args.action_horizon,
                        paligemma_variant=args.paligemma_variant, action_expert_variant=args.action_expert_variant,
                        attention=args.attn)
    log.info("serving %s on %s:%d (%s, max batch %d)", args.ckpt, args.host, args.port, policy.metadata,
             args.max_batch)
    if args.max_batch > 1:
        server = BatchedWebsocketPolicyServer(policy=policy, host=args.host, port=args.port,
                                              metadata=policy.metadata, max_batch=args.max_batch,
                                              batch_window_ms=args.batch_window_ms)
    else:
        server = WebsocketPolicyServer(policy=policy, host=args.host, port=args.port, metadata=policy.metadata)
    server.serve_forever()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
