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
import safetensors.torch
import torch

from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

from opsd.flow import sample_with_path
from opsd.inputs import (ASSET_ID, collate, input_transform, load_norm_stats, model_config, norm_stats_digest,
                         output_transform, to_observation)

log = logging.getLogger("opsd.serve")


class OpsdPolicy:
    def __init__(self, ckpt: str | Path, *, device: str = "cuda", num_steps: int = 10, action_horizon: int = 10,
                 paligemma_variant: str = "gemma_2b", action_expert_variant: str = "gemma_300m"):
        ckpt = Path(ckpt)
        self.cfg = model_config(action_horizon, paligemma_variant=paligemma_variant,
                                action_expert_variant=action_expert_variant)
        model = PI0Pytorch(self.cfg)
        safetensors.torch.load_model(model, str(ckpt / "model.safetensors"))
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")  # as openpi's policy loader
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.num_steps = int(num_steps)
        norm_stats = load_norm_stats(ckpt / "assets" / ASSET_ID)
        self.input_fn = input_transform(self.cfg, norm_stats)
        self.output_fn = output_transform(norm_stats)
        self.metadata = {"norm_digest": norm_stats_digest(norm_stats), "action_horizon": action_horizon,
                         "num_steps": self.num_steps, "ckpt": str(ckpt)}

    def infer(self, obs: dict) -> dict:
        obs = dict(obs)
        record = bool(obs.pop("record_path", False))
        seed = obs.pop("noise_seed", None)
        inputs = self.input_fn(obs)
        observation = to_observation(collate([inputs]), self.device)
        shape = (1, self.cfg.action_horizon, self.cfg.action_dim)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
        noise = torch.randn(shape, generator=generator, device=self.device, dtype=torch.float32)
        x0, path, times = sample_with_path(self.model, observation, noise, self.num_steps)
        chunk = x0[0].float().cpu().numpy()
        out = self.output_fn({"actions": chunk.copy(), "state": np.asarray(inputs["state"])})
        result = {"actions": np.asarray(out["actions"])}
        if record:
            result |= {"noise": noise[0].cpu().numpy(), "path": path[:, 0].float().cpu().numpy().astype(np.float16),
                       "times": times.float().cpu().numpy(), "chunk": chunk}
        return result


def main(argv=None) -> int:
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--action-horizon", type=int, default=10)
    p.add_argument("--paligemma-variant", default="gemma_2b")
    p.add_argument("--action-expert-variant", default="gemma_300m")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    policy = OpsdPolicy(args.ckpt, num_steps=args.num_steps, action_horizon=args.action_horizon,
                        paligemma_variant=args.paligemma_variant, action_expert_variant=args.action_expert_variant)
    log.info("serving %s on %s:%d (%s)", args.ckpt, args.host, args.port, policy.metadata)
    WebsocketPolicyServer(policy=policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
