# ECSD integration checklist

- Base code: pinned submodule `third_party/starVLA` (upstream `985c223`, 2026-10-08). The overlay lives in `ride_vla/frameworks/`, not in the submodule.
- Training entrypoint: `python -m ride_vla.train` registers `IntentVLA`, applies StarVLA's config compatibility pass, and runs its trainer with `ride_vla.trainer.RideVLATrainer`.
- Verify required action tokens were added to tokenizer and action-query positions are contiguous (`<|action_0|>...<|action_{K-1}|>`).
- Verify VLM image tokens expand as expected and the additional Visual-Action Memory is consumed by the DiT (`IMAGE_TOKEN_INDEX=151655` for the pinned Qwen3-VL processor).
- Verify teacher and student flow trajectories share `time`, `noise`, `action`, `state` tensors (`ecsd_core.shared_flow_inputs`).
- Verify student VLM, memory and action expert receive gradients; teacher receives none.
- Trainer must backpropagate the differentiable total (`output_dict["loss"]`) and update EMA exactly once per successful optimizer step, after the accumulation guard.
- No DeepSpeed ZeRO-3 EMA support in this prototype; `ecsd_core.ema_update_modules` aborts on sharded parameters.
- Real GPU forward/backward and rollout evaluations are required before claims of model validity.

## Smoke validation status

Passed on 2026-10-21 (1 GPU, frozen VLM, batch 1, 20 steps):

```bash
bash scripts/train_libero.sh smoke
```

Observed: training completed, `ecsd_ema_step == 20`, final checkpoint reloaded with 0 missing / 0 unexpected keys, and `predict_action` returned `(1, 8, 7)` finite actions. 8-GPU distributed training and closed-loop LIBERO rollouts are still pending.
