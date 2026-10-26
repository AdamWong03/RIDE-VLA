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

## pi0.5 variant (`PI05Intent`)

The same recipe is implemented on pi0.5 in `ride_vla/frameworks/pi05_intent.py`;
see `docs/PI05.md` for the concept mapping (evidence locus moves from DiT
cross-attention to action-expert states of the last N shared Gemma layers), the two
upstream pitfalls it works around (adaRMS dtype, raw-key checkpoint loading), and
the verified smoke results. Config `configs/libero_pi05_ecsd.yaml`, launcher
`scripts/train_pi05_ecsd.sh`, converter `tools/convert_lerobot_pi05.py`,
wiring check `RIDE_VLA/tests/check_pi05_intent.py`.

Items from the checklist above that change on pi0.5:

- There are no `<|action_i|>` query tokens and no `IMAGE_TOKEN_INDEX` expansion, so
  the token-layout and visual-memory checks do not apply.
- The teacher is a full-policy copy (PaliGemma + action expert), not a VLM copy:
  joint attention means a VLM-only teacher has no action-side interface.
- `freeze_modules: ecsd_teacher` is load-bearing on pi0.5 as well
  (`build_param_lr_groups` filters the optimizer by that string only).
- Teacher initialisation order differs: pi0.5 weights are loaded by the trainer
  *after* construction, so `PI05Intent` resyncs the teacher once on the first
  forward (`teacher_ready` buffer).
