# LIBERO-plus, AEFD vs the paired-flow-matching control, both @ 30000

Historical, uncorrected run. The recorded configuration differs only in `--aefd-weight`,
but evaluation subsets are incomplete and unequal. The source at `349fd86` also
normalises training state twice and applies AEFD to all 32 channels; the calibration
formula is incorrect (these runs report a fixed 0.2, not a calibrated value).
The corrected implementation must be evaluated anew; these numbers are retained
as an experiment record, not evidence that corrected AEFD succeeds or fails.

| field | value |
|---|---|
| date | 2026-11-19 20:0x -> 2026-11-20 02:1x |
| code | `349fd86` (this commit's parent tree; the two fixes it names are in it) |
| init | `pi05_base_pretrained` (openpi `gs://openpi-assets/checkpoints/pi05_base`) |
| model | pi0.5, horizon 8, action_dim 32, `discrete_state_input=True`, 10 Euler steps at eval |
| data | `data/libero/libero/pairs_v1`, 1536 episodes / 244 787 frames / 40 tasks, one root |
| schedule | 30 000 steps, global batch 32, lr 5e-5 constant, EMA 0.99 -> 0.9995 over 5 000 |
| AEFD arm | `--aefd-weight 0.2 --aefd-warmup 1000` |
| control arm | `--aefd-weight 0` (the distillation term is computed for logging and not applied) |
| cost | 0.936 s/step and 0.929 s/step, 8x A100-80G, ~7.8 h each |

Final training numbers, from `metrics.jsonl`:

| arm | `fm_demo` | `aefd` | `s/step` |
|---|---|---|---|
| `aefd_ds` | 0.0228 | 0.00413 | 0.936 |
| `fm_ds` | 0.0249 | 0.00623 (logged, weighted 0) | 0.929 |

Both checkpoints record their input contract in `aefd.json`:
`{"discrete_state": true, "action_horizon": 8, "action_dim": 32, "max_token_len": 200}`.

## Protocol

`ecsd/eval/libero_plus.py`, the benchmark's own protocol: 1 trial per instance, 10 030
instances over four suites, `num_steps_wait 10`, seed 7, 180-degree rotation then
`resize_with_pad 224`, 8-dim state (as prompt tokens), 5 of the chunk's 8 actions executed
open-loop, one environment per instance, per-suite step budgets 220/280/300/520.

## Results

Partial: 9 471 of 10 030 instances for the AEFD arm, 9 631 for the control, 9 311 for the
reference. The remaining units are still in the queue; the columns below are rates over what
ran, per track.

| run | instances | total | Background | Camera | Language | Light | Objects | Robot | Sensor |
|---|---|---|---|---|---|---|---|---|---|
| `aefd_ds` (lambda=0.2) | 9 471 | **65.1%** | 83.2 | 53.4 | 76.6 | 85.7 | 58.7 | 63.5 | 49.0 |
| `fm_ds` (lambda=0) | 9 631 | **64.9%** | 84.0 | 52.8 | 77.2 | 87.4 | 56.0 | 63.5 | 49.2 |
| `pi05_libero_v044` (reference) | 9 311 | 61.5% | 72.6 | 42.3 | 72.6 | 76.8 | 57.2 | 47.5 | 71.9 |

Published anchors for the same reference checkpoint: **85.7% total**, Camera 75.4, Robot
77.5, Language 85.6, Light 96.9, Background 94.6, Noise 89.7, Layout 85.7.

## What this says, and what it does not

1. **The reported partial rates are close** (65.1% and 64.9%), but they cover
   different task sets. No paired comparison or equivalence conclusion follows.
   The Objects Layout track differs by 2.7 points and Light by 1.7, so the earlier
   claim that every track was within 1.5 points was also incorrect.
2. **The reference is far below the cited published anchor** (61.5% versus 85.7%).
   The checkpoint/protocol equivalence has not been established. The 112-instance
   coverage score of 84.8% does not validate the full sweep.
3. AEFD/control are above the partial reference on Camera, Robot, Light and Background,
   and below it on Sensor Noise. Their unequal evaluated subsets prevent causal
   attribution. Control's Objects score (56.0) is below the reference's 57.2.

Per-task, the reference is not uniformly low; a few tasks are near zero, which is the shape
of a scene/state mismatch rather than a weak policy:

| task | reference | AEFD |
|---|---|---|
| `open_the_top_drawer_and_put_the_bowl_inside` | 4.7% | 8.9% |
| `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet` | 13.7% | 44.2% |
| `put_the_wine_bottle_on_the_rack` | 25.9% | 46.5% |
| `LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate...` | 25.4% | 53.8% |
| the `_moved` instances (objects-layout variants) | 0-10% | 0-10% |

The low `_moved` scores motivate checking the benchmark's init-state mapping.
The prior note hypothesised that applying `get_task_init_states(task_id)[0]` restores
the wrong object layout. This has not been verified from the benchmark assets or
replays. Skipping `set_init_state` on a filename pattern is not yet a justified fix.

## Status

- Both 30k arms have recorded partial evaluations; the evaluated subsets differ.
- Training input normalisation was inconsistent with evaluation in this revision.
- The reference protocol remains unresolved. Preserve this record, but establish a
  fresh matched baseline and rerun corrected training before judging AEFD.
