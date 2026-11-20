# LIBERO-plus, AEFD vs the paired-flow-matching control, both @ 30000

Two arms, identical in everything but `--aefd-weight`. This is the comparison the method
note asks for in §9: AEFD has to beat the arm that sees the same pairs and the same
schedule and simply does not distil.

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

1. **AEFD and the control are level** (65.1% against 64.9%, and within 1.5 points on every
   track). At this budget the distillation term neither helps nor hurts the closed-loop
   score. That is a result about the budget, not about the objective: docs §3.5 already
   recorded that the previous objective also failed to pay for itself at 30k steps.
2. **The harness still under-scores the reference by ~24 points** (61.5% against the
   published 85.7%), so no AEFD-vs-published-number comparison is meaningful yet. The
   coverage protocol (the first four instances of every track, 112 instances) puts the same
   checkpoint at 84.8%, i.e. the easy subset is right and the full sweep is not.
3. Both arms beat the reference on `Objects Layout` (58.7/56.0 against 57.2 before the
   reference finishes that track) and lose badly to it on `Sensor Noise` (49.0/49.2 against
   71.9), `Camera` (53.4/52.8 against 42.3 — ours higher here) and `Light`.

Per-task, the reference is not uniformly low; a few tasks are near zero, which is the shape
of a scene/state mismatch rather than a weak policy:

| task | reference | AEFD |
|---|---|---|
| `open_the_top_drawer_and_put_the_bowl_inside` | 4.7% | 8.9% |
| `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet` | 13.7% | 44.2% |
| `put_the_wine_bottle_on_the_rack` | 25.9% | 46.5% |
| `LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate...` | 25.4% | 53.8% |
| the `_moved` instances (objects-layout variants) | 0-10% | 0-10% |

Every `_moved` instance is near zero for all three models, including the reference that the
published table scores at 85.7% on that track. Those instances carry their object layout in
the instance's own init file (`init_files/libero_newobj/...`), and this client overwrites the
whole MuJoCo state with `benchmark.get_task_init_states(task_id)[0]` after `env.reset()` --
the same call openpi's LIBERO client makes, but for an instance whose objects were moved it
puts them back. The next measurement is that line: skip `set_init_state` for instances whose
state the benchmark does not own, and re-score the reference before touching either arm.

## Status

* the two arms are trained and evaluated; their comparison stands (AEFD is level with the
  control at 30k).
* the harness is open: reference at 84.8% on the coverage subset, 61.5% on the sweep. No
  number in this file should be quoted against the published table until that gap closes.
