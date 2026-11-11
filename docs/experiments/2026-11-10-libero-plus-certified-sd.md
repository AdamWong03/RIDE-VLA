# LIBERO-plus, certified self-distillation arms @ 30000

Zero-shot LIBERO-plus for the two certified-SD arms (`docs/CERTIFIED_SD.md`): same cache,
same initial weights, same schedule, differing only in the target used on trusted rollout
samples. This is the first run of the method with a real teacher.

| field | value |
|---|---|
| date | 2026-11-10 12:00 → 18:39 (training) · 21:00 → 23:30 (eval) |
| code | `certified-sd` + this commit (queue-mode eval, signed-gripper serving) |
| teacher | `lerobot/pi05_libero_finetuned_quantiles_v044` → converted to StarVLA keys at `openpi_converted_protocol/pi05_libero_ft/model.safetensors` |
| teacher run dir | `$RUN_ROOT_DIR/teacher_ft` (`action_horizon: 50`, `gripper_convention: signed`, its own quantile stats) |
| teacher sanity check | LIBERO 1 trial/task, spatial+object: **18/20 = 90%** (9/10, 9/10) |
| cache | `outputs/certified/gen1_ft`, 4619 episodes / 59.1 GiB, `teacher_id=gen1_ft`, τ=1 only, 3324 (72%) trusted (3/3) |
| generation | 8178 attempts → 4619 stored (56%), 8×A100, `--taus 1.0 --quota 15` |
| config | `configs/libero_pi05_certified_sd.yaml`, `train_variant: certified_sd`, `physical_state.share: 0.5` |
| training | 30k steps, 8×A100, per-device batch 8; teacher arm 6.7 h (0.80 s/step), label arm 5.2 h (0.62 s/step) |
| eval | two 8×A100 pods, `eval_libero_plus.sh --gpus 8 --shards 6 --queue --chunk 20`, 503 chunks each, ~2.5 h |
| baseline | `pfsd_w0` @ 30000 ([PAIRED_FLOW_SD.md](../PAIRED_FLOW_SD.md) §"Arms"), same base weights, no generated data |

## Protocol

Unchanged from [2026-10-30](2026-10-30-libero-plus-pi05-ecsd-steps30000.md): 10030 tasks
across four suites, 1 trial per task, seed 7, `num_steps_wait 10`, `unnorm_key franka`,
8-step open-loop chunks. The client is the patched `third_party/starVLA` revision used by
`eval_libero_plus.sh`. Results are per-chunk JSONs (`libero_*_from*.json`) under
`<run>/results/libero_plus/logs/<ckpt dir>/`; the paired table below comes from
`tools/analyze_libero_plus_paired.py`, which also verifies per-shard category counts against
`task_classification.json` and that every benchmark task appears exactly once.

`--queue` is new in this run: 503 chunks of ≤20 tasks are claimed from one shared queue by
48 workers instead of each suite being pinned to two GPUs. Every chunk was claimed exactly
once (503/503) and produced a JSON (503/503) on both arms.

## Result

| arm | target on trusted samples | LIBERO-plus |
|---|---|---|
| `label` | the successful action chunk | **8760/10030 = 87.34%** |
| `teacher` | the frozen teacher's velocity `v_T` | 8481/10030 = 84.56% |

Paired per-task comparison (`--a teacher --b label`): 334 tasks won by `teacher` only, 613
by `label` only, **Δ = −2.78 points, McNemar p < 0.001**.

| suite | teacher | label | Δ |
|---|---|---|---|
| libero_spatial | 2138/2402 = 89.01% | 2170/2402 = 90.34% | +1.33 |
| libero_object | 2200/2518 = 87.37% | 2257/2518 = 89.63% | +2.26 |
| libero_goal | 2139/2591 = 82.55% | 2231/2591 = 86.11% | +3.55 |
| libero_10 | 2004/2519 = 79.56% | 2102/2519 = 83.45% | +3.89 |

Per perturbation category (pooled, Δ = label − teacher):

| track | teacher | label | Δ | p |
|---|---|---|---|---|
| Robot Initial States | 932/1550 = 60.1% | 996/1550 = 64.3% | **+4.13** | <0.001 |
| Language Instructions | 1296/1537 = 84.3% | 1368/1537 = 89.0% | +4.68 | <0.001 |
| Background Textures | 1024/1076 = 95.2% | 1061/1076 = 98.6% | +3.44 | <0.001 |
| Light Conditions | 1092/1142 = 95.6% | 1122/1142 = 98.2% | +2.63 | <0.001 |
| Sensor Noise | 1468/1601 = 91.7% | 1506/1601 = 94.1% | +2.37 | 0.001 |
| Objects Layout | 1299/1525 = 85.2% | 1326/1525 = 87.0% | +1.77 | 0.013 |
| Camera Viewpoints | 1370/1599 = 85.7% | 1381/1599 = 86.4% | +0.69 | 0.474 |

(`libero_spatial` alone is the one place `teacher` wins, +4.79 on Camera Viewpoints, p = 0.005;
it does not survive pooling.)

## Against the earlier arms

| run | data | LIBERO-plus |
|---|---|---|
| `LIBERO_ecsd` (GR00T, 50k) | recorded | 74.31% |
| `LIBERO_pi05_ecsd` | recorded | 86.84% |
| `LIBERO_pi05_ecsd_v2_visual` | recorded | 86.39% |
| `pfsd_w0` | recorded + online observation perturb | 84.66% |
| `pfsd_w1.0` | same + action-flow SD | 84.69% |
| `pfsd_state_cached` | + 84 generated episodes (Robot-Init column void) | 87.81% *(not comparable)* |
| **certified SD, `label`** | recorded + 4619 certified rollouts | **87.34%** |
| certified SD, `teacher` | same + `v_T` on trusted samples | 84.56% |

The `label` arm is +2.68 over `pfsd_w0` and +0.50 over the best previous arm measured with
the current client (`LIBERO_pi05_ecsd`, 86.84%). The `teacher` arm lands exactly on the
`pfsd_w0` baseline (−0.10), i.e. `v_T` cancelled the gain the certified data buys.

Caveat on cross-run comparison: `LIBERO_ecsd`…`pfsd_state_cached` were measured before the
patched client that reports per-category counts per shard, so only the two arms of this run
are strictly paired. The within-run conclusion does not depend on that.

## Why `v_T` loses

`v_T` is the teacher's **mean** velocity field for the pair `(ε, t)`. A grasp admits several
modes (approach from the left or the right, grasp high or low); the mean of two modes is a
trajectory through neither, so the student is supervised toward an unreachable point. The
successful-chunk label is one concrete mode and stays self-consistent. The training log
agrees: `teacher_label_gap` (MSE between `v_T` and that chunk's flow label, on the 7 real
channels) sat at ~1.0–1.1 throughout, while the demo and rollout losses were 1.5e-3 and
6e-3 — the teacher target is nowhere near the successful action it was meant to smooth.
Where every repeat succeeded the teacher's mean is a legitimate low-variance estimate of
the *same single mode*; here it is not.

## What this settles

`docs/CERTIFIED_SD.md` §6 listed "whether `teacher` beats `label` is open" — it does not.
The recommended arm is `label`: 2.8 points better, no teacher in memory (8.3 GiB checkpoint
instead of 16.6 GiB), and 30k steps in 5.2 h instead of 6.7 h.

The certified data itself is worth having: +2.68 points over the paired-FM control trained
from the same base weights, on the track the method targets (Robot Initial States 64.3% for
`label`, against 62.7% recorded for `pfsd_w0`).

## Not measured here

* Plain LIBERO (4 suites × 50 trials) for either arm.
* A `label` arm with the `pfsd_w0` initial weights instead of the release base, which would
  separate "certified data" from "training longer from a better starting point".
* Generation cost is not in the arms: 8×A100 for ~3.5 h produced the 4619 episodes that both
  arms share.
