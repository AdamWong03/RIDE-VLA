# LIBERO-plus, LIBERO_pi05_ecsd_v2_visual @ 30000

Zero-shot LIBERO-plus on the **ECSD-v2 (A)** arm: the baseline recipe with
`framework.ecsd.evidence_source: visual_attention` and nothing else changed
(method note: [ECSD_V2.md](../ECSD_V2.md)). This is the closed-loop result that note
was waiting for.

| field | value |
|---|---|
| date | 2026-11-02 13:21 → 2026-11-03 01:30 (12.2 h wall clock) |
| code | `e35f6f8` (eval script unchanged since `ca16896`); client = `third_party/starVLA` @ `985c223` + `patches/starVLA-pi05-eval.patch` + `patches/starVLA-pi05-speedups.patch` |
| checkpoint | `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints/LIBERO_pi05_ecsd_v2_visual/checkpoints/steps_30000_pytorch_model.pt` |
| run dir | `.../LIBERO_pi05_ecsd_v2_visual/` |
| config | `configs/libero_pi05_ecsd_v2_visual.yaml`, `framework.train_variant: ecsd`, `ecsd.evidence_source: visual_attention` |
| model | pi0.5 (PaliGemma SigLIP-400M + Gemma-2B, Gemma-300M action expert), 10 flow steps |
| training | 30k steps, 8 ranks (total batch 32, per-device 4), 18:28 → 22:54 = 4.4 h, 0.53 s/step, frozen EMA teacher |
| eval host | `ml-a100-ser201.nmg03` (A100 node), **4 GPUs used** (1 policy server + 6 client shards per suite) |
| baseline | `LIBERO_pi05_ecsd` @ 30000, [same protocol](2026-10-30-libero-plus-pi05-ecsd-steps30000.md) |

## Protocol

`scripts/eval_libero_plus.sh`, the benchmark's own protocol, identical to the baseline
record: **1 trial per task**, 10030 tasks over four suites (2402 / 2518 / 2591 / 2519),
`num_steps_wait 10`, seed 7, `unnorm_key franka`, bf16 server, `compile reduce-overhead`,
2 camera views + 150-token prompt (numerically inert reduced shape), EGL rendering on the
shard's own card.

Topology: **one batched server per suite** (GPU 0/1/2/3) and **6 client shards per GPU**,
so each shard covered a contiguous 401/420/432/420-task range. That is half the GPUs of
the baseline (which ran 2 GPUs per suite), i.e. the same protocol with fewer, larger
shards — the per-task protocol is unaffected.

```bash
CKPT=/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints/LIBERO_pi05_ecsd_v2_visual/checkpoints/steps_30000_pytorch_model.pt
bash scripts/eval_libero_plus.sh --ckpt "$CKPT" --gpus 4 --shards 6
```

## Results

| suite | success rate | tasks | baseline | delta | McNemar p |
|---|---|---|---|---|---|
| libero_spatial | 90.09% | 2164/2402 | 91.05% | -0.96 | 0.035 |
| libero_object | 90.43% | 2277/2518 | 91.10% | -0.68 | 0.168 |
| libero_goal | 82.09% | 2127/2591 | 83.29% | -1.20 | 0.021 |
| libero_10 | **83.25%** | 2097/2519 | 82.22% | **+1.03** | 0.065 |
| **all four** | **86.39%** | 8665/10030 | 86.84% | **-0.45** | 0.072 |
| mean of suite rates | 86.47% | - | 86.91% | -0.44 | - |

The aggregation output that produced these rows (the script's own summary block, one
`<suite>*.json` glob per suite, 6 shard files each):

```
libero_spatial   2164/2402 = 90.09%   (6 shard file(s))
libero_object    2277/2518 = 90.43%   (6 shard file(s))
libero_goal      2127/2591 = 82.09%   (6 shard file(s))
libero_10        2097/2519 = 83.25%   (6 shard file(s))
ALL              8665/10030 = 86.39%
```

Per perturbation, pooled over the four suites:

| perturbation | v2_visual | tasks | baseline | delta | McNemar p |
|---|---|---|---|---|---|
| Objects Layout | 88.9% | 1355/1525 | 88.1% | +0.8 | 0.141 |
| Sensor Noise | 91.4% | 1464/1601 | 91.0% | +0.4 | 0.510 |
| Background Textures | 98.6% | 1061/1076 | 98.4% | +0.2 | 0.815 |
| Light Conditions | 97.6% | 1115/1142 | 98.2% | -0.5 | 0.451 |
| Camera Viewpoints | 69.7% | 1115/1599 | 70.8% | -1.1 | 0.218 |
| Language Instructions | 86.0% | 1322/1537 | 87.2% | -1.2 | **0.034** |
| Robot Initial States | 79.5% | 1233/1550 | 81.1% | -1.6 | 0.063 |

Per suite x perturbation (v2_visual success rate):

| perturbation | spatial | object | goal | libero_10 |
|---|---|---|---|---|
| Background Textures | 99.6% | 99.6% | 98.6% | 96.9% |
| Light Conditions | 100.0% | 99.7% | 95.0% | 95.6% |
| Sensor Noise | 94.3% | 96.9% | 90.2% | 85.1% |
| Objects Layout | 99.0% | 91.8% | 73.2% | 93.9% |
| Language Instructions | 89.2% | 90.7% | 72.0% | 93.5% |
| Robot Initial States | 84.6% | 75.6% | 78.2% | 80.4% |
| Camera Viewpoints | 68.9% | 84.1% | 77.7% | **49.2%** |

Same cells, delta against the baseline (percentage points):

| perturbation | spatial | object | goal | libero_10 |
|---|---|---|---|---|
| Background Textures | 0.0 | +0.4 | -1.1 | +1.4 |
| Light Conditions | +0.3 | +0.7 | -3.2 | 0.0 |
| Sensor Noise | -0.9 | +1.7 | -1.3 | +1.8 |
| Objects Layout | +1.3 | +0.2 | 0.0 | +1.9 |
| Language Instructions | **-4.6** | -0.6 | -1.0 | +1.3 |
| Robot Initial States | -0.3 | -3.0 | -3.2 | +0.5 |
| Camera Viewpoints | -1.9 | -3.5 | +0.7 | +0.2 |

## Paired per-task analysis

Both runs cover the *same* 10030 tasks with the same seed and the same initial states, so
the right unit is the task, not the pooled rate. `tools/analyze_libero_plus_paired.py`
recovers the per-task outcomes from the shard logs (`Task:` line, then `Current task
success rate:` after the single episode), keys them by the task id implied by each shard's
`--task-start`, and reports the paired view. Run it as:

```bash
LIBERO_PLUS_HOME=... python tools/analyze_libero_plus_paired.py \
  --a .../LIBERO_pi05_ecsd_v2_visual/results/libero_plus/logs/<ckpt dir> \
  --b .../LIBERO_pi05_ecsd/results/libero_plus/logs/<ckpt dir>
```

Validation: for every shard JSON (24 v2 + 48 baseline files — the baseline ran 12 shards
per suite, with the task-1 slice named `<suite>.json` instead of `<suite>_from1.json`),
the per-category `total_count` equals the count of `task_classification.json` categories
over exactly that shard's id range — 72/72 match, and in both directories the JSON totals
sum to exactly 10030, so no task is covered twice and the pairing is unambiguous. The
script fails closed (exit 1) if either check breaks, so a protocol change cannot produce
a table silently.

Pooled: **276 tasks flipped to pass, 321 flipped to fail** (v2 vs baseline); exact
two-sided McNemar **p = 0.072**, paired SE 0.24 points. So the 0.45-point gap is compatible
with "no difference", but it is not a demonstration of equality either: at this discordance
rate, 80% power against a 0.45-point effect would need ~2.3x these pairs, i.e. 2-3 trials
per task on the same 10030 tasks.

The one cell that is not noise-shaped: **spatial / Language Instructions, -4.6 points with
18 baseline-only wins and 0 v2-only wins** (p < 0.001), and it is concentrated on two task
families — `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate`
(12 of the 18) and `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate`
(5). That is a narrow failure mode, not a diffuse loss of instruction following, but with
4 suites x 7 categories = 28 cells the multiplicity is real: read the p-values as
descriptive.

## Observations

- **The locus change is inert at the pooled level, and the pre-registered row it lands on
  is the second one.** `ECSD_V2.md` §6 listed three outcomes; the training log rules out
  the collapse row (row 3) — `visual_mass_ratio` goes 0.976 -> 1.084 (median 1.101, range
  0.843-1.283) and `evidence_norm_student/teacher` end at 23.2/21.2, i.e. the student
  never bought the cosine by looking at the images less — and the closed-loop result rules
  out the win row (row 1): camera viewpoints 70.8% -> 69.7%, robot initial states
  81.1% -> 79.5%, i.e. the two categories the locus was supposed to buy are the two that
  moved down, and neither is significant. That is row 2: **inert in this perturbation
  regime**, so the relative-magnitude loss (B) is not an increment on top of a win — it is
  the next attempt at the same ceiling, and the §2 caveat (4-11% attention mass on the
  visual columns) still bounds it.
- **No pooled category moves more than ~1.6 points.** The largest honest statement is "no
  measurable difference at 10030 tasks", not "the hidden-state locus was better". The
  bigger numbers in the tables are single cells of a 4x7 grid (spatial/language -4.6,
  object/camera -3.5, goal/robot-init -3.2), and only the first of those is a 0-vs-18
  asymmetry rather than a handful of tasks in both directions.
- **The direction is not uniform**: `libero_10` (the hardest suite in-distribution) gained
  1.0 point and `libero_goal` lost 1.2. A single 30k checkpoint with a 0.45-point effect is
  not evidence of a systematic trade; it is consistent with per-task noise plus one narrow
  spatial/language failure family.
- **Wall clock 12.2 h, and again the tail owns it.** The median shard was done by 15:15
  (2 h in); the run was held open by `libero_10` tasks 1681-2100, one 420-task shard that
  took 11h58m (102 s/task) while failing episodes run to the suite's step cap. The
  baseline cut the same block into two 210-task shards (12 shards per suite) and its worst
  was 9h25m at 161 s/task: halving the GPUs doubled the shard size, so the tail got longer
  even though the per-task cost here was lower. The fix is unchanged — re-run the slow
  range with `--from`/`--max-tasks` spread over more GPUs.
- **Server batching stayed at 1.0.** Every stats block reads `mean batch 1.0`, e.g.
  `stats: 119 req in 119 batch(es), mean batch 1.0, 1.98 req/s, mean batch infer 97 ms`.
  With 6 shards per GPU at ~0.3 req/s each, requests arrive ~500 ms apart and a 15 ms
  window never collects two. Per-GPU throughput is set by MuJoCo + EGL, not by the
  policy — which is why fewer GPUs means proportionally longer wall clock.

## Caveats

- **LIBERO (in-distribution) is not in this record.** `results/logs/<ckpt>/` holds the
  shard logs of a LIBERO run but no result JSONs, and `results/libero_*/` holds rollout
  videos only. So the 98.20% LIBERO target is still unmeasured for this arm; the
  LIBERO-plus comparison above is the only closed-loop number.
- **The client is a patched submodule.** `third_party/starVLA` is at `985c223` plus the
  two checked-in patches; the patches reverse-apply cleanly against the working tree that
  produced this run, so the client is reproducible, but it is not a plain submodule
  checkout.
- **Benign tracebacks.** Every shard log ends with
  `EGLError: EGL_NOT_INITIALIZED ... in EGLGLContext.__del__` at interpreter exit. The
  shard's JSON is written before it; all 24 JSONs exist and their task counts sum to
  10030 exactly, so nothing was lost.
- **No result was thrown away.** The two `prev_*` archives in the log directory are from
  two aborted invocations on 11-02 (00:05 and 00:28): 48 shard logs each in the 12-shard
  layout and **no JSONs** — both died inside ~20 min, before any shard finished. The 24
  JSONs in the log root are the run reported here, and they cover all 10030 tasks.

## Artifacts (host-local, not in git)

| what | path |
|---|---|
| per-shard logs | `.../LIBERO_pi05_ecsd_v2_visual/results/libero_plus/logs/<ckpt dir>/<suite>_from<task>.log` |
| per-GPU server logs | same dir, `server_<suite>_gpu<g>.log` |
| per-perturbation results | same dir, `<suite>_from<task>.json` |
| videos | same dir, `videos/<suite>_from<task>/` |
| training log (mass ratio, norms) | `.../LIBERO_pi05_ecsd_v2_visual/wandb/wandb/offline-run-*/files/output.log` |

`...` = `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints`.
