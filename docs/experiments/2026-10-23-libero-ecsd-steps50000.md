# LIBERO_ecsd @ 50000

| field | value |
|---|---|
| date | 2026-10-23 |
| code | `401797a` (`main`, clean tree) |
| checkpoint | `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints/LIBERO_ecsd/checkpoints/steps_50000_pytorch_model.pt` (19.9 GB, saved 12:52) |
| run dir | `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints/LIBERO_ecsd/` (`config.yaml`, `summary.jsonl`) |
| config | `configs/libero_ecsd.yaml`, `framework.train_variant: ecsd` |
| model | Qwen3-VL-4B-Instruct-Action + DiT-B action head, action horizon 8, 4 inference timesteps, 32 latent action queries |
| training | 50k steps, 8 GPUs, per-device batch 16, frozen `ecsd_teacher`, final ckpt of the run |
| eval host | 2x RTX A6000 (46 GB), GPU0 for LIBERO, GPU0+GPU1 for LIBERO-plus |

## Protocol

**LIBERO** — `scripts/eval_libero.sh`, the stock benchmark protocol:

- suites: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`
- 10 tasks per suite, **50 trials per task** (500 episodes per suite, 2000 total)
- seed 7, 224x224 observations, no proprio state (`include_state: false`)
- one policy server per run: `ride_vla.serve --use_bf16`, 127.0.0.1:6694
- EGL off-screen rendering on GPU0 (`MUJOCO_GL=egl`)

**LIBERO-plus** — `scripts/eval_libero_plus.sh`, 4 suites x 1 trial per task
(~2400-2600 tasks each), zero-shot, same server code and observation contract.

## Results

### LIBERO

| suite | success rate | episodes |
|---|---|---|
| libero_spatial | 93.6% | 468/500 |
| libero_object | 99.6% | 498/500 |
| libero_goal | 98.0% | 490/500 |
| libero_10 | 95.8% | 479/500 |
| **average** | **96.75%** | 1935/2000 |

Wall clock 6h52m (server load ~10 min, then 87m / 89m / 74m / 152m per suite;
`libero_10` is slowest because its episodes are longer: max 520 steps vs 220 for spatial).

### LIBERO-plus

Zero-shot, 1 trial per task, one suite per A100-80GB on a 4-GPU k8s pod via
`scripts/cluster_job.sh` (GPU EGL rendering; 10-27 s/episode normally, 5-20 min on
a few pathologically slow LIBERO-10 base tasks).

| suite | success rate | tasks |
|---|---|---|
| libero_spatial | **84.80%** | 2037/2402 |
| libero_object | **78.12%** | 1967/2518 |
| libero_goal | **70.90%** | 1837/2591 |
| libero_10 | **63.99%** | 1612/2519 |
| **all four** | **74.31%** | 7453/10030 |
| mean of suite rates | **74.45%** | - |

Wall clock: the three fast suites ran concurrently and spanned 14.4 / 19.3 / 19.1 h
(spatial / object / goal) after a ~7 min checkpoint load. `libero_10` took 2.8 h for
tasks 1-1820 on one GPU, then 8.8 h for tasks 1794-2519 sharded over 4 GPUs (see
history below).

By perturbation (four suites pooled, 10030 tasks):

| perturbation | success rate | tasks |
|---|---|---|
| Light Conditions | 96.6% | 1103/1142 |
| Background Textures | 91.9% | 989/1076 |
| Language Instructions | 91.7% | 1409/1537 |
| Objects Layout | 80.7% | 1230/1525 |
| Sensor Noise | 76.0% | 1216/1601 |
| Camera Viewpoints | 50.3% | 805/1599 |
| Robot Initial States | 45.2% | 701/1550 |

Inside `libero_10` alone the collapse is sharper still: Camera Viewpoints 25.1%
(105/419) and Robot Initial States 43.3% (170/393), against 98.2% for language
perturbations (376/383).

History of the LIBERO-plus runs:

1. 22:47 attempt on one host with two servers: died before any rollout. Upstream's
   client still used the pre-refactor `ModelClient(policy_ckpt_path=...)` API. Fixed
   by the recorded patch `third_party/patches/libero-plus-eval-client.patch`,
   applied idempotently by `scripts/eval_libero_plus.sh`; the patch also adds
   `--args.max-tasks` for smoke runs. A 3-task smoke then passed (3/3).
2. 23:52 attempt with two servers on one host: cgroup OOM killed a server, so
   `libero_spatial`/`libero_object` never started and `libero_goal` lost its server
   after 147 episodes (`ConnectionClosedError`). Two 20 GB servers do not fit in
   that container; from then on it was one server per GPU.
3. 12:34 cluster attempt (4x A100-80GB): three suites completed. `libero_10` died at
   400/2519 in `imageio.mimwrite` because its video directory was removed while the
   worker was writing to it - an operator mistake during local cleanup.
4. Restart of `libero_10` alone: fine at first (14-25 s/episode) until tasks ~1400,
   then some base tasks started costing 5-20 min per episode ("pick up the book and
   place it in the back compartment of the caddy"), pushing the single-GPU ETA to
   ~100 h. Progress reached 1820/2519 before the run was stopped.
5. Sharded resume: `--suite libero_10 --from 1794 --shard 4` (the client patch gained
   `--args.task-start`, so ranges are addressable) finished tasks 1794-2519 in 8.8 h
   across 4 GPUs. Tasks 1-1793 come from the interrupted run's log (one `Success:`
   line per task, ids in order) and 1794-2519 from the four shard JSONs; the merged
   counts are in `logs/libero_10_merged.json`. Shard rates: 65.4% / 76.9% / 83.0% /
   86.7% for ranges starting at 1794 / 1976 / 2158 / 2340 - the slow range is also
   the hardest one.

## Per-task detail

LIBERO, success rate per task in suite order (50 trials each):

| suite | task 0-9 |
|---|---|
| libero_spatial | 1.00 1.00 1.00 1.00 1.00 **0.36** 1.00 1.00 1.00 1.00 |
| libero_object | 1.00 1.00 0.98 1.00 1.00 1.00 0.98 1.00 1.00 1.00 |
| libero_goal | 1.00 1.00 0.86 0.98 0.98 1.00 1.00 1.00 1.00 0.98 |
| libero_10 | 0.98 0.94 1.00 0.96 1.00 1.00 0.86 1.00 0.92 0.92 |

## Observations

- Standard LIBERO is nearly saturated: 39 of 40 suite-tasks are >= 0.86 and the
  average is 96.75%. Almost all remaining headroom is `libero_spatial` task 5
  (0.36); without it spatial would be ~100% and the average ~98%. Worth a video
  review before reading the average as a capability plateau.
- LIBERO-plus is where the model actually breaks, and the split is not semantic:
  light and background perturbations barely move the needle (99%), language drops
  to 89%, while camera viewpoints (59%) and robot initial states (46%) collapse.
  The failure mode is visual-geometric, not instruction following.
- Throughput: ~8-11 s per episode on LIBERO, 12-27 s on LIBERO-plus (longer
  episodes, more steps before termination), ~32 ms per env step with GPU EGL
  rendering versus ~410 ms with CPU llvmpipe, so GPU rendering is worth the VRAM.
- At serve time the loader warns `No verified paraphrases loaded: language
  perturbations will fall back to original text`. The eval path does not
  paraphrase, so it does not affect these scores.
- `robosuite` prints `Exception ignored in: <function MjRenderContext.__del__>`
  / `EGLError` when a client process exits. It happens after the final suite
  summary and does not affect results.
- One earlier eval attempt (`results/libero_goal/..._steps_10000_...`) left an
  empty directory from a run that was aborted before any rollout; it is not a
  valid 10k baseline and is excluded from this record.

## Reproduce

```bash
# CKPT in .env must point at the 50k checkpoint
bash scripts/eval_libero.sh          # 4 suites x 10 tasks x 50 trials

# LIBERO-plus locally: one suite per GPU, suites as arguments
bash scripts/eval_libero_plus.sh                                  # 4 suites on GPU0-3
bash scripts/eval_libero_plus.sh --suite libero_10                # one suite on GPU0
bash scripts/eval_libero_plus.sh --suite libero_spatial --max-tasks 3   # smoke
bash scripts/eval_libero_plus.sh --suite libero_10 --from 1794 --shard 4  # shard a range

# LIBERO-plus on a cluster pod (4x A100): entry script for the job
bash scripts/cluster_job.sh                                       # all four suites
bash scripts/cluster_job.sh --suite libero_10                     # one suite
bash scripts/cluster_job.sh --suite libero_10 --from 1794 --shard 4
```

## Artifacts (host-local, not in git)

| what | path |
|---|---|
| combined LIBERO log | `.../LIBERO_ecsd/results/eval_libero_steps_50000.log` |
| per-suite logs | `.../LIBERO_ecsd/results/logs/<suite>.log` |
| videos | `.../LIBERO_ecsd/results/<suite>/LIBERO_ecsd_checkpoints_steps_50000_pytorch_model.pt/rollout_*.mp4` |
| plus chain logs | `.../LIBERO_ecsd/results/libero_plus/logs/<suite>.log` |
| plus per-perturbation JSON | `.../LIBERO_ecsd/results/libero_plus/logs/<suite>.json` (shards: `<suite>_from<id>.json`; merged: `libero_10_merged.json`) |
| plus videos | `.../LIBERO_ecsd/results/libero_plus/<suite>/LIBERO_ecsd_checkpoints_steps_50000_pytorch_model.pt/` |
| smoke artifacts | `.../LIBERO_ecsd/results/smoke_plus/` |
| checkpoint | `.../LIBERO_ecsd/checkpoints/steps_50000_pytorch_model.pt` |

`...` = `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints`.
