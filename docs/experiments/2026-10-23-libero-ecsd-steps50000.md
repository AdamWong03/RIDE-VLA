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

In progress — full run started 2026-10-23 23:52, two chains on separate GPUs
(`libero_spatial`->`libero_object` on GPU0/6694, `libero_goal`->`libero_10` on
GPU1/6695). Results JSON lands in `results/libero_plus/logs/<suite>.json`, with a
per-perturbation-category breakdown (background textures, robot initial states,
camera viewpoints, language instructions, sensor noise, object layouts, light
conditions).

First attempt (22:47) died before any rollout: upstream's LIBERO-plus client still
used the pre-refactor `ModelClient(policy_ckpt_path=...)` API. Fixed by a recorded
patch, `third_party/patches/libero-plus-eval-client.patch`, applied idempotently by
`scripts/eval_libero_plus.sh`; the patch also adds `--args.max-tasks` so the suite
can be smoke-tested. Smoke check afterwards: `libero_spatial`, 3 tasks, 1 trial ->
3/3 success, ~7-11 s per episode, category JSON written correctly.

## Per-task detail

LIBERO, success rate per task in suite order (50 trials each):

| suite | task 0-9 |
|---|---|
| libero_spatial | 1.00 1.00 1.00 1.00 1.00 **0.36** 1.00 1.00 1.00 1.00 |
| libero_object | 1.00 1.00 0.98 1.00 1.00 1.00 0.98 1.00 1.00 1.00 |
| libero_goal | 1.00 1.00 0.86 0.98 0.98 1.00 1.00 1.00 1.00 0.98 |
| libero_10 | 0.98 0.94 1.00 0.96 1.00 1.00 0.86 1.00 0.92 0.92 |

## Observations

- Nearly all headroom is one task: `libero_spatial` task 5 sits at 0.36 while the
  other 39 suite-tasks are >= 0.86. Without it spatial would be ~100% and the
  4-suite average ~98%. Worth a targeted look (video review) before reading the
  average as a capability plateau.
- Throughput ~8-11 s per episode including env stepping and video writing; the
  policy server itself is not the bottleneck.
- At serve time the loader warns
  `No verified paraphrases loaded: language perturbations will fall back to
  original text`. This is the training-time perturbation bank; the eval path does
  not paraphrase, so it does not affect these scores, but it does mean the
  language-perturbation branch was inert during training too unless the bank was
  verified elsewhere.
- `robosuite` prints `Exception ignored in: <function MjRenderContext.__del__>`
  / `EGLError(EGL_NOT_INITIALIZED)` when the client process exits. It happens
  after the final suite summary and does not affect results.
- One earlier eval attempt (`results/libero_goal/..._steps_10000_...`) left an
  empty directory from a run that was aborted before any rollout; it is not a
  valid 10k baseline and is excluded from this record.

## Reproduce

```bash
# CKPT in .env must point at the 50k checkpoint
bash scripts/eval_libero.sh          # 4 suites x 10 tasks x 50 trials

# LIBERO-plus, one suite per invocation, 1 trial per task
TASK_SUITE_NAME=libero_spatial NUM_TRIALS_PER_TASK=1 \
  GPU_ID=0 PORT=6694 bash scripts/eval_libero_plus.sh

# smoke: 3 tasks of one suite (~1 min of rollouts after the ~10 min ckpt load)
TASK_SUITE_NAME=libero_spatial NUM_TRIALS_PER_TASK=1 MAX_TASKS=3 \
  GPU_ID=0 PORT=6694 bash scripts/eval_libero_plus.sh
```

## Artifacts (host-local, not in git)

| what | path |
|---|---|
| combined LIBERO log | `.../LIBERO_ecsd/results/eval_libero_steps_50000.log` |
| per-suite logs | `.../LIBERO_ecsd/results/logs/<suite>.log` |
| videos | `.../LIBERO_ecsd/results/<suite>/LIBERO_ecsd_checkpoints_steps_50000_pytorch_model.pt/rollout_*.mp4` |
| plus chain logs | `.../LIBERO_ecsd/results/plus_gpu{0,1}.log` |
| plus smoke artifacts | `.../LIBERO_ecsd/results/smoke_plus/`, `.../results/plus_smoke.log` |
| checkpoint | `.../LIBERO_ecsd/checkpoints/steps_50000_pytorch_model.pt` |

`...` = `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints`.
