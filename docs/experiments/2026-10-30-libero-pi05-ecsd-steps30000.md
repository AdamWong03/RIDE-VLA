# LIBERO_pi05_ecsd @ 30000

| field | value |
|---|---|
| date | 2026-10-30 |
| code | `ca16896` (`main`) |
| checkpoint | `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints/LIBERO_pi05_ecsd/checkpoints/steps_30000_pytorch_model.pt` (16.6 GB, written 04:28) |
| run dir | `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints/LIBERO_pi05_ecsd/` (`config.yaml`, `summary.jsonl`, `wandb/offline-run-*`) |
| config | `configs/libero_pi05_ecsd.yaml`, `framework.train_variant: ecsd` |
| model | pi0.5: PaliGemma (SigLIP-400M + Gemma-2B) + Gemma-300M action expert, `action_dim=32`, action horizon 8, 10 flow steps, frozen EMA teacher for the ECSD distillation term |
| training | 30k steps, 8x H800, per-device batch 4 (global 32), final checkpoint of the run (~5.2 h, 0.63 s/step) |
| eval host | 8x H800 pod, EGL rendering on the card (LIBERO-plus ran on a second identical pod) |

## Protocol

**LIBERO** — `scripts/eval_libero.sh`, the stock benchmark protocol:

- suites: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`
- 10 tasks per suite, **50 trials per task** (500 episodes per suite, 2000 total)
- seed 7, 224x224 observations, per-suite step budgets unchanged (220 / 280 / 300 / 520)
- **one policy server per GPU** (8 servers) and **5 client shards per GPU**, each shard a
  contiguous task range; 2 GPUs per suite, so one shard = exactly one task
- servers: `ride_vla.serve --use_bf16 --max_batch 8 --batch_window_ms 15 --compile 1
  --compile_mode reduce-overhead --reduced-shape 1`, one warmup batch per bucket
- `MUJOCO_EGL_DEVICE_ID` = the shard's GPU, `__EGL_VENDOR_LIBRARY_DIRS` = the NVIDIA
  vendor json (see the EGL section of `docs/PI05.md`)

Two contract details that differ from the [2026-10-23 record](2026-10-23-libero-ecsd-steps50000.md):

- **Proprio state is sent and normalized.** That record ran with `include_state: false`.
  pi0.5 was trained with the 32 discrete state slots inline in the prompt, so a client
  that omits `state` gets `-2.0` pads there — the episode still runs, it just scores
  worse for a reason nothing in the log shows. The server now applies the same
  `openpi_libero_franka` transform as training (q99 scaling + 256-way discretization).
  This makes the two averages **not directly comparable**: different backbone *and*
  different observation contract.
- **Reduced serving shape.** The checkpoint's own config carries 3 image slots and a
  200-token prompt, but the third slot was a masked black image (256 SigLIP tokens that
  no query could attend to) and every padded prompt position is inert. Serving with
  2 slots and `max_token_len=150` is bit-exact (max|d velocity| = 0 on this checkpoint
  in fp32; the prompt only loses padding) and ~1.4x cheaper per request.

## Results

### LIBERO

| suite | success rate | episodes |
|---|---|---|
| libero_spatial | 98.0% | 490/500 |
| libero_object | 99.8% | 499/500 |
| libero_goal | 98.8% | 494/500 |
| libero_10 | 96.2% | 481/500 |
| **average** | **98.20%** | 1964/2000 |

Wall clock **~20 min** for all 2000 episodes: servers up at 18:41, then spatial 9 min,
object 9 min, goal 11 min, `libero_10` 19 min (its episodes are longer: 520 steps vs
220). The same 2000 episodes took 6h52m in the 2026-10-23 record on 2x A6000 with one
server per suite — the difference is 8 servers x 5 shards, i.e. episode-level latency
turned into throughput.

## Per-task detail

LIBERO, success rate per task in suite order (50 trials each, task 1-10):

| suite | task 1-10 |
|---|---|
| libero_spatial | 1.00 1.00 1.00 1.00 0.98 **0.84** 1.00 1.00 1.00 0.98 |
| libero_object | 0.98 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 |
| libero_goal | 1.00 1.00 0.96 0.94 1.00 1.00 1.00 1.00 1.00 0.98 |
| libero_10 | 0.96 1.00 1.00 1.00 0.98 1.00 0.94 0.98 **0.80** 0.96 |

## Observations

- 30 of 40 suite-tasks are perfect and 39 of 40 are >= 0.84. The two soft spots are
  `libero_spatial` task 6 (0.84, "put both moka pots on the stove") and `libero_10`
  task 9 (0.80). At 98.2% average, LIBERO is saturated for this policy: a single extra
  task collapse moves the average by ~0.4 points, so the remaining headroom is better
  read from LIBERO-plus.
- The 2026-10-23 record's weak point (`libero_spatial` task 5 at 0.36) is gone here
  (0.98) — that task was the whole gap between 96.75% and ~98% for the Qwen recipe.
- Throughput: 11-23 s per episode per shard, ~7-9 req/s per server at 95-100 ms per
  request. `mean batch` in the server's stats stayed at 1.1 even with 5 clients per GPU
  and a 15 ms window: shards sample every ~350 ms, so requests arrive ~70 ms apart and
  the window almost never collects two. The GPU side is not the limit at this shard
  count; the per-step MuJoCo + render cost is.
- `robosuite` prints `Exception ignored in: MjRenderContext.__del__` / `EGLError` when a
  client exits. It happens after the suite summary and does not affect counts.
- LIBERO-plus on this checkpoint was still running when this record was written (32% of
  10032 tasks, one task per trial); it will get its own record.

## Reproduce

```bash
CKPT=/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints/LIBERO_pi05_ecsd/checkpoints/steps_30000_pytorch_model.pt
cat "$CKPT" > /dev/null          # warm the page cache: 8 servers load in parallel

bash scripts/eval_libero.sh --ckpt "$CKPT" --gpus 8 --shards 5 --trials 50
bash scripts/eval_libero.sh --ckpt "$CKPT" --gpus 8 --shards 5 --trials 50 --dry-run  # plan only
```

## Artifacts (host-local, not in git)

| what | path |
|---|---|
| per-shard logs | `.../LIBERO_pi05_ecsd/results/logs/<ckpt dir>/<suite>_from<task>.log` |
| per-GPU server logs | same dir, `server_<suite>_gpu<g>.log` |
| videos | `.../results/<suite>/<ckpt dir>/gpu<g>_from<task>/rollout_*.mp4` |
| checkpoint | `.../LIBERO_pi05_ecsd/checkpoints/steps_30000_pytorch_model.pt` |

`...` = `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints`.
