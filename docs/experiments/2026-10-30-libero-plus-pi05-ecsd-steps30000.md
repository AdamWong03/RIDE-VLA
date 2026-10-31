# LIBERO-plus, LIBERO_pi05_ecsd @ 30000

Zero-shot LIBERO-plus on the same checkpoint as the
[LIBERO record](2026-10-30-libero-pi05-ecsd-steps30000.md).

| field | value |
|---|---|
| date | 2026-10-30 (18:36 → 04:12) |
| code | `ca16896` + `e1daadc` for LIBERO; this record also carries the shard-naming fix |
| checkpoint | `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints/LIBERO_pi05_ecsd/checkpoints/steps_30000_pytorch_model.pt` |
| run dir | `.../LIBERO_pi05_ecsd/` |
| config | `configs/libero_pi05_ecsd.yaml`, `framework.train_variant: ecsd` |
| model | pi0.5 (PaliGemma SigLIP-400M + Gemma-2B, Gemma-300M action expert), 10 flow steps |
| training | 30k steps, 8x H800, per-device batch 4, ECSD with a frozen EMA teacher |
| eval host | a second 8x H800 pod, EGL rendering on the card |

## Protocol

`scripts/eval_libero_plus.sh`, the benchmark's own protocol: **1 trial per task**,
10030 tasks over four suites (2402 / 2518 / 2591 / 2519), `num_steps_wait 10`, seed 7,
`unnorm_key franka`, same observation contract as the LIBERO record (proprio state sent
and quantized the way pi0.5 was trained, 2 views + 150-token prompt).

Topology: **one batched server per GPU** (8) and **6 client shards per GPU**, 2 GPUs per
suite, so each shard covered a contiguous ~210-task range and wrote its own
per-perturbation JSON.

## Results

| suite | success rate | tasks | baseline (Qwen3-VL + GR00T, 2026-10-23) |
|---|---|---|---|
| libero_spatial | **91.05%** | 2187/2402 | 84.80% |
| libero_object | **91.10%** | 2294/2518 | 78.12% |
| libero_goal | **83.29%** | 2158/2591 | 70.90% |
| libero_10 | **82.22%** | 2071/2519 | 63.99% |
| **all four** | **86.84%** | 8710/10030 | 74.31% |
| mean of suite rates | **86.91%** | - | 74.45% |

Pooled over the four suites, by perturbation:

| perturbation | pi0.5 | tasks | baseline | delta |
|---|---|---|---|---|
| Background Textures | 98.4% | 1059/1076 | 91.9% | +6.5 |
| Light Conditions | 98.2% | 1121/1142 | 96.6% | +1.6 |
| Sensor Noise | 91.0% | 1457/1601 | 76.0% | +15.0 |
| Objects Layout | 88.1% | 1343/1525 | 80.7% | +7.4 |
| Language Instructions | 87.2% | 1341/1537 | 91.7% | **-4.5** |
| Robot Initial States | 81.1% | 1257/1550 | 45.2% | **+35.9** |
| Camera Viewpoints | 70.8% | 1132/1599 | 50.3% | **+20.5** |

Per suite x perturbation (success rate):

| perturbation | spatial | object | goal | libero_10 |
|---|---|---|---|---|
| Background Textures | 99.6% | 99.2% | 99.6% | 95.5% |
| Light Conditions | 99.7% | 99.0% | 98.2% | 95.6% |
| Sensor Noise | 95.2% | 95.3% | 91.6% | 83.3% |
| Objects Layout | 97.7% | 91.6% | 73.2% | 92.0% |
| Language Instructions | 93.8% | 91.2% | 72.9% | 92.2% |
| Robot Initial States | 84.9% | 78.6% | 81.4% | 79.9% |
| Camera Viewpoints | 70.7% | 87.6% | 77.0% | **48.9%** |

## Observations

- **+12.5 points over the Qwen3-VL + GR00T recipe** (86.84% vs 74.31%), and the gain is
  not uniform: the two perturbations that used to collapse — robot initial states
  (45.2% -> 81.1%) and camera viewpoints (50.3% -> 70.8%) — are now the biggest
  improvements, which is where a larger, better pretrained backbone should pay off.
- **Language instructions regressed** (91.7% -> 87.2%, the only negative delta). The
  loss is concentrated in `libero_goal` (72.9%), whose instructions are the longest and
  most compositional. pi0.5 pads the prompt to a fixed width and the ECSD paraphrase
  bank is not loaded at serve time (`No verified paraphrases loaded: ...`), so the
  wording the policy sees is the unparaphrased benchmark text — identical to the
  baseline's, which makes this a genuine model difference rather than a protocol one.
  Worth an ablation on `max_token_len` / prompt template before reading it as a
  capability loss.
- Camera viewpoints are still the hardest category, and inside `libero_10` they sink to
  48.9%. Geometric robustness, not instruction following, remains the gap.
- Wall clock **9.4 h** (18:46 -> 04:12), but *not* because of average speed: the median
  shard finished by 23:40 and the run was held open by a handful of ranges sitting in
  the hard-task block (task ids ~1400-1900 of each suite). The worst shard,
  `libero_10 from1681`, ran 210 tasks at 161 s/task = 9h25m on its own; the next three
  were 67-80 s/task. Those tasks fail, so every episode runs to the suite's step cap
  instead of terminating early — parallelising the range (8 GPUs x 8 shards, `--from`)
  brings such a range down to ~20-30 min and is the only lever that helps.
- `mean batch` at the server stayed ~1.1 even with 6 clients per GPU: shards sample
  every ~350 ms, so requests arrive ~70 ms apart and a 15 ms window rarely collects
  two. Per-GPU throughput is set by the env step (MuJoCo + EGL), not by the policy.

## A silent overwrite this run exposed

Until now the client named its result `<suite>.json` whenever `--task-start 1`, even
when `--max-tasks` capped it. A sharded run therefore wrote 200-task slices over the
whole-suite file — all four `<suite>.json` files in this run's log directory hold only
tasks 1-201. Summing them with the shard JSONs is still correct (they cover different
ranges), but the naming is a trap for the next reader, so the client now uses the
whole-suite name only for an uncapped `--task-start 1` run and `<suite>_from<N>.json`
otherwise. Aggregation globs `<suite>*.json` and is unaffected.

## Reproduce

```bash
CKPT=/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints/LIBERO_pi05_ecsd/checkpoints/steps_30000_pytorch_model.pt
cat "$CKPT" > /dev/null

bash scripts/eval_libero_plus.sh --ckpt "$CKPT" --gpus 8 --shards 6
bash scripts/eval_libero_plus.sh --ckpt "$CKPT" --gpus 8 --shards 6 --dry-run      # plan only
# a slow range, parallelised after the fact (the tail fix):
bash scripts/eval_libero_plus.sh --ckpt "$CKPT" --gpus 8 --shards 8 \
     --suite libero_10 --from 1681 --max-tasks 210 --keep-old-results
```

## Artifacts (host-local, not in git)

| what | path |
|---|---|
| per-shard logs | `.../LIBERO_pi05_ecsd/results/libero_plus/logs/<ckpt dir>/<suite>_from<task>.log` |
| per-GPU server logs | same dir, `server_<suite>_gpu<g>.log` |
| per-perturbation results | same dir, `<suite>_from<task>.json` (+ `<suite>.json` for the task-1 slices) |
| videos | same dir, `videos/<suite>_from<task>/` |

`...` = `/nfs/ofs-llab-cold/user/shengrenren_i/RIDE_VLA_checkpoints`.
