# Continuous EMA review — resolution

**Resolves:** [2026-12-09-continuous-ema-implementation-review.md](2026-12-09-continuous-ema-implementation-review.md)
**Contract:** [2026-12-09-aefd-continuous-ema-implementation.md](2026-12-09-aefd-continuous-ema-implementation.md)
**Status:** code closed and covered by CPU tests. The matched-stream gate (F9) also found a
pre-existing defect in `pairs_v1`: some same-length cache episodes were paired to the wrong HDF5
demo. The builder now resolves that assignment from the recorded state and action arrays, but the
existing cache must be rebuilt before the two 30k arms are re-run; the current cache fails the gate
at `libero_spatial/397` (action max difference 1.09).

## 1. Review items

| ID | Resolution |
| --- | --- |
| F1 | `flow_pass` already passed `train=train`; the test now runs the real openpi `preprocess_observation_pytorch` and asserts both camera slots change, instead of monkeypatching the function. |
| F2 | The boundary calibration is one all-rank call at the end of the warmup, after the last optimiser/EMA update and before the 10k save. The rank-0-only second call is gone. Calibration uses an unwrapped `calibration_net`, reduces the VLM gradients explicitly, reduces the expert remainder for the full-model norm, and replays one clean mask plus online augmentation across the FM and SD passes. The report records global and per-rank microbatch and the reduction method. |
| F3 | The phase integration was already fixed; the boundary call now also sees the live Student and the current teacher on every rank, so the two phases share the state the contract specifies. |
| F4 | The schedule and the calibrated `lambda` were already fixed; the single boundary call writes `lambda_max` before the 10k checkpoint, so the saved state and the first paired update carry the same value. |
| F5 | `--resume-state` is refused for every mode. The saved file is rank 0's optimiser shard and does not contain the Student or the paired sampler position; the payload now says `resumable: false` and the help text says it is diagnostic. This is the review's allowed explicit refusal, not a claim that resume works. |
| F6 | The parser rejects an inexact every/dtype/decay and `--ema` in the continuous mode, and the previously vacuous test now checks the actual argparse error. The log reports the number of EMA updates the active average made, not the optimizer step. |
| F7 | Calibration restores torch, numpy, python and CUDA RNG streams; a dedicated calibration dataset instance keeps the training sampler independent; the full-model norm is global. A unit test drives the RNG restore directly. |
| F8 | `teacher_metadata` derives the checkpoint fields from the arm: a control writes `teacher_mode: none`, `distill_mode: none`, `teacher: none`, `objective: fm_only`, and no `aefd_channels`, even though the continuous parser also requires `--teacher ema` for the control. |
| F9 | `tools/check_stream_equivalence.py` now matches frames by suite/episode/frame, compares normalised state, actions, prompts and episode-end padding exactly, and scores base and wrist images against flips and the cross-camera pairing. The run below found two real mismatches; both are addressed in code, and the cache rebuild remains. |

The continuous launch (`scripts/train.sh continuous_ema`) now supplies the contract's defaults
(batch 64, accumulation 4, 10k official warmup, 5e-5 → 3e-5, 1000 warmup, saves at 10k/20k,
gradient checkpointing, `--teacher ema`, `--ema 0.999`, `--teacher-ema-dtype fp32`,
`--teacher-ema-every 1`, `--clean-fm-prob 0`, `--aefd-warmup 0`). `OFFICIAL_DATA` and
`ECSD_PARAPHRASES` are required, and `SAVE_TRAINING_STATE=0` / `PROFILE=0` no longer enable the
flags. The unused `VelocityNet.forward_preprocessed` split was removed.

## 2. Defects found while closing F9

### 2.1 The official stream's gripper was in a different space

The local LeRobot suites store the action gripper as `{0, 1}` inverted relative to the cache's HDF5
actions and the pinned `pi05_libero` statistics (gripper `q01 = -1`). The official warmup therefore
trained a gripper that was offset and inverted relative to the paired phase and the released model.
`ecsd/data/official.py::LiberoActionSpace` maps only channel 6 with `g -> 1 - 2g` after
`LiberoInputs` and before `Normalize`; an already-OSC stream is left alone. The matched check shows
the first six channels agree to float precision; the gripper difference drops from 2.0 to 0 on
correctly paired episodes.

### 2.2 Same-length cache episodes were paired to the wrong demo

`pair_demos_with_episodes` matched by frame count and, for equal lengths, took the first candidate.
The HDF5 copy and the LeRobot conversion can list same-length demos in a different order, so a
cache episode could carry another rollout's state/actions while its metadata named the right
episode. At `libero_spatial/397/80` the cache action was
`[0.217, 0.833, -0.629, ...]`, the local episode's was `[0.0, 0.153, -0.817, ...]`.

The pairing now reads the local suite's `observation.state` and `action` and assigns a whole
length group globally: actions dominate the score (first six OSC channels, frame-exact), state
breaks near-ties, and the greedy per-demo choice is gone. On the real task above the correct demo
is `demo_35` (action distance 2.7e-9) rather than the previously chosen `demo_27`. This changes
cache **construction**, not the loader; `pairs_v1` must be rebuilt for the fix to take effect.

### 2.3 State and re-render provenance

The cache's clean branch is a re-render, not the recorded LeRobot frame, so pixels cannot be equal.
At eight matched frames the base re-render MAE was 6.69 and the wrist 14.75; every matched pair
still scored below its own flips and the base/wrist swap (best flip 14.20, best cross-camera 35.50),
so the camera mapping and orientation are consistent. The normalised state difference reached 0.154
(tolerance 0.2): the cache's state comes from the HDF5 copy while the official stream comes from the
LeRobot conversion. This is recorded as a provenance gap, not an action-semantics mismatch; a cache
rebuilt from the same HDF5 copy should tighten it.

## 3. The F9 gate on the current cache

```
matched real frames: 8  state max|d| 1.54e-01  action max|d| 1.09e+00
  base re-render MAE 6.69  wrist 14.75  (best flip 14.20, best cross-camera 35.50)
  episode-end padding frames checked: 2  prompts: 6 paired / 40 official
MISMATCH
  - libero_spatial_no_noops_1.0.0_lerobot/397/80: actions differ by 1.09e+00
```

The single action failure is the mispaired episode above. With the rebuilt cache and the gripper
conversion, the matched action check is expected to pass; the tool exits non-zero until it does.
The prompt vocabulary check passes after reading `meta.tasks` as a dict (`values()`), and the
episode-end padding rule is exercised on two frames per run.

## 4. Tests

The full suite passes on CPU except the pre-existing cluster test that requires `libero_home`:

```
$ pytest -q
1 failed, 286 passed
FAILED tests/test_eval_protocol.py::test_cluster_passthrough_phase_env_and_dry_run
```

The two-rank calibration test runs under `torchrun` with the `.env`/`LD_PRELOAD` environment and
covers the accumulated VLM reduction plus the new expert-remainder reduction. The tests added for
this resolution cover the real openpi preprocessing, the single all-rank boundary call site, the
shared calibration view, RNG restore, control metadata, the `--ema` guard, the gripper conversion,
and the state/action cache assignment.

## 5. Remaining

* Rebuild `pairs_v1` with the assignment change, then re-run the F9 tool until it exits zero. Stop
  and re-submit the two 30k arms from the rebuilt cache; the current `763af24` jobs predate both the
  gripper conversion and the calibration fixes. The build invocation is recorded in each
  `pairs_v1/*/manifest.json` (`--hdf5-root /nfs/ofs-llm-ssd/user/shengrenren_i/data/libero/libero/hdf5`);
  write a new `--out` and keep the same suite/lerobot roots, then:

  ```
  python tools/check_stream_equivalence.py --pairs <new cache> --official <libero root> \
      --norm-stats <pinned stats> --n 200 --matched-samples 32
  ```
* Resume remains explicitly disabled (F5's allowed refusal). It is not a supported operation.
* The 8-GPU post-fix smoke has not been run from this commit. The earlier 11:47 runs died at their
  first log line on the loader label; the label fix is in `763af24`, and the fixes here need a fresh
  smoke on the rebuilt cache.
