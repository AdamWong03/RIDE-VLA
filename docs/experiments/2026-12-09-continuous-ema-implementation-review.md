# Continuous EMA implementation review — required fixes

**Reviewed revision:** `6c87e324c2828538a41df28bd20c8a1ad7bfeff9` on `aefd`.

**Implementation contract:** [2026-12-09-aefd-continuous-ema-implementation.md](2026-12-09-aefd-continuous-ema-implementation.md).

**Status:** static source review; no independent execution of the tests or training jobs. The core two-stream continuous training path exists. The issues below must be addressed without changing the specified method, data schedule, loss definitions or training budget.

## 1. Fix list

| ID | Priority | Location at reviewed revision | Issue |
|---|---|---|---|
| F1 | P0 | `ecsd/flow.py:51–77` | Official-phase training preprocessing flag is discarded on the actual camera-key path |
| F2 | P0 | `ecsd/train.py:574–618, 995–1040, 1223–1228` | Boundary calibration measures microbatches of 64, not effective batches of 256; also reuses the training DDP wrapper |
| F3 | P0 | `ecsd/train.py:1245–1277` | FM-only evaluation EMA does not update during the official warmup |
| F4 | P0 | `ecsd/train.py:1091–1101`, `ecsd/data/official.py::official_loader` | DistributedSampler receives a different permutation seed on each rank |
| F5 | P1 | `ecsd/train.py:930–976, 1215–1220, 1300–1308, 1379–1387` | Distributed training state and resume are incomplete |
| F6 | P1 | `ecsd/train.py:205–226, 1272–1276, 1342–1348`, `scripts/train.sh::SHAPE` | Continuous mode does not enforce exact full-model FP32 EMA at every optimizer step |
| F7 | P1 | `ecsd/train.py:995–1017` | Calibration does not preserve CUDA RNG state; reports omit full-model gradient norms |
| F8 | P2 | `ecsd/train.py:1176–1188, 1283–1285, 1359–1362` | Incorrect checkpoint metadata and clean-fraction logging |
| F9 | P1 | `ecsd/data/official.py`, `ecsd/data/pairset.py`, `ecsd/model.py` | Cross-stream input equivalence has not been demonstrated on real samples |

P0: fix before the full experiment. P1: fix before using the affected behavior; complete the indicated smoke tests before committing the full GPU budget. P2: fix with the same patch to prevent result misinterpretation. F9 is an acceptance gap, not a demonstrated data corruption bug.

## 2. P0 fixes

### F1 — Preserve official training preprocessing

The official phase calls:

```python
velocity = net(observation, x_t, timestep, train=True)
```

However, `VelocityNet` is constructed with `image_keys=CAMERA_SLOTS` and therefore uses this branch of `flow.preprocess()`:

```python
processed = preprocessing_pytorch.preprocess_observation_pytorch(
    observation, train=False, image_keys=keys
)
```

The incoming training flag is lost. Change that call to `train=train`. Verify the pinned OpenPI implementation accepts the flag and preserves its official augmentation behavior with the selected camera slots. Only the official warmup uses `train=True`; paired Student and Teacher use deterministic model-side preprocessing and only the Student receives the explicit online perturbations.

**Acceptance:** exercise the actual nonempty `image_keys=CAMERA_SLOTS` branch, not just a FakeModel's fallback `_preprocess_observation()` path. Test both values of the flag. Compare a real official batch against the pinned OpenPI reference preprocessing under controlled random draws.

### F2 — Correct boundary calibration batch and gradient synchronization

Current `boundary_calibration()` calls legacy `calibrate()`. That function obtains one batch with `next(batches)`, immediately backpropagates each loss, measures its norm, and clears gradients. The iterator yields 8 rows per rank on 8 ranks. There is no accumulation of 4 microbatches.

| | Required | Current |
|---|---:|---:|
| Global microbatch | 64 | 64 |
| Accumulation | 4 | 1 |
| Effective global batch | 256 | 64 |
| Calibration batches | 50 | 50 |
| Total calibration rows | 12,800 | 3,200 |

The gradient norm of an average over 256 examples is not the average of four norms over 64 examples. Do not simply multiply the calibration batch count by four.

Additionally, `main()` supplies the training `net`, which is DDP-wrapped (and potentially compiled), to the calibration routine. The routine performs two backwards on one forward graph and calls `average_gradients()` explicitly. This mixes DDP reducer synchronization with explicit synchronization; it can be redundant and may fail on the second backward. No distributed execution result has been verified.

Implement a dedicated boundary calibration path:

1. Use the current unwrapped Student native forward and synchronized current EMA Teacher. Do not reconstruct them from `--init`. Bypass the training DDP reducer; use explicit gradient reduction.
2. For each of 50 effective batches, collect four local microbatches, eight rows each. For each microbatch compute FM and SD with identical per-row inputs, noise and timestep. Obtain separate FM and SD gradients (e.g. `autograd.grad` on the unwrapped model), accumulate each in FP32 divided by four. Avoid retaining all four forward graphs at once. Handle unused parameters consistently across ranks.
3. All-reduce the two accumulated gradients separately, divide by world size once, then compute the global VLM gradient norms. Do not average per-rank or per-microbatch norms. Record full-model gradient norms separately as required by the implementation contract; the Expert remains trainable.
4. Compute `r = mean(norm_SD) / mean(norm_FM)`, `lambda_max = 0.25 / r`. Validate finite nonzero required norms. Store the actual microbatch size, accumulation, world size, effective batch, and calibration row count.
5. Clear calibration gradients. Preserve optimizer, FP32 master weights, EMA, completed step, LR schedule and training RNG. Use the dedicated calibration iterator.

If memory requires another implementation of separate gradient accumulation, demonstrate numerical equivalence; do not change the effective batch or reduction semantics.

**Acceptance:** a small deterministic distributed test comparing accumulated calibration gradients and lambda against a single equivalent effective batch; actual 8-GPU boundary smoke test with the production batch and accumulation; finite norms, report confirming 50 x 256, no optimizer or EMA advancement, and successful first paired backward. Retain the 20% VLM gradient-norm share definition.

### F3 — Advance the FM-only evaluation EMA during warmup

In the official branch, `optim.step()` is followed only by an update when `teacher_ema is not None`. The matched control has `teacher_ema=None` and a separate `eval_ema`. Because the branch ends with `continue`, the normal evaluation EMA update is skipped for the first 10,000 updates.

Correct the post-step path:

```python
if teacher_ema is not None:
    teacher_ema.advance(student, reference_net_model, decay=teacher_decay, every=1)
elif eval_ema is not None:
    eval_ema.update(student, args.ema)
```

Use the same EMA decay and per-step semantics for the primary arm and control. Prefer a shared post-optimizer helper rather than duplicated phase-specific code.

**Acceptance:** the FM-only EMA changes from the Base weights during warmup; compare its full recurrence to the distillation arm under identical warmup weights. The 10k control EMA must not be an unmodified Base checkpoint. The control builds no Teacher forward model and performs no Teacher forwards or calibration.

### F4 — Fix DistributedSampler seed

`main()` passes `seed=args.seed * 7919 + rank` to `official_loader()`, which uses it in `DistributedSampler`. Different seeds on different ranks produce different permutations before rank slicing, so the shards may overlap or omit samples within an epoch.

Use a common sampler seed (e.g. `args.seed * 7919`) on all ranks. Keep rank-specific worker/augmentation RNG independent from the shared sampler seed. Continue calling `sampler.set_epoch(epoch)` consistently.

**Acceptance:** for a small known dataset and multiple ranks, check that the rank slices collectively equal the intended common permutation (apart from explicitly dropped tail entries), with no duplicate indices between ranks. Test the next epoch too. This issue is separate from paired-loader sampling with replacement.

## 3. P1 fixes and acceptance gaps

### F5 — Distributed state and resume

The current `MasterWeightAdamW.state_dict()` contains only the current rank's `owned_indices`, FP32 masters and optimizer shard. `save_training_state()` is called inside the rank-0 logging/checkpoint branch. Other ranks' optimizer shards are absent; `load_state_dict()` checks the partition and will reject rank-0 state on other ranks. The restore path also does not load the saved full Student model into the live model, synchronize restored FP32 masters to Student forward parameters, or restore the Teacher forward copy immediately. For a resume after the boundary, the first paired update could query the initial Teacher before the next EMA update.

Implement a distributed checkpoint protocol or explicitly disable resume until it is complete:

- Save every rank's optimizer shard, FP32 masters/moments, ownership metadata, and CPU/CUDA/Python/NumPy RNG state. Write a common manifest and use a barrier/atomic completion marker; do not accept partially written state.
- Restore the full Student and all FP32 master shards consistently, verify forward weights agree with the restored masters, and restore EMA shadow plus synchronized Teacher forward copy before any forward.
- Save and restore both arms' evaluation EMA, including the FM-only arm.
- Save loader epoch, sampler state/progress and paired sampling/worker RNG state, or implement deterministic index-addressable replay. Restoring only process-level RNG is not sufficient for exact DataLoader continuation.
- Persist completed optimizer step, lambda, phase, scheduler position, and the full run contract (including seed, augmentation/paraphrase settings, teacher decay/dtype/frequency, target share, normalization, LR schedule and model input contract). Reject incompatible state.
- A checkpoint exactly at the task boundary may contain `lambda_max=None` if calibration has not occurred. Either save the post-calibration report/state or explicitly resume into calibration exactly once; never silently use an init-time lambda.
- Expose the resume path through the launch interface. Ensure the 10k/20k/final checkpoints have a documented distinction between inference-only and resumable state.

**Acceptance:** compare uninterrupted and interrupted short 2-rank/8-rank runs, with interruptions before, at and after the phase switch. Check Student parameters, EMA, masters/moments, data sequence, lambda and LR on the next update. Single-process tests using ordinary AdamW do not cover the distributed failure. Until verified, do not rely on the current resume feature for production runs.

### F6 — Exact full-model EMA contract

The proposed command explicitly sets `TEACHER_EMA_EVERY=1` and FP32, but the launch defaults remain `every=20`. The continuous parser does not reject nonconforming values. Moreover, the warmup branch calls `advance(..., every=args.teacher_ema_every)` on every step, while the paired branch calls it at the specified interval. With the CPU offload implementation this would apply `decay ** every` every warmup step, changing the time constant if every is greater than one.

For continuous mode require `teacher_ema_every=1`, `teacher_ema_dtype=fp32`, full trainability and the specified decay 0.999 (explicitly set the continuous launch defaults and reject incompatible flags). Update exactly once after each optimizer step in both phases. Match evaluation EMA decay in the control. Legacy modes may retain their existing behavior. Do not equate periodic latest-Student sampling with exact per-step EMA.

**Acceptance:** parser rejection tests and a per-step recurrence with changing Student weights, including Expert weights. Verify no writes into Student during averaging; verify Teacher forward copy and update count at the boundary. Measure full-model per-step EMA memory/transfer cost on the actual node; prior VLM-only measurements do not establish the new throughput.

### F7 — Calibration RNG and reports

`boundary_calibration()` saves/restores CPU Torch, NumPy and Python RNG states, but native noise/time sampling and online augmentation run on CUDA. Preserve CUDA RNG state on each rank as well (e.g. `torch.cuda.get_rng_state(device)` and matching restore, or a correctly scoped `fork_rng`). Ensure calibration uses a genuinely independent data stream; with zero workers, two iterators sharing one `PairedDataset` can still share its mutable variant RNG, so create a separate dataset instance or independent sampler state for calibration.

The existing calibration report only records VLM norms. Add the full-model diagnostic norms, and record true effective batch and EMA identifiers/update count as described in F2.

**Acceptance:** compare the next training random draws and paired sample identities with/without a calibration call under a short test; verify the calibrated report is consistent with the actual gradients and the current Student/Teacher pair.

### F9 — Verify actual official and paired input contracts

The new official adapter uses pinned OpenPI transforms and local LeRobot layout renaming. The paired stream still passes cached actions/images through `DatasetSpace` and `Inputs`. A shared stats file alone does not prove equivalent camera orientation, action semantics or normalization.

Before full training, compare several matched real episode/frame samples across the streams and the official reference path: base/wrist camera mapping and orientation, task string, state, action chunk/horizon, action-channel order, gripper convention, quantile normalization and padding. Include episode-end action padding. Verify official dataset coverage and the resolved statistics file. Use the actual pinned config in the comparison. Correct a mismatch explicitly at the adapter boundary; do not compensate by tuning losses.

**Acceptance:** real data fixture and fixed-batch reference FM forward comparison (with randomness controlled), plus a short official-phase training smoke test. Current layout rename and fake-observation tests are not sufficient evidence of full data equivalence. No specific mismatch is established by this static review.

## 4. P2 — Correct logging and metadata (F8)

- `meta["teacher_mode"]` is still hard-coded to `"frozen"`. Record the actual EMA mode and the actual SD-enabled/control status. Keep teacher metadata internally consistent.
- Paired logging overwrites `clean_fm_frac` with `1.0 - args.clean_fm_prob`, which reports 1.0 when the Student is entirely perturbed. Record actual clean fraction 0.0 and perturbed fraction 1.0 in this phase. Record official warmup as 1.0 original/clean and 0.0 extra perturbation, not NaN.
- Record explicit phase/loader, EMA update count and actual decay, completed step, and lambda. Distinguish ordinary official preprocessing from the custom robustness perturbations. The FM-only control must not be labeled as an SD-trained model.

**Acceptance:** inspect checkpoint metadata and JSONL logs across a short phase transition. Ensure the values match the actual forward path and remain valid machine-readable JSON.

## 5. Run gate

Keep the implementation specification unchanged: Base initialization, full Student training, first 10k official FM only, next 20k all-perturbed Student / clean EMA Teacher, effective batch 256, 20% boundary calibration and 2k SD ramp. Do not add a clean anchor, freeze the Expert, change the teacher rule or introduce new losses as a workaround.

Before spending the full budget, fix F1–F4 and the exact EMA/RNG/input-contract checks (F6, F7, F9). Run a shortened actual multi-GPU job through both phases and boundary calibration. F5 must either pass distributed resume tests or remain explicitly disabled, with no claim of reliable resume. Fix F8 before publishing metrics.

Then run only the specified continuous EMA arm and its matched FM-only control (`SD_TARGET_SHARE=0`), with identical official/paired data schedules, augmentation, optimizer, budget, and evaluation EMA convention. Evaluate Student versus Student and EMA versus EMA under the existing LIBERO/LIBERO-Plus protocol. No new closed-loop result is claimed here.

