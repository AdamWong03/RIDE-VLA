# AEFD: continuous from-base EMA self-distillation — implementation specification

**Status:** implementation contract; implemented, with the review resolution recorded in
[2026-12-10-continuous-ema-review-resolution.md](2026-12-10-continuous-ema-review-resolution.md).

## 1. Fixed run configuration

| Setting | Value |
|---|---|
| Student initialization | released `pi05_base_jax2pt` |
| Teacher initialization | exact copy of the initial Student |
| Student trainable parameters | full VLM + full Action Expert, including action/time projections |
| Total optimizer steps | 30,000 |
| Effective global batch | 256 |
| Per-microbatch global batch / accumulation | 64 / 4 on 8 GPUs (8 rows per rank) |
| Total training samples | 7,680,000, excluding calibration forwards/backwards |
| Task warmup | first 10,000 optimizer steps, official LIBERO data only |
| Distillation phase | remaining 20,000 optimizer steps, paired data only |
| Learning rate | peak 5e-5, cosine floor 3e-5 |
| LR warmup | 1,000 optimizer steps, independent of task warmup |
| Optimizer | existing FP32-master AdamW, betas (0.9, 0.95), eps 1e-8, weight decay 1e-10 |
| Gradient clipping | global norm 1.0 after accumulation |
| Teacher update | full-model EMA, decay 0.999, after every optimizer step |
| Teacher gradient | none; eval mode throughout |
| Teacher storage | FP32 EMA shadow, BF16 forward copy; CPU offload allowed |
| Distillation calibration | at completed step 10,000, 50 effective batches, target share 20% |
| Distillation ramp | 2,000 optimizer steps after task warmup |
| Paired-phase clean Student fraction | 0.0 |
| Paired-phase online augmentation | existing Student-only augmentation, probability 0.6 |
| Paired-phase paraphrase probability | 0.5, existing reviewed `data/paraphrases_libero_v1.json` |
| Action horizon / action width | 10 / 32 |
| Distillation channels | first 7 physical action channels |
| State prompt | off, pinned OpenPI `pi05_libero` input contract |
| Seed | 42 |
| Activation checkpointing | enabled |
| Save checkpoints | 10k, 20k, 30k (Student and EMA) |
| Evaluation | existing corrected LIBERO and LIBERO-Plus protocol |

Use one training process, one Student, one optimizer and one global learning-rate schedule. No reinitialization or optimizer reset at 10k. Do not load the released LIBERO-finetuned checkpoint as either Student or Teacher. The final deployment architecture is the original pi0.5.

## 2. Data loaders and input contracts

Create two distinct data streams.

### 2.1 Official LIBERO stream (steps 1–10,000)

Use the pinned OpenPI official `pi05_libero` training data configuration, including the original LIBERO demonstration dataset, official observation/action transforms, camera ordering, image orientation, action horizon, task instructions, normalization and ordinary training-time image preprocessing.

- No `pairs_v1` dataset substitution. No custom camera/background/light/sensor/appearance perturbations, ECSD GPU augmentation or paraphrases.
- Use the official loader's full training demonstration coverage, not only episodes successfully included in the paired cache.
- Use the official model's normal FM computation, or an explicitly verified equivalent native `VelocityNet` path. If the latter is used, expose a preprocessing train flag for the official phase. Existing `ecsd/flow.py` forces `train=False`; do not inadvertently disable OpenPI's ordinary training augmentation in this phase.
- Ensure the data adapter applies each transform exactly once. An already normalized official action/state tensor must not be passed through a raw-state or raw-action normalization path again.
- Do not implement this phase by setting `clean_fm_prob=1` on `PairedDataset`.

### 2.2 Paired stream (steps 10,001–30,000)

Reuse `pairs_v1` through `ecsd/data/pairset.py::PairedDataset`. Each sample contains one original demonstration state and action chunk, one clean observation, one same-state perturbed observation, canonical instruction and optional verified paraphrase.

```
images_clean      -> Teacher only
prompt            -> Teacher canonical instruction
images_perturbed  -> Student only
prompt_perturbed  -> Student instruction
state, actions    -> shared
```

Use all six existing offline perturbation categories. Select one existing variant per access. Apply existing online augmentation with probability 0.6 to the Student only, and use the reviewed paraphrase bank with probability 0.5. Do not augment or paraphrase the Teacher. Disable additional random model-side preprocessing in both paired forwards to avoid independent uncontrolled transforms.

The Student uses a perturbed observation on every row. No clean-mask sampling, identity-row injection, clean FM anchor, or clean-ratio rescaling in this phase. A canonical instruction is valid when no paraphrase is sampled; the visual input still comes from the perturbed branch.

Require the two loaders to share the same physical action semantics, channel ordering, padding, horizon and normalization statistics. Check source episode/frame association and camera orientation. Use the pinned official LIBERO statistics for both phases; if the cache stores actions in a different space, explicitly convert to the common official model space exactly once. Do not change normalization at the phase boundary. Reject a mismatched cache rather than silently continuing. No physical-state-changing perturbation is included in same-state pairs.

## 3. Student and EMA Teacher

Initialize the full Student from `pi05_base_jax2pt` and create the Teacher from the same weights.

All Student parameters in the native action-generation path remain trainable throughout both phases. In particular, do not freeze the Action Expert, its action input/output projections, or time-conditioning modules. Teacher forward weights are always frozen with `requires_grad_(False)`, and the Teacher is in evaluation mode.

For each completed optimizer step k:

$$
\bar\theta_{k+1}=0.999\,\bar\theta_k+0.001\,\theta_{k+1}.
$$

Update every model parameter, including the Expert. The Teacher is an EMA of the Student, not an independently optimized model. No teacher backward or optimizer. Keep the EMA active during the task warmup as well as the distillation phase. No reset or copy of Student weights over the Teacher at the 10k boundary.

Implementation:

- Reuse `EmaTeacher` and its FP32 shadow mechanism, with no VLM-only parameter filter.
- Use CPU offload if needed. Set `teacher_ema_every=1` for this specification. Updating only from the latest Student every 20 steps with decay raised to the twentieth power is an approximation, not exact per-step EMA. Do not silently use that approximation.
- Update after the optimizer step, never after each accumulation microbatch. Use the updated Student parameters (cast to FP32 for the average); copy the averaged weights into the Teacher's BF16 forward model before the next distillation forward.
- During warmup no Teacher forward is necessary; the FP32 shadow still updates each step. Materialize/synchronize its BF16 forward copy before the first calibration batch at 10k.
- For calibration and paired training every rank must query the same EMA weights. Keep in-place parameter copies compatible with compiled forwards. Check consistent parameter names/tied weights and avoid double-averaging shared tensors.
- The per-step CPU transfer cost for a full-model EMA is not yet measured. Do not change the EMA semantics to meet a throughput target.

## 4. Training losses

### 4.1 Task warmup

For the first 10,000 completed optimizer steps, draw only official LIBERO batches and optimize native FM:

$$
x_t=(1-t)A+t\epsilon,\qquad u_t=\epsilon-A,
$$

$$
\mathcal L_{FM}=\operatorname{mean}_{B,H,32}(v_S-u_t)^2.
$$

No Teacher forward, no SD graph, no SD gradient, and lambda is exactly zero. This is independent of the 1,000-step LR warmup.

### 4.2 Distillation phase

For each paired row, draw one Gaussian noise tensor and one flow timestep using the native OpenPI sampling functions. Construct x_t and u_t once and pass the exact same tensors to both models.

$$
v_S=f_\theta(o_p,l_p,x_t,t),\qquad
v_T=f_{\bar\theta}(o_c,l_c,x_t,t).
$$

Use native model forward/KV paths for both. No cross-expert decode, hidden-state matching, or Teacher KV reprojection.

$$
\mathcal L_{FM}=\operatorname{mean}_{B,H,32}(v_S-u_t)^2,
$$

$$
\mathcal L_{SD}=\operatorname{mean}_{B,H,7}
\left(P_7(v_S)-\operatorname{sg}[P_7(v_T)]\right)^2,
$$

$$
\mathcal L=\mathcal L_{FM}+\lambda(k)\mathcal L_{SD}.
$$

Both terms cover all paired rows. No division by a perturbed-row fraction (the fraction is 1). Compute loss reductions in FP32. Keep all 32 FM channels, including padding, consistent with native pi0.5 training. Do not change the relative reduction conventions when calibrating or training.

Teacher forward under `torch.no_grad()` (or safe inference mode with a normal detached output tensor for the Student loss). Student forward must retain gradients through the complete action-generation path.

## 5. Calibration at the phase boundary

After completing optimizer step 10,000 and its EMA update, use the actual current Student and EMA Teacher, not the original Base weights and not a frozen copy of the Student.

Calibrate using 50 effective global batches of 256 paired rows with exactly the Stage-2 augmentation and paraphrase configuration. Use a separate deterministic calibration iterator so that training sampler progression is not consumed. No optimizer update, clipping, scheduler advance, or EMA update during calibration.

For each calibration batch compute the two gradients separately, before weighting and clipping, with the same noise/time/observations for FM and SD. Accumulate four microbatch gradients and average across ranks before computing each norm. Use the existing trainable-VLM scope for calibration (both losses' norms over the same VLM parameters); the Expert is still trainable and receives both losses in actual training. Log the full-model norms as well for inspection, but do not use them to silently redefine the target.

$$
r=\frac{\operatorname{mean}_i\|g_{SD,i}\|_2}
        {\operatorname{mean}_i\|g_{FM,i}\|_2},
\qquad
\lambda_{max}=\frac{0.20}{0.80r}=\frac{0.25}{r}.
$$

The 20% is the initial share of the sum of the two VLM gradient norms at full calibrated weight, not a persistent per-step gradient share and not a mixture coefficient in action space.

Adapt the existing `calibrate()` implementation for effective-batch accumulation and an in-process mid-training call. Avoid the DDP reducer's normal training backward for the separate calibration gradients; use an unwrapped-model calibration path and explicit rank reduction (or equivalent verified implementation). Clear all calibration gradients before training resumes. Preserve Student and Teacher parameters, optimizer/master weights, scheduler position and training RNG state. Reject nonfinite or zero required norms; never silently fall back to an old Base-init calibration.

Save `grad_share_step10000.json`: completed step, Student and EMA checkpoint identifiers, batch/accum/world size, gradient scope, measured mean norms, r, lambda, target share, freeze flag, clean ratio, augmentation and paraphrase settings, normalization identifier and teacher decay. Reuse this lambda only when resuming the same run.

## 6. Continuous schedule and training loop

Let k be the number of completed optimizer steps before the next update (0-based). Use one 30,000-step LR schedule: linear warmup for k < 1,000; cosine from 5e-5 to 3e-5 over the rest of the run.

$$
\lambda(k)=
\begin{cases}
0,& k<10000,\\
\lambda_{max}\min(1,(k-10000+1)/2000),&k\ge10000.
\end{cases}
$$

The first paired update (completed step 10,001) has lambda_max / 2000; full weight is reached on completed step 12,000. Do not reuse the existing step-zero-based `aefd_weight()` ramp without adding the task-warmup offset.

Reference pseudocode (new implementation contract, not an executable patch):

```python
student = load_pi05_base()
enable_all_student_parameters(student)
teacher = init_full_fp32_ema(student, decay=0.999)
optimizer = build_master_adamw(student)
clean_loader = official_libero_loader(...)
pair_loader = paired_libero_loader(...)

lambda_max = None
for k in range(30_000):
    if k == 10_000:
        teacher.sync_forward_copy()
        lambda_max = calibrate_at_boundary(
            student, teacher, paired_calibration_loader,
            effective_batch=256, batches=50, target_share=0.20,
        )  # no update; clear gradients afterwards

    clean_phase = k < 10_000
    weight = 0.0 if clean_phase else (
        lambda_max * min(1.0, (k - 10_000 + 1) / 2_000)
    )
    set_lr(optimizer, k, total=30_000, warmup=1_000,
           peak=5e-5, floor=3e-5)
    optimizer.zero_grad(set_to_none=True)

    for micro in range(4):
        with ddp_no_sync_except_last(micro, accum=4):
            if clean_phase:
                batch = next(clean_loader)
                loss = official_native_fm(student, batch)
            else:
                batch = next(pair_loader)
                A = shared_normalized_actions(batch)
                eps, t = sample_native_noise_time(A)
                x_t, u_t = flow_terms(A, eps, t)
                obs_p = student_perturbed_observation(batch)
                obs_c = teacher_clean_observation(batch)

                v_s = student(obs_p, x_t, t)
                with torch.no_grad():
                    v_t = teacher(obs_c, x_t, t)
                fm = (v_s.float() - u_t.float()).square().mean()
                sd = (v_s[..., :7].float() -
                      v_t[..., :7].float()).square().mean()
                loss = fm + weight * sd

            (loss / 4).backward()

    clip_grad_norm_fp32(student.parameters(), 1.0)
    optimizer.step()
    teacher.update_full_model(student, decay=0.999)
    # checkpoint/log with completed_step = k + 1
```

Do not divide by world size twice: DDP averages rank gradients and each microbatch loss is divided by accumulation count. Log losses averaged across all microbatches and ranks, not only the last microbatch. The full Student parameter set and optimizer remain unchanged across phases. Recompile graphs if required by the two preprocessing paths; a change of data stream must not recreate the optimizer.

## 7. Files and interfaces to implement

The following names are proposed new interfaces, not flags already supported by the repository.

| File | Required change |
|---|---|
| `ecsd/data/official.py` (new) | Adapter to pinned OpenPI official LIBERO loader, with verified normalization/preprocessing contract |
| `ecsd/data/pairset.py` | Reuse existing pair loader; preserve canonical Teacher prompt and original clean view |
| `ecsd/model.py` | Explicit native input adapters for official and paired streams; enforce matching input contract |
| `ecsd/flow.py` | Separate native official training preprocessing from deterministic paired forward preprocessing; reuse native velocity computation |
| `ecsd/train.py` | New continuous schedule, official loader warmup, in-process boundary calibration, full-model EMA, paired all-row loss, phase-aware logging and checkpointing |
| `scripts/train.sh` | Add explicit continuous EMA mode; do not route it through existing `aefd` mode that freezes the Expert |
| `tests/` | Add phase, data, loss, EMA, calibration and schedule tests |

Proposed launch interface (implement before use):

```bash
ECSD_INIT=/path/to/pi05_base_jax2pt \
ECSD_NORM_STATS=/path/to/libero/norm_stats.json \
ECSD_PAIRS=/path/to/pairs_v1 \
ECSD_PARAPHRASES=data/paraphrases_libero_v1.json \
RUN_TAG=_continuous_ema \
STEPS=30000 BATCH=64 ACCUM=4 GRAD_CHECKPOINT=1 \
LR=5e-5 MIN_LR=3e-5 WARMUP=1000 \
TASK_WARMUP=10000 SD_RAMP=2000 SD_CALIBRATE_STEPS=50 SD_TARGET_SHARE=0.2 \
CLEAN_FM_PROB=0 ONLINE_AUG_PROB=0.6 \
TEACHER=ema TEACHER_EMA_DECAY=0.999 TEACHER_EMA_DTYPE=fp32 \
TEACHER_EMA_DEVICE=cpu TEACHER_EMA_EVERY=1 SAVE_EVERY=10000 \
bash scripts/train.sh continuous_ema
```

Resolve the official data source through the pinned OpenPI config and its dataset root; do not use ECSD_PAIRS as the official data source. Reject incompatible flags for this mode (frozen Expert, checkpoint Teacher, nonzero paired clean fraction, wrong task/ramp boundaries). The legacy modes remain unchanged.

## 8. Checkpoints, evaluation and matched FM control

Save Student and EMA at completed steps 10,000, 20,000 and 30,000. At the phase boundary save the calibrated lambda and training state (optimizer including FP32 master weights, EMA FP32 shadow, global step, sampler/RNG state) so a resume cannot silently reset the training schedule or teacher. Store the teacher mode consistently in metadata; do not retain a hard-coded `teacher_mode: frozen` for this run.

Log completed step, phase, actual loader, FM, SD (zero during warmup), lambda, LR, Student clean/perturbed fractions, EMA update count, actual Teacher movement, gradient norm, peak memory, and input contract. Save ordinary inference checkpoints with the existing checkpoint format and matching stats.

Use the existing LIBERO (2,000 episodes) and LIBERO-Plus (10,030 instances) evaluator: horizon 10, flow steps 10, replan 5, existing seed and per-suite limits. Evaluate the final Student as primary; report the EMA separately. Do not silently substitute the Teacher for the Student.

One matched FM-only control: identical Base initialization, official data for 10k, paired perturbed Student data for 20k, full trainability, seed, data/augmentation, optimizer, schedule, budget and evaluation EMA; SD weight fixed at zero and no Teacher forward. Compare Student with Student and EMA with EMA. A single seed is sufficient for this initial implementation run; no additional method variants are specified.

## 9. Implementation acceptance checks

Before a full run:

1. Assert the first 10k updates read only the official loader and produce exactly zero SD contribution. Verify that the official adapter agrees with OpenPI's reference transforms on a fixed batch.
2. At the first paired update, assert Student reads perturbed images and Student prompt; Teacher reads the matching original clean images and canonical prompt. Assert identical state/action identity, noise, x_t and t, and no Teacher augmentation.
3. Check Student Expert has nonzero FM gradients on a representative warmup batch and remains trainable after the switch. Teacher has no gradients.
4. Numerically check the full-model FP32 EMA recurrence, including Expert parameters, against a short per-step reference. EMA updates exactly once per optimizer step, not per microbatch. Verify forward-copy synchronization.
5. Verify the 32-channel FM and 7-channel SD loss reductions and that every paired row contributes to both. Identical inputs and identical weights in eval mode should give zero SD up to numerical tolerance.
6. Verify calibration averages gradients at effective batch size 256, uses the actual 10k Student/EMA pair, leaves optimizer/EMA/global step unchanged, and records the correct 20% norm share.
7. Test the boundary with a shortened schedule: switch loaders once, preserve optimizer state, ramp from zero only after the switch, and resume consistently before/after the boundary.
8. Smoke-test the actual 8-GPU batch/accumulation and full-model EMA for memory and finite losses. Measure transfer/step cost; no unmeasured memory or throughput guarantee is part of this specification.

