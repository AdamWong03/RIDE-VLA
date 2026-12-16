# AEFD direct-from-Base training decision

> The direct-from-Base method was renamed from ECSD to AEFD on December 16. The original comparison, teacher and schedule are unchanged. See the [current contract](../AEFD.md).

Date: 2026-12-15. Evidence cutoff: `5520aa9854c50bbba88e1d926da5754c01428fdc`. User-approved direction: remove the clean-task warmup, keep the Student's FM data strictly perturbed, and compare against FM with identical student training exposure. This document is an experiment/development brief, not manuscript text, a completed run, or a claim of efficacy.

## 1. Why return to direct-from-Base training?

The existing 30k continuous-EMA comparison spends 10k updates on official clean LIBERO data and 20k on paired perturbations. Its deployment EMA scores are 90.50% FM and 90.46% SD on LIBERO-Plus. The old pre-SD trajectories are also RNG-confounded. This does not answer whether SD helps when the student learns the target task from perturbed observations from the beginning.

Cross-View Action Consistency ([paper](https://arxiv.org/abs/2608.06965)) starts from pi0.5 Base and jointly supervises both nominal and perturbed views with demonstrated actions, adding a velocity-consistency penalty. It does not require a separately competent frozen action teacher. Our asymmetric training question is different: keep the Student's direct expert supervision on perturbed observations and use nominal views only in the reference forward. Do not reproduce Cross-View by quietly adding clean FM rows to our primary control. Direct Base training is a training setting, not a contribution by itself.

## 2. Historical failures we must not repeat

Read [base-init analysis](2026-12-03-base-init-analysis.md), [failed 30k runs](2026-12-06-from-base-30k.md), [early EMA experiment](2026-12-08-base-ema-all-perturbed.md), [two-stage runs](2026-12-08-from-base-two-stage.md), and [continuous EMA](2026-12-12-continuous-ema-from-base-30k.md).

| Historical run | Expert | Teacher | Observed result |
|---|---|---|---|
| AEFD Base 30k | Frozen | Frozen Base | LIBERO 1/2000; Plus 0/10030 |
| DirectVel Base 30k | Trainable | Frozen Base | LIBERO 1/2000; Plus 2/10030 |
| AEFD Base256 LR5 | Frozen | Frozen Base | LIBERO 1/2000 |
| Full FM Base (30% clean, 60% online augmentation, pairs_v1) | Trainable | None | LIBERO 95.0% at 10k; 96.5% at 30k |
| Early EMA, zero clean FM | Frozen expert in the historical recipe | EMA | FM loss 0.0891 at step 100, 0.3268 at step 500, fluctuated around 0.28–0.40 until stopped at 15k; no final closed-loop score established |
| Continuous EMA, 10k clean + 20k perturbed | Trainable | Full-model EMA | Plus 90.46%, LIBERO 96.95%; matched historical FM 90.50%, 97.30% |

The frozen Base teacher probe had clean/perturbed seven-channel velocity MSE 0.3386/0.3363, compared with 0.0454/0.0641 for the LIBERO specialist. This supports the concern that a frozen generalist target is not competent enough for the target task. The early EMA experiment used a roughly 1.0259 SD coefficient obtained from an initial gradient ratio for a 50% share. Neither freezing the Base action expert nor imitating an immature frozen teacher should be retained.

The earlier learning-rate and effective-batch increases did not rescue the failing recipe. The historical full-FM run is evidence that the backbone can learn directly from Base, NOT evidence that the new strictly perturbed-only data contract is already validated. Historical runs differ in data cache version, supervision, parameter freezing, schedule and initialization; they do not isolate the individual causal contribution of each factor. In particular, the early EMA failure does not prove that zero clean FM is intrinsically impossible, and the later 0.07014 coefficient was calibrated at 10k under a different contract, not at Base.

## 3. Agreed primary comparison and one mechanism control

All three arms use identical pi0.5 Base student weights and the same perturbed-only expert supervision from step 1.

| Arm | Student FM observation | Additional target | Purpose |
|---|---|---|---|
| AugFM | Perturbed only | None | Primary ablation / fair training alternative |
| AEFD | Perturbed only | Full-model EMA on paired nominal observation | Test total incremental value of the proposed learning signal |
| Same-view SD | Perturbed only | Full-model EMA on exactly the student's perturbed input | Separate nominal-view signal from temporal self-distillation |

Same-view SD is a mechanism control, not a substitute for the main FM comparison. The two SD arms should use the same coefficient and onset schedule. All arms use the same demonstrated action, flow time, noise, normalization, trainable parameters, optimizer budget and deployment averaging. No clean FM rows, no official clean LIBERO stream, no independently clean-trained teacher in this comparison. A nominal image can be available in the paired record without entering Student FM. An independently trained privileged teacher would be a separately named method/compute condition requiring a new decision.

### Proposed common configuration

- Init: released `pi05_base_jax2pt`; verify exact converted weight identity and normalizer.
- Train the VLM and action expert; no expert freezing. Full-model FP32 EMA decay 0.999 per optimizer update; BF16 forward as in the recent continuous recipe. FM has the same deployment EMA, even though it has no reference forward.
- Corrected `pairs_v2`, same training split, perturbation support and data sampler; `clean_fm_prob=0` throughout.
- 30,000 optimizer updates; effective batch 256 (64 x accumulation 4 on eight ranks where applicable), total 7.68M student sample presentations.
- AdamW and optimizer settings from the recent continuous recipe; peak LR 5e-5, cosine floor 3e-5, 1k LR warmup. The LR warmup is not a clean-data warmup.
- Keep established perturbation types and online augmentation contract (historical online probability 0.6), provided identical replay in the arms. For this visual-mechanism comparison use the same instruction tokens in both branches, including any verified paraphrase sampled for the student. Do not conflate canonical-vs-paraphrased instructions with image-view difference. Retain paraphrase augmentation across students (historical probability 0.5); report the resulting scope as visual transfer with language augmentation, not a new proof of language-specific distillation.
- Use the existing FM loss on 32 padded flow channels and the existing SD loss on the seven real action channels, across the full 10-step prediction horizon. Keep expert actions as ground-truth supervision. Do not add the Delta intervention to training.
- SD onset: small coefficient, smoothly introduced; no dedicated clean stage. If a task-learning period is needed, it must use the same perturbed stream and count within the common 30k budget. **Concrete first-development default proposed here**, not a measured optimum: first 2k updates FM-only in every arm, then linear ramp to lambda=0.07 over the next 2k, then fixed through 30k. This is a conservative starting setting motivated by the mature recipe, not a claim that its gradient ratio transfers. Compare and log the actual SD/FM gradients and their direction during training. Use a common schedule for the two SD arms; do not recalibrate separately to equal positive gradient shares at initialization. If early gradients are pathological, record the development change and repeat the matched comparison rather than silently adjusting one arm. Any substantive change in teacher or objective returns to research decision.

The 2k/2k schedule and matching of actual instruction tokens are concrete development choices made to operationalize the agreed direction; they are not yet experimentally established. No clean warmup is authorized. Do not interpret the schedule as requiring an already mature teacher at step 2k. The EMA reads a domain not directly supervised by Student FM and may fail to provide useful predictions; measure this rather than assume a clean input implies a competent teacher.

## 4. Implementation requirements before training

The [latest code audit](2026-12-15-privileged/audit.md#从-base-只看扰动图的三组对照) (commit cf060f8) is essential. Simply setting task_warmup=0 in the old continuous launcher will not implement this design: the official-data argument can be rejected, and with zero explicit weight the legacy switch can disable SD in both arms. Implement an explicit perturbation-only direct-Base path with a verifiable SD enable/schedule and no unused official stream. Keep old experiment configurations reproducible.

- Check loaded weights, expert trainability, parameter groups, normalization, state-input setting and real action dimensions. Use corrected cache alignment; verify observation/action clocks rather than assume from old pairs_v1.
- Isolate reference construction from CPU/CUDA/data-loader RNG. Preserve sampler, exact student augmentations, prompts, epsilon and t across arms before their weights diverge. Record per-rank RNG checks. The original 10k discrepancy must not recur.
- In Same-view SD reuse the already constructed augmented/tokenized Student Observation (not a second stochastic augmentation call). In AEFD replace only the prescribed image inputs with the paired nominal ones; match tokens, masks, other conditioning and flow coordinates. Document camera slots actually changed.
- Ensure the target is detached and full-model EMA updates after the optimizer update. Match EMA dtype/decay/cadence and checkpoint selection in FM and SD. Compare Student vs Student, EMA vs EMA, not Student vs another arm's EMA.
- Test that FM actually has no SD gradients, and both SD arms have the declared nonzero schedule when active. At identical initialization and identical inputs Same-view SD gradient is zero; this is expected and must not trigger an infinite or enormous calibrated weight.
- Verify checkpoint, loss logging, command-line arguments and gradient norms on a small representative pilot. No new implementation should be called validated merely because it parses or runs one step.

## 5. Development and evaluation

Start from the main AugFM and AEFD pair. Same-view SD is the essential next matched mechanism control if a usable method emerges; it may be run alongside if resources permit. Save Student and EMA checkpoints at 10k/20k/30k and retain actual configuration, learning curves, teacher prediction error on nominal/perturbed paired train/validation states, SD/FM gradient ratios, update time and memory. Use a fixed representative closed-loop development subset at milestones; report full LIBERO and all official LIBERO-Plus entries at the prespecified final checkpoint. Do not infer success from FM/SD loss alone. Do not choose the best checkpoint on the final test set. Record training and evaluation seeds and pair evaluation noise/initial states where supported; replicate the supported comparison with independent training seeds before strong claims.

The main primary endpoint is task success under the official Plus protocol, with nominal LIBERO competence as a co-reported outcome. Report per-track effects and paired uncertainty; distinguish observation/language changes from physical state changes. The historical strong FM 90.50% remains an important reference, not the new matched ablation. A larger SD–FM gap obtained only by weakening the new baseline is not sufficient for a competitive method claim.

Interpretation:
- If AugFM fails to learn, first check the shared training/data contract and action pipeline. The SD arm cannot establish a fair robust-learning result against a broken control.
- If AEFD improves over functioning matched AugFM, validate the magnitude, retention of nominal competence, task distribution, and independent seed. Same-view SD tests whether the nominal-view signal adds value beyond temporal averaging.
- If Same-view SD explains the gain, do not attribute it to nominal-observation knowledge transfer. If AEFD improves over Same-view SD but not over FM, that is mechanism evidence, not an improvement over the learning baseline.
- If AEFD fails to improve on a strong FM control, inspect the recorded teacher reliability and optimization before revising the method. Do not reflexively add a new component or tune on benchmark failures.

The E3 primary results do not support prioritizing additive cross-checkpoint Delta transfer (40/68 vs Absolute 43/68 and Own Clean 45/68). Keep the existing velocity-distillation mechanism for this development round. Preserve existing reserve and held-out perturbation studies; do not gate this new training setting on an unlimited diagnostic program. New training data must not contain official evaluation trajectories or failure states.

## 6. Scope

This is the research/experiment decision only. Paper prose remains in chat, as requested. The agreed core ablation excludes clean Student data; broader pooled-input or clean-trained teacher comparisons are separate reference questions, not changes to the core comparison. RoboTwin and real-robot protocol preparation may continue independently but does not authorize new training or execution here.

No code, optimizer run, or new result is produced by this commit. The implementation and results must be recorded separately.
