# Paper experiment plan: observation-invariant action-flow self-distillation

**Date:** 2026-12-13  
**Scope:** experiment design and paper positioning; no change to the current continuous-EMA method.  
**Reference implementation:** `aefd` at `b6a145480739a3ac309276e5488eb131d4c14195`.  
**Status:** proposed experiments. The 2026-12-13 audit found that the historical control also used SD. Full-K B is pending.

Read together with [the implementation contract](2026-12-09-aefd-continuous-ema-implementation.md), [the corrected 30k results](2026-12-12-continuous-ema-from-base-30k.md), and [the historical mature-initialization 2x2](2026-12-03-aefd-10k-closed-loop.md).

## 1. Research question and paper positioning

Working title: **Learning Observation-Invariant Actions in Vision-Language-Action Models through Self-Distillation**.

The physical state and task determine the required control behavior. An observation-preserving change of camera, appearance, illumination, sensor noise, or equivalent language expression should not require a different physical action merely because the input is represented differently. This assumption is limited to transformations that preserve the task-relevant information and action coordinate system; it does not apply automatically to changes of object layout, robot configuration, task intent, or severe occlusion.

Augmented behavior cloning exposes a policy to more observations with the same expert action labels. Action-flow self-distillation additionally couples predictions for action-equivalent observations. The research question is whether this explicit coupling improves generalization beyond the coverage of the augmented supervised data, while preserving sensitivity to task-relevant changes.

**Hypotheses, not established findings:**

- H1: self-distillation reduces cross-observation action disagreement without reducing action correctness or task sensitivity.
- H2: self-distillation improves closed-loop robustness under pre-defined held-out observation shifts and compositions.
- H3: it reduces the need for distinct augmented observations per expert demonstration, rather than simply increasing training coverage.
- H4 (secondary): it may improve learning efficiency under a fixed number of optimizer updates. Any claim about compute efficiency requires wall-clock/GPU-hour measurements.

Do not frame the paper as a new VLA architecture, a new perturbation generator, or a universal physical-state-invariance method. Clean-to-perturbed supervision and EMA are established ideas. The paper's value must be demonstrated by the behavior of this particular action-flow learning objective under controlled experiments. The motivation and title remain provisional until the experiments support them.

## 2. Fixed method and known evidence

Keep the existing method unchanged:

- Released `pi05_base_jax2pt`; all Student parameters trainable.
- Steps 1–10,000: official LIBERO demonstrations and standard OpenPI training preprocessing, FM only.
- Steps 10,001–30,000: paired data, Student sees perturbed observation and optionally paraphrased instruction; EMA Teacher sees the canonical observation/instruction. Both use the same expert action chunk, noisy action, and flow time.
- FM over 32 padded action channels; SD MSE over the seven real action channels with stop-gradient Teacher. Student receives FM on the perturbed view, not an additional clean FM branch.
- Full-model FP32 EMA, decay 0.999, exactly one update per optimizer step; no separate Teacher optimizer. The final EMA is a single-model deployment checkpoint.
- Effective batch 256, peak LR 5e-5, cosine floor 3e-5, LR warmup 1k, 30k updates, seed 42 for the existing runs. Calibrate the SD coefficient at 10k on 50 effective batches targeting 20% of the summed VLM gradient norms, then ramp over 2k steps. The existing full-data run measured lambda_max=0.07014. Use the same calibration rule for future data conditions, and record actual lambda; do not tune it on test outcomes.
- Corrected `pairs_v2`, online augmentation probability 0.6, paraphrase probability 0.5. No new loss, on-policy flow sampling, clean-anchor loss, frozen Expert, or architecture change in this plan.

### Current results (two SD runs, both seed 42)

| Method / checkpoint | LIBERO | LIBERO-Plus |
|---|---:|---:|
| Released pi0.5-LIBERO (locally evaluated) | 97.05 | 84.08 |
| SD repeat, Student (historical control directory) | 96.30 | 88.25 |
| Current SD, Student | 96.15 | 88.66 |
| SD repeat, EMA (historical control directory) | 96.60 | 90.24 |
| Current SD, EMA | 96.95 | 90.46 |
| Matched augmented FM, Student | TBD | TBD |
| Matched augmented FM, EMA | TBD | TBD |

The historical control recorded `sd_target_share=0.2`, calibrated λ = 0.07203 and trained with SD. The Plus differences of +0.42 pp (Student) and +0.22 pp (EMA) compare two runs of E. The effect of SD relative to B is unmeasured. Retain the original main E as the designated reference and show its repeat separately. Label new SD calibrations with the augmentation replay version, as the historical implementation reused masks but resampled the actual pixel transforms.

The historical mature-init 2x2 did find evaluation-unit-level positive SD effects on LIBERO-Plus: +1.07 pp [+0.36, +1.76] with frozen Expert and +1.56 pp [+0.85, +2.28] with trainable Expert. The freeze interaction was null, not the SD effects. Those runs differ in initialization, data and training budget and are not matched comparisons to the current 30k runs. None of these one-seed intervals estimates training-seed variability.

## 3. Paper main comparisons vs. internal controls

### 3.1 External main table

Report LIBERO (all four suites) and LIBERO-Plus (all seven tracks and official aggregate). Candidate external references: released pi0.5, OpenVLA-OFT/OFT+, OVOA-VLA, RoVLA, Hermite-VLA, RSS, MoLA, and other relevant current strong results. Include backbone, initialization, training data, extra perturbation data, and evaluation protocol when available. Verify every number and paper version against the primary source before inclusion. Do not label cross-paper numbers as equal-budget comparisons or claim SOTA from 90.46%.

Distinguish original LIBERO-only training, independently generated augmentations, and training on extra benchmark-provided trajectories. The released pi0.5-LIBERO is not zero-shot on LIBERO; its evaluation on LIBERO-Plus is transfer to a perturbed benchmark without our additional perturbation training. Our own benchmark evaluation also uses held-out test episodes, but includes related augmentation types during training. Do not describe all of these as identical zero-shot settings.

### 3.2 Essential internal controls

| Arm | First 10k | Last 20k | Distillation | Evaluation |
|---|---|---|---|---|
| A: Standard FM | Official original LIBERO | Official original LIBERO | None | Student and final EMA |
| B: Augmented FM | Same | Same paired perturbed stream as Ours | None | Student and final EMA |
| C: Online consistency | Same | Same paired perturbed stream | Clean current Student, stop-grad target | Student and final EMA |
| D: Same-view EMA SD | Same | Same paired perturbed stream | EMA sees the identical perturbed input | Student and final EMA |
| E: Ours | Same | Same paired perturbed stream | Clean EMA Teacher | Student and final EMA |

A and B are missing. E has one training seed at full coverage. C/D are planned mechanism ablations. D must reuse the Student's exact sampled perturbation, online augmentation and paraphrased prompt. C uses a deterministic target forward on the current weights. Keep Teacher/Student train/eval preprocessing semantics explicit. All paired arms retain the same FM target and supervision. C/D use the same pre-specified boundary calibration target and ramp as E, reporting actual coefficients and any zero/undefined-gradient failure.

A vs. released checkpoint is a recipe comparison, not a controlled causal effect. A vs. B measures the overall change of training data stream (including cache coverage and augmentation), not solely one augmentation operator. E vs. B is the main controlled SD comparison; E vs. C and E vs. D test temporal and observation asymmetry. A stronger direct consistency adaptation (bidirectional gradients on the same backbone and data) is a secondary comparator if the primary hypothesis is supported. Clearly distinguish an adaptation from a full external-paper reproduction; account for extra forwards and FLOPs.

## 4. Core experiment: observation-diversity efficiency

Reduce the number of distinct offline perturbation variants per demonstration while retaining the same physical demonstrations, expert labels, update count, and training schedule. This targets observation coverage rather than demonstration scarcity.

| Offline variants per demonstration | Augmented FM EMA | Ours EMA | Paired SD effect |
|---|---:|---:|---:|
| K=1 | TBD | TBD | TBD |
| K=2 | TBD | TBD | TBD |
| Full K=4 | TBD | 90.46 (repeat 90.24) | TBD |

**Before running:** inspect the actual `pairs_v2` manifests and all variant metadata, record episode and frame coverage, K distribution, categories, severity and realized perturbation parameters. Do not assume K=4 from the old cache. The code's declared category weights are 0.50 camera, 0.12 light, 0.10 background, 0.12 sensor, 0.06 appearance, 0.05 combined (renormalized over implemented categories), and the default mild/moderate mix is 0.70/0.30; these are not measured cache frequencies.

Implementation contract for the subset experiment:

1. Freeze a deterministic, nested subset of variants per episode, with a recorded dataset-subset seed independent of training seed. Keep exactly the same eligible episodes and frames across K settings; if a variable-K cache prevents this, define the common eligible set and rerun the full-K comparator on it rather than quietly comparing different cohorts.
2. Stratify selection as feasible so marginal categories and severity are comparable across K, documenting actual residual imbalance. Record episode IDs, variant IDs, original cache hash, and subset manifest. If K=1 changes category coverage substantially, report this explicitly.
3. Use the exact same subset for FM and SD at each K, including calibration eligibility. No online regeneration of offline variants. Keep online augmentation and language paraphrase distributions fixed between methods and K settings. This isolates **offline rendered variant count**, not the total number of distinct observations: online jitter and paraphrase continue to generate diversity. If studying total visual diversity later, predefine a separate fixed-online-augmentation protocol and rerun both arms, not just Ours.
4. Maintain full 30k budget, effective batch 256 and same 10k official warmup. Sampling with replacement is acceptable but log unique versus repeated variant exposures, because K changes diversity, not sample presentations.
5. Use final EMA for the primary paired comparison and report Student too. Plot success vs. K with uncertainty. Quantify the SD-by-coverage interaction, e.g. (SD-FM at K=1) minus (SD-FM at full K), with paired uncertainty, rather than interpreting significance in one condition and non-significance in another as an interaction.
6. Start with K=1 and both arms; only extend to K=2 after inspecting protocol validity and the result. Do not select a favorable subset seed, perturbation category or budget based on test success.

A positive low-K result would support a conditional observation-efficiency claim, not an across-the-board advantage. If the full-K control remains equally strong, report that explicitly.

## 5. Held-out shift and composition evaluation

Freeze the evaluation manifest before scoring. Once B is available, compare the full-K EMA checkpoints of E and B, with released pi0.5 as a reference.

Predefine the test manifest **before evaluating** either method. Audit the actual cache and online transforms, including compositions and continuous parameter support. Use independent test initial states and task/perturbation seeds. Record camera extrinsics, lighting settings, noise parameters, language variants and composition IDs. Do not use these evaluation settings to select lambda, checkpoints, or training data.

| Test condition | Definition |
|---|---|
| Nominal | Standard clean evaluation |
| Interpolation | Held-out parameter values within the training support |
| Extrapolation | Predefined observable shifts outside the documented training support |
| Composition | Camera + lighting, camera + noise, camera + equivalent language, only if the chosen composition/parameter cell is demonstrably held out |

Use a finite, physically valid severity grid and ensure the task remains observable and actionable. If the full training sampler has nonzero probability over a test region or composition, do not call it strictly unseen; describe it as a new draw or a rare shift instead. Strict holdout of a category/combination may require rebuilding a training subset and rerunning both methods. Robot initial-state and object-layout changes should be evaluated separately as transfer to task-relevant physical shifts, not as action-equivalent training pairs.

Use the same initial conditions, perturbation settings, and action sampling seeds per model. Report each condition and a pre-defined aggregate, success-vs-severity curves, nominal success, and absolute counts; no cherry-picked successful categories. For the existing benchmark report official aggregate alongside all seven tracks (especially retrieve the missing FM-only breakdown).

## 6. Direct mechanism evaluation: action invariance without loss of correctness

Once B is available, use independently held-out expert trajectories and/or simulator evaluation states. The 205 demonstrations absent from the paired cache were eligible during official warmup. Avoid treating them as held out. Split by trajectory. Keep physical states and action coordinates matched and verify task intent and relevant visibility. Use fixed noise seeds and evaluate both Student and EMA, prioritizing EMA. Use the same model weights for a model's clean and perturbed predictions.

### 6.1 Action-flow and generated action disagreement

For each held-out pair, evaluate both models on shared expert-derived flow coordinates (same action, noise and time). Report real-channel flow disagreement. Also start clean and perturbed inference from identical initial noise and use the native 10-step solver to generate full action chunks.

- D_flow = E[||P7(v(clean,x_t,t) - v(perturbed,x_t,t))||^2].
- D_action = E[||P7(A_clean - A_perturbed)||^2].

Report normalized action errors and per-channel errors in original controller units, with translation, rotation and gripper separated. Use first executed five actions and all ten predicted actions as distinct metrics. Do not convert normalized OSC commands to millimeters without a validated controller mapping; executed end-effector displacement can be measured separately from simulator state. Repeat multiple fixed noise draws and summarize by episode or state cluster, not independent frames.

### 6.2 Correctness and task sensitivity

Low disagreement alone is insufficient (a constant policy can achieve it). Report both clean and perturbed expert-action error on held-out demonstrations and closed-loop task success. Single demonstrated actions are not unique ground truth for multimodal policies, so expert-action error is a diagnostic, not proof of control correctness.

Construct negative controls where changing target identity, task intent or physical state genuinely requires different actions, with validated expert/reference actions or task-success criteria. Measure correct response to the change, not merely larger output distance. Avoid treating these as positive consistency pairs.

Optional Teacher diagnostic using saved 10k/20k/30k checkpoints: clean/perturbed FM target error for Student and EMA, sharing actions/noise/time; this tests rather than assumes the Teacher's advantage. Do not infer teacher reliability solely from final EMA success.

### 6.3 Closed-loop success retention

For matching initial-state IDs with nominal and perturbed evaluation variants, report the joint outcome counts (both success, nominal-only, perturbation-only, both fail), unconditional SR, and
R = P(perturbed success | nominal success).
Report each model's denominator, and the paired retention comparison on the common nominal-success cohort. Define aggregation over initial states/variants up front; repeated runs require grouped uncertainty. Do not divide unrelated aggregate benchmark success rates and call that retention. If the existing benchmark does not provide matched initial states, use a new matched evaluation manifest.

### 6.4 Expected reporting

| Method | Flow disagreement | Action disagreement | Expert action error | Task sensitivity | Nominal SR | Held-out SR | Retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| Released pi0.5 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Matched FM | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Ours | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

A reduction in action disagreement alone supports only a limited consistency claim. It is not enough to claim improved robustness unless correctness/sensitivity and independent closed-loop results support it.

## 7. Learning curves and computation

Evaluate existing 10k, 20k and 30k checkpoints, both Student and EMA, on LIBERO and LIBERO-Plus. The 10k checkpoint is a pre-SD reference (separate runs may not be bit-identical; verify actual initial weights and data/RNG contracts). At 20k, the SD term has been active for 10k updates; 30k is the fixed primary endpoint.

Plot SR versus optimizer steps, sample presentations, and cumulative training GPU-hours. Include calibration and Teacher forward/EMA overhead. Existing SD timing is 2.90 s/step during warmup and 3.6 s/step during paired training on 8 A100s; actual matched FM timing is still needed. Report peak memory and inference latency at the same batch/device; inference uses one model in both arms. Do not claim compute efficiency based only on fewer steps or choose the best test checkpoint retrospectively.

## 8. Real-robot extension (conditional on simulation evidence and hardware)

Use a single-arm robot with synchronized external cameras (two or three; optional fixed wrist camera used identically across methods). Record canonical and alternative views of the same teleoperated trajectory, robot states, commanded actions, timestamp alignment, camera positions and instructions. Use a platform-specific action adapter, normalization and safe controller; do not import LIBERO gripper/action conventions. No need for HDF5 episode matching.

A candidate scale is three tasks (target-selective pick/place, drawer operation, precision stacking), 70 training demonstrations per task plus separate validation trajectories, with two or three simultaneous training viewpoints. This is a proposed protocol, not a claimed validated optimum. Pilot standard FM first and freeze a common training schedule using development data. Use identical physical trajectories, action space, pretrained checkpoint, evaluation EMA, and inference settings.

Main controls: Clean FM, multi-view augmented FM, Ours; a matched cross-view consistency adaptation is desirable if resources allow. Compare fewer vs. more training views only with equal demonstrations and matched FM/SD subsets. Reserve distinct physical camera placements and observation combinations for test. Include nominal and held-out views, then real lighting/background changes and predefined compositions. Use matched initial object placements, randomized method order, pre-defined success/time limits, and report per-task/per-condition counts. A starting evaluation design is 10 trials per task per camera location, with multiple held-out locations; scale based on feasibility and uncertainty, not on whether results become positive.

Actual hardware, collection/control frequency, task geometry, synchronization tolerances, and safety constraints remain TBD. Validate remote policy serving, action decoding, low-speed limits and emergency stops before autonomous trials. Do not start large real-robot evaluation merely to compensate for a null simulation effect.

## 9. Statistics, reproducibility and paper integrity

- Same Base initialization and per-condition data/budget/EMA for all self-trained matched arms. Verify recorded command lines and resolved configs, cache/subset hashes, model checkpoint hashes, normalization, training seed and evaluation manifests.
- Existing LIBERO protocol: 2,000 rollouts (50 per task); LIBERO-Plus: 10,030 rollouts. Keep horizon 10, replan 5, native 10-step flow solver and all other evaluator settings fixed. For new shift tests define sample counts and weights before running.
- Pre-specify final EMA official LIBERO-Plus SR at full and K=1 coverage, the SD-by-coverage interaction, and held-out shift aggregate SR. Mechanism metrics and per-track results are secondary. Only E is known at full K. Report Student alongside EMA and document the change from the original Student-primary implementation contract. Record all results including null and negative outcomes.
- Paired differences in percentage points; bootstrap by evaluation units/groups (current reports use 1,005 Plus units and 200 LIBERO units, 20,000 resamples). Verify weighting reproduces the official aggregate and preserve repeated initial-state/perturbation dependencies. Report counts, estimates and 95% intervals. Control multiplicity for confirmatory multiple contrasts, or clearly label exploratory analyses.
- At least three independent training seeds for the main matched claims (proposed 42/43/44); report each seed, mean/std and paired across-seed differences. Evaluation-unit bootstrap is not a substitute for training-seed uncertainty. Do not claim equivalence from a CI crossing zero; equivalence requires a pre-defined practical margin and appropriate testing.
- Keep evaluation test data, including exact instructions/parameters, out of training and hyperparameter selection. Document any overlap of perturbation families with the test benchmark; a known family is not necessarily a held-out family.
- Archive per-rollout results, trajectory-pair metrics, scripts/configs and all evaluated checkpoints. Current distributed resume is explicitly disabled; do not branch from a 10k weights-only checkpoint and call it an identical continuous run. Either run from Base or first verify complete optimizer/master/EMA/RNG/sampler restoration (not a method change).

## 10. Execution order and resource allocation

| Priority | Work | Additional full training runs |
|---|---|---:|
| P0 | Verify resolved training arguments, objective, seed, cache and a shortened phase switch | 0 |
| P0 | Train the missing Full K=4 augmented FM B from Base (seed 42), then evaluate both 30k checkpoints | 1 |
| P0 | Pre-register held-out shifts and per-rollout logging, then evaluate B, E and the released reference | 0 |
| P0 | Compare B/E curves at 10k and 20k, timing, independent action pairs, correctness and retention | 0 |
| P1 | K=1 matched FM and Ours, same deterministic subset | 2 |
| P1 | A: 30k standard FM on official original data | 1 |
| P2 | K=2 if useful for coverage curve; matched runs only | 2 |
| P2 | Online clean consistency and same-view EMA SD (on a pre-specified informative condition) | 2 |
| P2 | Replicate central results across training seeds and subset seeds | TBD |
| P3 | True robot extension and optional independent backbone/benchmark | TBD |

First complete B. Check `sd_target_share=0` in `args.json`, zero SD loss and weight across the switch, no calibration file, advancing evaluation EMA and final `objective=fm_only`. Historical logs contain grouped success counts, so retain individual outcomes in new evaluations. Defer broad ablations and robot work.

Decision rules:
- Report 90.24 and 90.46 as same-seed SD repeats. Estimate full-data improvement only after evaluating B.
- If low-coverage and held-out comparisons show a meaningful, reproducible advantage with maintained control correctness, organize the paper around observation-efficient generalization, including the full-coverage limitation.
- If only action disagreement improves, report a mechanistic consistency finding and the lack of demonstrated success improvement; do not present it as a robustness breakthrough.
- If learning curves improve but final SR does not, discuss optimization/sample-presentation efficiency only to the extent supported by timing and replication.
- If none of the pre-specified comparisons supports SD, the proposed central paper claim is not established. Do not selectively drop strong baselines, change the test protocol after seeing results, or represent augmentation/EMA gains as distillation gains.

## 11. Planned paper figures and tables

| Item | Content |
|---|---|
| Fig. 1 | Motivation: action-equivalent observations, distinction from augmentation coverage |
| Fig. 2 | Existing continuous EMA action-flow SD framework |
| Table 1 | LIBERO-Plus external comparison, training-data protocol, all tracks |
| Table 2 | Standard LIBERO, all suites |
| Fig. 3 | Offline observation-variant coverage vs. success, matched arms |
| Fig. 4 | Held-out parameter/severity and composition success curves |
| Fig. 5 | Action disagreement, expert error, task sensitivity and retention |
| Table 3 | Matched controls and mechanism ablations, including the full-K comparison once measured |
| Fig. 6 | Training learning curves vs. steps and GPU-hours |
| Table 4 | Real-robot evaluation if feasible and supported |
| Appendix | Dataset construction/audit, seed results, raw counts, protocol, costs, limitations |

## 12. Related-work reading pointers

These are reading/comparison leads from the preceding literature discussion, not a verified bibliography or a source of final numeric claims. Check exact titles, versions, sections and experimental protocols against the original papers before writing the manuscript.

- [LIBERO-Plus](https://arxiv.org/abs/2510.13626): controlled robustness benchmark, severity and composition evaluation.
- [VISTA](https://s-tian.github.io/projects/vista/): view-invariant policy learning and held-out viewpoints.
- [RoCoDA](https://arxiv.org/abs/2411.16959): data augmentation, generalization and data-scale analysis.
- [Cross-View Action Consistency](https://arxiv.org/abs/2608.06965): closely related consistency-learning comparator; synchronized multi-view robot data.
- [RoVLA](https://arxiv.org/abs/2605.19678): consistency training and different data regimes.
- [PICA-WAM](https://arxiv.org/abs/2610.26813): cross-appearance self-alignment and action-invariance metrics.
- [Mean Teacher](https://arxiv.org/abs/1703.01780): EMA targets and consistency learning.
- [DROID](https://droid-dataset.github.io/): real-robot synchronized multi-view data collection.
- [Hermite-VLA](https://arxiv.org/abs/2608.01265): candidate strong performance comparator.

The independent research question is not whether another paper's design can be reproduced with our method, but whether our fixed objective delivers demonstrable value beyond the same augmented FM supervision under observation variation. All experimental numbers marked TBD are unmeasured.
