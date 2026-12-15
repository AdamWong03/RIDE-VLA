# ECSD research decision — transfer view-specific corrections, not the whole policy

Date: 2026-12-15 (UTC+8). Evidence cutoff: `200c2cfcd111c260896cd696f2002e053835f8dc`.

Status: research decision and final frozen-weight comparison. No new training is authorized here. This is a continuation of [the closed-loop privileged-signal plan](2026-12-15-closed-loop-privileged-signal-plan.md) and [the completed primary diagnostics](2026-12-15-privileged/protocol.md), not a replacement for their results. The immediate goal is to converge on a defensible main method in time for the December 31 paper deadline.

## 1. Research judgment

Retain the original ECSD objective: use an existing VLA policy's action-generation knowledge to learn robustness across observations of the same physical state. The issue is not whether to invent another robustness method. It is whether we can isolate the useful knowledge from the original self-distillation mechanism, without unnecessarily changing an already competent policy.

The latest evidence favors a **state-dependent, view-specific motion correction** as the next mainline development hypothesis. Global velocity consistency, teacher strength alone, larger distillation weights, and a different EMA schedule are not sufficient explanations of the remaining failure. Do not claim that the hypothesis is established or that the proposed correction is already a deployable method.

## 2. Evidence and what it actually supports

All figures below refer to the pinned commit above. The primary E1 sample is 160 camera and 80 sensor cases; weighted rates use the task-cell population weights. The primary E2 sample is 68 states from 34 source trajectories (17 failed and 17 successful), with two branches per trajectory. The reserve has 120 states from 60 disjoint source trajectories (33 failures and 27 successful controls). Branches from one history are dependent. These are development evaluations on an inspected benchmark, not final independent paper evidence.

### 2.1 Do not explain away the null result as a late-training schedule issue

[Matched E1 results](2026-12-15-privileged/e1_paired.csv):

| EMA checkpoint | AugFM | SD | SD − FM (pp), paired 95% CI |
|---|---:|---:|---:|
| 10k, before SD | 82.50 | 76.65 | −5.85 [−10.29, −1.35] |
| 20k | 92.09 | 92.24 | +0.16 [−3.53, +3.85] |
| 30k | 93.27 | 93.70 | +0.43 [−3.14, +3.94] |

The two runs already differ before SD. The subsequent catch-up is interesting but cannot be attributed to SD by subtraction, because learning trajectories, random streams, and regression to the mean can differ. No early closed-loop benefit has been isolated. Do not prioritize early stopping or another schedule sweep on this evidence.

The [earlier diagnosis](2026-12-15-distillation-diagnosis.md) found that the same EMA's clean-view velocity regression advantage on the training cache decreases from about 26% at 10k to 2.7% at 20k and near zero at 30k. FM also learns most of this invariance. At 30k, approximately 87% of the SD residual projection is associated with the same-input student/EMA discrepancy, rather than the view change. This is a residual decomposition, not a parameter-gradient attribution.

### 2.2 Clean-view knowledge has value at particular decisions, not uniformly

[Timing](2026-12-15-privileged/timing_paired.csv) and [E1](2026-12-15-privileged/e1_paired.csv) comparisons for FM30:

| Observation intervention | Weighted success (%) | Gain (pp) |
|---|---:|---:|
| Original input | 93.27 | — |
| Clean RGB throughout | 93.09 | −0.19 |
| Clean RGB before first finger contact only | 93.70 | +0.42 |
| Clean RGB after first finger contact only | 96.24 | +2.97 |
| Clean RGB and remove benchmark descriptor | 97.77 | +4.50 |

Camera late vs early is +6.35 pp [0.34,12.49]; late vs original across camera and sensor is +2.97 pp [−1.08,7.32]. Clean RGB plus removal of descriptor is +4.50 pp [1.18,8.11]. The latter is a privileged intervention and changes two input factors. It is not an official score. The contact results suggest a timing dependency, not a universally optimal phase selector. Keep the original prompt in the primary correction comparison, and do not mix the text intervention into the method.

### 2.3 Persistent motion feedback is a stronger lead than gripper-only alignment

[E2 rates](2026-12-15-privileged/e2_rates.csv), [paired results](2026-12-15-privileged/e2_paired.csv), independent continuation noise:

| Intervention | Original failure branches (n=34) | Original success branches (n=34) |
|---|---:|---:|
| FM30 perturbed (redraw) | 5 | 31 |
| Clean first chunk only | 4 | 29 |
| Clean gripper only, repeatedly queried | 4 | 30 |
| Delayed clean view | 9 | 33 |
| Clean view throughout continuation | 10 | 34 |
| Clean motion, perturbed gripper, repeatedly queried | 11 | 34 |

For continuous motion replacement on failure branches, paired wins/losses are 8/2 against redraw, +17.65 pp [0.00,33.33]. For clean view throughout, wins/losses 7/2, +14.71 pp [−2.63,30.56]. Motion replacement is a promising intervention, not a demonstrated superiority over all-channel clean continuation. The selection of failure branches means that these percentages cannot be extrapolated to benchmark success.

The [replay audit](2026-12-15-privileged/audit.md) records a corrected motion continuation, initially 10/34 and after exact replay 11/34. Preserve both records and the sensitivity conclusion. Tiny wrist rendering differences are an observed source of replay variability; do not hide them.

### 2.4 Distinguish common policy changes from view-specific changes

Following [response.md](2026-12-15-privileged/response.md), let P,C denote the FM30 outputs at perturbed/clean inputs of the same state and noise, and Q,D the corresponding SD30 outputs. Define

$$
M=((Q-P)+(D-C))/2,\quad V=((Q-P)-(D-C))/2.
$$

The identity is

$$
(\|Q-P\|^2+\|D-C\|^2)/2=\|M\|^2+\|V\|^2.
$$

For executed first-five six-dimensional movement, the common-change component accounts for:

| Measurement | Common component squared share |
|---|---:|
| Demonstration velocity (2048 rows) | 94.9% |
| Demonstration sampled actions (4096 rows) | 93.9% |
| E2 velocity along FM path (68 states) | 88.0% |
| E2 sampled normalized action (68 states) | 83.2% |
| E2 controller commands (68 states) | 79.8% |

On the demonstration sample the disturbed-side MSE increases 10.57%; the symmetric decomposition assigns +9.66 percentage points of that relative change to M, +0.90 to V. This is not a causal attribution to the SD loss, since the historical training runs were not strictly paired at warmup. It is an observation that common policy movement dominates the difference between these checkpoints and is largely invisible to a view-consistency metric.

### 2.5 A concrete candidate for transferable knowledge

Use sampled actions rather than calling these quantities velocities. At a fixed physical state, define the clean-minus-perturbed movement response of checkpoint k as

$$
\Delta_k(s,\epsilon)=P_{5,6}\big[a_k(o_c,\epsilon)-a_k(o_p,\epsilon)\big].
$$

Here a is the full action chunk obtained from the standard sampler, P_{5,6} retains the first five executed actions and six continuous arm channels. The paired noise is shared; expectation over noise defines the mean response. [Independent-noise direction comparison](2026-12-15-privileged/e2_directions.csv) on 52 camera branch states:

| Candidate relative to FM30 current-state mean response | Median cosine |
|---|---:|
| FM30 independent half-sample | 0.997 |
| FM20, same state | 0.911 |
| SD30, same state | 0.726 |
| SD30 perturbed minus FM30 perturbed | 0.007 |
| FM30 view response at another time in same trajectory | 0.026 |

FM20's response reduces squared error to the FM30 response by 86.1% [64.3,90.2] relative to zero response. The comparison uses disjoint noise halves to avoid shared-noise correlation. FM20 and FM30 are from one training lineage, and the reference is not an expert label. Do not claim a universal cross-model invariant or that this direction is always correct.

The previous unused five actions predict the next ordinary motion fairly well (90.93% reduction in squared error vs zero), but the corresponding previous-tail view correction explains only 5.25% [−17.69,20.95] of the next live correction; directly using the old clean tail is worse than retaining the current perturbed action. See [response.md](2026-12-15-privileged/response.md). Hence corrections should be checked at current physical states and recomputed at replans, not assumed to persist over the prediction horizon.

**Working explanation:** the useful signal may be a small state-conditioned motion response, whereas absolute-output SD largely constrains common behavior, including correct task-specific behavior. This is consistent with the diminishing cache-average teacher privilege and the closed-loop feedback results. It is a research hypothesis with specific evidence, not yet an identified causal training mechanism.

## 3. Finish one experiment, not another diagnostic program

### E3: transfer the response of another frozen policy

The existing [protocol section “Can one transfer just the difference measured by another policy?”](2026-12-15-privileged/protocol.md) already specifies this comparison. Execute it as written, not as a new sweep. At the evidence cutoff the protocol exists, but the final Delta/Absolute outcome table was not present in the inspected results. First inspect the current jobs and artifacts; if already running or complete, reuse the verified outputs. Do not duplicate the study.

At **every** new replan, obtain three complete action predictions using the same current physical state, original descriptor, and shared Gaussian initial noise:

- U = FM30(perturbed).
- A = FM20(perturbed).
- B = FM20(clean).

Let C = FM30(clean). All quantities are in controller command units, with the original unmodified controller and action bounds.

| Arm | Executed first six channels | Gripper |
|---|---|---|
| Redraw baseline | U | U |
| Absolute (`redraw_absolute`) | B | U |
| Delta (`redraw_delta`) | U + (B − A) | U |
| Own Clean (`redraw_motion`) | C | U |

These are sustained interventions until success or original timeout, each using its own live states. The difference between Absolute and Delta at a common state is the same-view checkpoint difference A−U. This comparison directly tests the value of removing the common policy change. It does not make B or C a ground-truth action. Also retain the native FM20 perturbed and clean continuation controls where available as specified in the existing protocol.

**Sample and controls.** Use all 68 fixed primary branch states and all 120 fixed reserve states from [branches.csv](2026-12-15-privileged/branches.csv) and [branches_reserve.csv](2026-12-15-privileged/branches_reserve.csv), including original successful controls. Maintain the existing independent continuation noise keys, remaining horizon, simulator/controller reset/replay checks and original native prompt; same inputs/weights must reproduce the existing action predictions. Keep primary and disjoint reserve separate; the reserve was sampled from the same benchmark and is not an independent final test set. No tuning any scaling coefficient or choosing favorable subsets. No using benchmark task labels to route an intervention. No default change to the evaluator.

**Report required:**

1. For each arm and split, success counts separately for original failed and original successful trajectories, matched wins/losses against redraw, and paired Delta vs Absolute and Delta vs Own Clean. Cluster by task and source trajectory; distinguish states from histories. For the reserve, also report the fixed matched-control subset; missing matches stay explicit. Show uncertainty and leave-one-task sensitivity where concentration is high.
2. Number and magnitude of out-of-bound motion commands before normal controller handling, fraction of decisions with clipping, and actual executed command differences. Delta may extrapolate outside support, so any win or loss must be interpreted with this check. If large saturation is the explanation, do not silently tune a coefficient on these evaluation states.
3. Reproducibility checks at branch points, same noise and action identity, channel assembly at every replan, and consistency with the existing audit. Reuse verified primary controls instead of rerunning them. Record failures, compute cost, exact checkpoint identifiers and code provenance.
4. Whether the effect is distributed over tasks and appears in both the original failure and success strata without comparable harm. A gain on 188 selected branches is not a population success-rate gain.

The required artifact is a compact results report plus existing-style CSVs and reproduction details under the privileged experiment directory. **No additional broad diagnostic experiments in this round.** If another already launched reserve or language experiment completes, preserve its results; do not expand the scope.

## 4. Decide the method based on E3

| Outcome | Research action |
|---|---|
| Delta improves on redraw, retains successful behavior, and consistently improves over Absolute on the reserve; Own Clean also provides useful feedback | Prioritize view-specific correction distillation as the mainline development. The existing ECSD idea now has a more specific target. |
| Delta and Absolute both help, with no reliable difference | There is evidence for useful teacher feedback, not for a special benefit from subtracting common policy movement. Do not claim correction-specific novelty. Prefer the simpler existing teacher transfer if it can be justified and fairly validated. |
| Own Clean helps but cross-checkpoint Delta fails | The current policy has a useful state-specific clean response, but the chosen cross-policy transfer is not established. Reassess teacher competence and how to preserve a same-policy clean anchor. Do not automatically train a Delta target. |
| Delta helps only on one task, one seed, or selected failures and damages successful controls | Do not interpret as a general mechanism. Use the prespecified reserve and uncertainty to decide whether any useful effect remains; no more outcome-conditioned searching. |
| Neither sustained Delta nor Absolute nor Own Clean provides reliable benefit on the reserve | The current correction hypothesis lacks adequate support. Do not spend another 30k run on a new correction loss or an arbitrary EMA schedule. Reassess the research claim and available deadline; no false positive method claim. |

A modest, coherent effect with adequate controls is useful; this is not a mechanical significance-only gate. The purpose is to choose a method-development investment, not to establish the final paper result from a privileged intervention.

### Conditional mainline development (not yet an implementation request)

If the first outcome is supported, retain pi0.5, standard FM, same-state observation pairs, and teacher/student training. Develop a way of conveying the teacher's **view-dependent corrective displacement** while retaining the Student's existing operating competence. Do not add a new network just to name a method. Do not simply copy the inference-time Delta equation into a training target.

In particular, a target of the form `stopgrad(current_student_perturbed + teacher_delta)` applied on every update can keep pushing in the same direction after the desired correction has been learned. A fixed reference action/field or an explicitly anchored objective may prevent this, but the right formulation needs to be derived against the learning mechanism and the E3 results. A two-view agreement loss alone can also collapse the difference without ensuring correct behavior. The intended endpoint is a Student that needs only native perturbed observations at deployment, not a simulator clean view, the second checkpoint, a task label, or a hand-designed contact oracle.

The following are design constraints rather than choices already made: preserve expert FM for task correctness; distinguish sampled actions from instantaneous flow velocity; use shared action noise when comparing views; protect existing clean and perturbed behavior; decide whether first-five movement supervision is justified by the intervention; keep the gripper's native supervision; never use an old demonstration label for a different physical state. Additional state coverage, if necessary, must come from independent training-environment rollouts and validated successful correction trajectories, not the LIBERO-Plus test failure states used in E3.

Only after evidence supports a coherent target should we implement and run one focused matched training comparison. Match data, optimizer budget, trainable parameters and evaluation, fix the warmup RNG confound identified at 10k, and retain a strong FM control. If the correction mechanism requires extra computation, account for it. Later confirm with independent training seeds and held-out evaluation rather than treating the diagnostic as a successful ablation.

## 5. Keep the language finding separate

[Language paired results](2026-12-15-privileged/language_paired.csv) on 320 main cases: FM30 original 87.96%, simple frozen retrieval 96.54%, two-way choice 96.55%, privileged canonical command 97.37%. Simple retrieval improves by 8.57 pp [4.09,13.43]; the weighted full-benchmark projection is about +1.31 pp, **not** a measured complete benchmark gain. The task inventory is a known 40-command vocabulary; the all-input prefix audit and no-label controls are described in [language.md](2026-12-15-privileged/language.md). A different name can still allow task success, so do not equate retrieval accuracy with policy understanding.

This is a related finding about access to existing skills, not the core action-distillation mechanism. Do not add the text model to our method simply to raise the overall score or use a label-based evaluation shortcut. Preserve its separate analysis and any already planned full-inventory results.

## 6. Paper and immediate priorities

- Dec 15–16: finish E3 and already running reserve comparisons; consolidate the diagnosis into one concise decision report. No broad new inference sweeps or training until the E3 decision.
- Dec 17–20: if supported, develop and test one coherent mainline method, rather than multiple unrelated losses. Reuse the existing ECSD trainer and corrected cache; ensure fair controls before spending a full budget.
- Dec 21–25: freeze the supported method and complete the actual claim-matched evaluation, essential ablations, independent seeds and observation-generalization evidence.
- Dec 26–31: finish paper, figures, limitations, and any feasible supplementary or real-robot results. These are target dates, not guaranteed runtime estimates.

Write Introduction, Related Work, task/observation formulation, implementation protocol, and the measured failure analysis now. Keep physical-state perturbations distinct from observation changes. The current strong AugFM remains the honest baseline. A successful frozen intervention would justify development, not establish that the final learning algorithm works. Do not present the continuous SD null result as a positive method result; do not substitute analysis plots or real-robot results for matched simulation evidence.

**Decision at this commit:** complete the existing Delta-vs-Absolute comparison and its prespecified reserve. Then choose the smallest coherent ECSD development supported by the actual closed-loop results. Stop extending diagnostics merely because another interesting correlation appears. No code changes or new training requested by this document.
