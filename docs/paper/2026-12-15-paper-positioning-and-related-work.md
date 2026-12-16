# Paper development 01: positioning, related work, and evidence plan

Date: 2026-12-15. Evidence cutoff: 84449eff81d6de8785f042f7033f4fb2d9e27636. The direct-from-Base method is now named [AEFD](../AEFD.md). This document begins writing and organizes experiments; it is not a method lock or submission-ready claim. No new compute or code changes authorized here.

## Research judgment and narrative

Following the actual AutoResearch v3 research-judgment and paper-gate references (AdamWong03/autoresearch-skills, improve/research-development-v3), start with the strongest alternatives rather than a novelty slogan. Write Related Work first, then the Introduction once the central claim is bounded. Writing can expose evidence gaps without turning planned experiments into evidence.

The useful question is: **when adapting a pretrained generative robot policy to task-preserving observation changes, can a nominal-observation teacher improve the policy beyond ordinary imitation on the same perturbed demonstrations, without additional observations at deployment?** This is a narrower and more defensible problem than general action invariance. The underlying physical state and task must be preserved for the same demonstration action to remain an admissible target. Changed object layout or robot pose is a separate state-generalization problem, not a nuisance transformation with automatically reusable labels.

A single demonstrated action is a sample, not a complete specification of the conditional action distribution. Flow matching gives a correct supervised target at a sampled flow coordinate. An EMA teacher provides a learned conditional prediction at that same coordinate, possibly averaging optimization noise and using a clearer input. The clean input is available during training only; it is not necessarily more informative at every state, nor is its prediction expert ground truth. The extra signal can be redundant or biased. If the student cannot infer task-relevant information from its available input, distillation cannot create that information. This distinction matters more than claiming that invariance is absent in ordinary augmentation.

We should **not** claim that data augmentation cannot learn invariance, that privileged observations always give a better teacher, that self-distillation uniquely enables extrapolation, or that simply starting at Base is novel. Those would either conflict with evidence or overstate the contribution.

### Mainline and unresolved method choice

User decision: both student arms start at the same pi0.5 Base checkpoint, see only perturbed task observations for FM, and train for the same number of updates. No clean LIBERO warmup. Teacher alone receives nominal paired observations for the proposed method. Retain the original action-field supervision as the first development candidate; do not introduce additive Delta as the default.

Current EMA implementation uses a weight-averaged student, stop-gradient reference, shared noise/time/action, and active action dimensions in SD. With no direct clean student supervision, it is an empirical question whether the EMA's nominal predictions are competent. Do not silently substitute a separately clean-trained teacher; that would be privileged teacher distillation rather than strict EMA self-distillation, with additional training budget. Exact teacher construction, SD schedule, and gradient scale are not yet locked. A perturbation-only FM warmup, if needed, is different from a clean-data warmup and must share the same training stream with FM. No hyperparameter invented for the paper.

### Strongest objections to our story

- Cross-View already aligns action-equivalent pairs in the velocity field and demonstrates improvement over matched FM. Our flow-level target and same-state pairing are therefore not new in isolation. Its bilateral objective has two expert anchors; ours is one-sided and uses an evolving reference. This is a real difference, but is not yet an established superiority.
- PICA-WAM uses perturbed-only training exposure with nominal EMA self-alignment, including matched augmentation-only controls. Hence the asymmetric input setting and EMA alone are also not novel. Its alignment operates in action-stream intermediate representations of a WAM, with layer/noise gaps. We must show why output-field transfer is useful and compare against relevant alternatives, not merely rename self-alignment.
- ROAD-VLA uses same-sized, privileged teachers on student-generated trajectories. Our offline demonstration-state setting is different, but neither “self-distillation for VLA” nor “privileged teachers for VLA” is novel by itself.
- A lower view discrepancy can be obtained by moving both predictions away from the demonstrated action. Success, not agreement alone, is the primary metric. A matched same-view EMA control is required to distinguish nominal-input knowledge from temporal regularization.
- A larger gain relative to a weaker perturbed-only baseline is not enough. Keep the historical strong AugFM and published matched-protocol comparisons visible. A pooled clean+perturbed FM is a separate training-data alternative, not the user's primary ablation. Do not add clean data to the primary control. If claiming a benefit over using all available data directly, a separate pooled-data reference with stated budget is required.
- The positive-method story is conditional on new results. If no incremental benefit survives, report the bounded finding rather than use E1/E2 as proof that a new method works.

## Literature synthesis (checked on Dec 15)

Sources below are original paper text/author resources, with versions noted. Do not use leaderboard numbers without protocol checks.

| Work | Actual operation and supervision | Evidence and boundary | Paper role |
|---|---|---|---|
| [LIBERO-Plus](https://arxiv.org/abs/2510.13626) | Seven perturbation axes; 10,030 evaluation instances; separate diversified training corpus. | Robustness is distinct from nominal benchmark performance. Different perturbations alter different inputs or physical states. | Motivation and evaluation; not a training method baseline by itself. |
| [Cross-View Action Consistency](https://arxiv.org/html/2608.06965v1), [current abstract](https://arxiv.org/abs/2608.06965) | Shared current policy, paired camera renders, common flow noise/time, both views supervised by expert FM, bilateral velocity disagreement penalty. | Camera 79.8±0.8 to 87.2±0.4 with paired FM control; nominal 95.0 in both. Real held-out cameras 48/90 to 67/90, seen 80/90 to 79/90. Stop-gradient ablation also changes time distribution, so cannot isolate the gradient structure. | Closest action-field baseline; camera-specific protocol comparison only. Do not generalize real held-out result to all simulation gain. |
| [RoVLA v1](https://arxiv.org/html/2605.19678v1) | Instructional consistency, action-evolution consistency, and gradient-directed perturbations of visual features and robot state. | Evaluates LIBERO-Plus, RoboTwin, real robot. Different architecture and training signals. | Strong broad robustness comparator; not equivalent to same-state image/EMA training. |
| [On Robustness of VLA against Multi-Modal Perturbations](https://arxiv.org/abs/2510.00037) | RobustVLA regularizes actions across task-preserving input changes, optimizes worst-case action noise, chooses harmful perturbations adaptively. | Seventeen uncertainties across modalities on its own protocol; includes action noise and environment dynamics. | Important overlapping prior art; do not confuse with RobustVLA reinforcement post-training (2511.01331). |
| [PICA-WAM](https://arxiv.org/abs/2610.26813) | Aligns action-stream representations to nominal teacher representations with appearance, noise-level, and layer gaps. Keeps video prediction appearance-aware. | Table 5 five-dimension mean: +Aug 79.0, +Aug+SRA 81.3, action alignment 83.1. This contrast is not an additive causal attribution; on InternW0-Delta full Plus 92.8 to 93.3. Controlled diagnostic separates seen and unseen perturbation families. | Closest asymmetric self-alignment precedent. The method is not simply absolute action velocity distillation. |
| [ROAD-VLA v1](https://arxiv.org/html/2606.25800v1) | On-policy OpenVLA rollout, privileged context re-query, action-token distributions and forward KL as default, advantage-aligned adaptation. | Text guidance can fail; its learning regime and privileged signal differ. | Distinguish offline same-state observation pairs from online adaptation. |
| [Mean Teacher](https://proceedings.neurips.cc/paper_files/paper/2017/hash/68053af2923e00204c3ca7c6a3150cf7-Abstract.html) | Weight averaging to supply consistency targets. | Established learning principle, not new in robotics. | Explain ancestry of EMA target. |
| [Unifying Distillation and Privileged Information](https://leon.bottou.com/papers/lopez-paz-2016) | Generalized distillation using richer training-only representations. | Does not guarantee gains for any particular policy or noisy observation. | Asymmetric training motivation. |
| [pi0.5](https://www.pi.website/blog/pi05) | Flow-matching action expert in pretrained VLA. | Nominal capability and transfer motivation; Base not LIBERO-tuned. | Backbone. |
| [Hermite curves as trajectory priors](https://arxiv.org/abs/2608.01265) | Structured action-trajectory prior. | Action structure is an alternative to view-based supervision; exact metrics/protocol still to audit. | Relevant robust baseline, not the same mechanism. |
| [RoboTwin 2.0](https://proceedings.mlr.press/v306/chen26j.html) | Bimanual generator and 50-task benchmark, randomized environment factors. | Additional simulation setting, with train-data protocol distinctions. | Cross-platform evaluation. |

Cross-View v1 full HTML and current abstract were accessible; v2 HTML was not. PICA-WAM full rendered paper text on its arXiv abstract route was accessible (including Table 5); full LIBERO trainer is not independently checked here. ROAD and RoVLA v1 full HTML were inspected. Further review of closest methods' implementations and newer versions is required before final bibliography and external-result table. Do not cite the unverified name R-DISTILL. No invented citation identifiers or result cells.

## Related Work — English draft v0.1

### Robust vision-language-action policies

Large-scale vision-language-action (VLA) models adapt pretrained visual and linguistic representations to robotic control. Flow-based policies such as the pi family generate continuous action chunks, providing a convenient interface for high-frequency manipulation [pi05]. Nevertheless, competence on nominal tasks does not imply reliable behavior under changes in observation conditions. LIBERO-Plus exposes failures associated with changes in camera viewpoints, appearance, instructions, and physical initial conditions [liberoplus]. Diverse demonstrations and domain randomization increase the range of observations encountered during training [robotwin2]. Such training can itself improve robustness and is therefore a necessary comparison when assessing additional learning objectives. The question addressed here is narrower than general robustness: whether a policy can benefit from a training-only nominal observation of the same task and physical state while learning to act from perturbed observations.

### Consistency learning for robotic action generation

Several approaches explicitly regularize policies across transformations that should preserve the intended behavior. RobustVLA combines input consistency with robust optimization of action disturbances [guo2025robustness]. RoVLA introduces complementary consistency constraints across instructions, action generation, and perturbed internal observations [rovla]. Cross-View Action Consistency is particularly close to our setting: it uses paired camera observations of a shared simulator state and constrains the associated flow velocities while supervising both views with demonstrated actions [crossview]. Its results establish that action-level agreement can complement camera-diverse imitation. These approaches motivate investigating which training signal contributes beyond ordinary augmentation. Our setting studies a one-sided target constructed from a nominal observation, rather than requiring both observations to receive direct action-label supervision in the deployed policy. The distinction concerns the information available to each branch and the direction of supervision; it does not assume that explicit consistency is inherently superior.

### Self-distillation with privileged observations

Knowledge distillation can exploit training-time information unavailable to a deployed predictor [generalizeddistillation], while Mean Teacher uses a weight-averaged model to produce stable consistency targets [meanteacher]. Recent work brings related ideas to embodied policies. PICA-WAM transfers nominal-view action representations across visual appearances while retaining the appearance information needed for video prediction [pica]. ROAD-VLA constructs privileged teachers to refine action-token distributions along online student trajectories [roadvla]. We consider offline imitation with aligned observation pairs and a continuous action generator, asking whether a teacher conditioned on the nominal observation can complement the demonstrated-action target for the perturbed policy. In contrast to online adaptation, the proposed training setup uses existing expert trajectories and requires no privileged observation during deployment. This comparison isolates the added teacher signal under matched perturbed-student training, rather than treating lower disagreement alone as evidence of better control.

Draft notes: the final method paragraph must reflect the actual teacher and objective selected after new training. No result claims are included. Bracketed keys are manuscript placeholders, mapped to the URLs above; not final BibTeX. Citation keys pi05, liberoplus, robotwin2, guo2025robustness, rovla, crossview, generalizeddistillation, meanteacher, pica, roadvla correspond to the respective source rows.

## Introduction plan, not a finished contribution claim

1. Start from a concrete failure: a camera or appearance changes while the manipulation problem does not. A competent policy should still complete the task. Distinguish observation robustness from physical-state adaptation.
2. Explain augmentation fairly: it exposes varied views to the same demonstrated action and can already make a strong policy; it does not explicitly use the teacher's nominal-conditioned prediction. This is a potential additional learning signal, not a claim of guaranteed information gain.
3. Explain why action generation is the appropriate interface: both branches operate at matched flow coordinates, and supervision can be added at training time while leaving inference unchanged. Contrast bilateral consistency, feature alignment, and online privileged adaptation without dismissing them.
4. Introduce the chosen AEFD method only after its teacher construction is locked. State why the actual objective and training regime address the question, not how many components it has.
5. Contributions should report only confirmed gains against matched training, scope of generalization, and mechanism evidence. Final abstract, title, contribution bullets and headline numbers wait for results. Possible descriptive working title: "Learning Robust Flow-Based Robot Policies from Paired Observations". This is not a final novelty claim.

## Claim–evidence map

| Claim | Current evidence | Status / required evidence |
|---|---|---|
| Standard augmentation can already be strong | Historical 30k full Plus AugFM 9077/10030 vs SD 9073/10030; plain 97.30 vs 96.95. | Established for the historical recipe; warmup RNG differs, not causal null across all SD. |
| Nominal observations can improve closed-loop feedback on some visited states | [Frozen report](../experiments/2026-12-15-closed-loop-privileged-signal-results.md): original-failure motion replacement 11/34 vs 5/34; disjoint reserve 13/66 vs 7/66. | Privileged intervention evidence; no deployable learned correction claim. |
| Additive cross-checkpoint response should be the method | [E3](../experiments/2026-12-15-privileged/e3.md): primary Delta 40/68, Absolute 43/68, Own Clean 45/68. | Not supported as a priority. Reserve cross-checkpoint outcome not yet available at cutoff. |
| Asymmetric nominal teacher improves perturbed-only FM | Agreed new setup; no new training result. | Unestablished; primary paired training comparison. |
| Clean teacher adds more than same-view EMA | Historical residual decomposition suggests confounding by lag. | Same-view SD ablation needed. |
| Gains extend beyond perturbation support | T1 hypothesis; no verified result at cutoff. | Frozen evaluation with train support audit, pre-fixed held-out camera/sensor conditions, no selection. |
| Generalizes to bimanual simulation and real hardware | Planned only. | Actual paired-data feasibility and end-to-end evaluation. |
| No extra inference cost | Teacher only in training by design. | Verify final evaluation graph, latency and parameter counts. |

## Experiment organization linked to the narrative

The primary capability is closed-loop task success, not flow error. Model initialization, student input distribution, task/action labels, noise, schedule, batch, evaluation and selection must match in the central FM-only versus AEFD comparison. Compare teacher compute explicitly. Keep independent training seeds and paired evaluation streams. Report task-cluster uncertainty and full official per-track rates. Do not select test perturbation amplitudes after seeing wins.

### Main simulation tables

- LIBERO: all four suites, standard protocol, nominal task competence; compare published protocol-compatible pi0.5, OpenVLA-OFT and relevant recent approaches. Include matched perturbed-only FM and proposed method.
- LIBERO-Plus: all 10,030 official entries, all seven tracks and official aggregate. Include training exposure column; distinguish observations/language from layout and robot state. Strong historical AugFM and released pi0.5 are references, not the new primary causal comparison. Report Cross-View camera-only in a dedicated comparison with wrist camera and sampling protocol stated. RoVLA, PICA-WAM, Hermite and RobustVLA are candidates after original table and protocol audit; different backbones/data regimes should be labeled, not ranked as controlled ablations.
- RoboTwin 2.0: retain as third simulation benchmark, separate policy trained from Base. Standard easy/hard evaluation and matching perturbed-only FM vs AEFD. Original clean-to-random reference uses clean demonstrations; our paired observation augmentation changes training exposure. Show separate protocol groups. First verify state restoration and synchronized nominal/perturbed rendering (not independently generated randomized trajectories); if full 50-task coverage is infeasible, fix a representative subset before evaluation and label it clearly. Do not assert feasibility or full-benchmark result before checking simulator integration.

### Core ablations

| Configuration | Student initialization | Student FM input | Teacher input | Interpretation |
|---|---|---|---|---|
| AugFM | Base | Perturbed only | none | Main fair ablation |
| Same-view SD | Base | Perturbed only | identical perturbed view | Separates EMA temporal signal |
| AEFD | Base | Perturbed only | same-state nominal view | Tests incremental nominal observation signal |

Same instruction for clean/perturbed visual comparisons; if semantically equivalent language rewriting is enabled, record how it is coupled. A separate language-only analysis can distinguish it from image changes, but avoid a combinatorial training sweep. Match optimizer steps and student data; record actual teacher forward compute. Candidate nominal-only or pooled-input FM references are not replacements for the agreed perturbed-only control. For a claim about efficiency, compare at matched wall-clock/compute as well as steps. Optional nested data coverage and schedule sensitivity only if central results warrant and resource budget allows.

### Generalization and real robot

Use existing held-out severity/combination evaluation plan: separate in-support independent observations, out-of-range and held-out compositions; define support using actual cache and online transforms. Preserve visibility and task semantics. No extrapolation claim on physical changes without appropriate training and evaluation.

Real robot: nominal, held-out camera placement, background, lighting; consider explicitly held-out camera compositions if feasible. Use the same expert trajectories for both student arms, synchronized views or precisely paired image transformations; physical camera shifts must be real 3D viewpoint changes. Proposed tasks: pick-and-place, precision stacking, two-stage transfer; hardware feasibility and expert collection budget pending. Initial planning envelope 50 demonstrations per task, 20 trials per task/condition/model (480 trials for 3 tasks, 4 conditions, 2 models), not authorized or completed. Fixed trial manifest, objective success predicates, horizon, alternated model order, report raw counts and uncertainty. Pilot feasible task/reset/hardware setup before final selection. Avoid moving objects or robot pose and claiming unchanged action labels. Robot safety and stopping criteria part of protocol.

## Writing order

1. Related Work draft above, expand closest-prior-art comparison using full methods and source code where available.
2. Introduction next: concise problem, fair prior art, specific question, method overview. No final contribution claims until evidence.
3. Experimental Setup and Methods: write verified invariant pieces in parallel, lock the teacher/schedule only when chosen; generate table shells with explicit protocol grouping.
4. Results and Discussion: fill from actual versioned outputs and distinguish development from independent validation. Keep material null results and limitations.
5. Abstract/title last, user review of final claims before submission.

This is a working paper handoff, not a readiness certificate. Deadline Dec 31 is a planning constraint, not a reason to claim unsupported novelty or substitute a descriptive intervention for a trained policy result.
