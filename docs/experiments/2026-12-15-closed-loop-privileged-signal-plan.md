# ECSD research decision — locate the remaining recoverable robustness gap

Date: 2026-12-15 (UTC+8). Evidence cutoff: `a8c553f43e214d4833247acf6876823e11a74acb`.
Status: research decision and frozen-weight experiment specification; no new results.
Scope: inference, simulation, existing artifact analysis only. No optimizer update or new training in this round. Preserve ECSD, the current checkpoints, and the strong AugFM control. The [December 15 diagnosis](2026-12-15-distillation-diagnosis.md) is the evidence base, not a task to repeat. This document supersedes the *next experimental action* in the [December 13 plan](2026-12-13-paper-experiment-plan.md), not its historical records.

## 1. What has changed in our understanding

The central question is not whether data augmentation can teach invariance (it clearly can), but why explicit consistency provides an additional gain in some robust VLA methods and not in ours, and whether clean-observation knowledge can still address the residual failures of a strong augmented policy.

From the latest [closed-loop counts](2026-12-15-distillation-diagnosis/closed_loop.csv):

| Group | AugFM EMA | SD EMA | SD − FM (pp) |
|---|---:|---:|---:|
| LIBERO-Plus overall | 9077/10030 | 9073/10030 | −0.04 |
| Observation (5 tracks) | 6463/6955 | 6455/6955 | −0.12 |
| Physical state (2 tracks) | 2614/3075 | 2618/3075 | +0.13 |
| Camera | 1488/1599 | 1480/1599 | −0.50 |
| Sensor | 1511/1601 | 1531/1601 | +1.25 |
| Language | 1327/1537 | 1323/1537 | −0.26 |
| Background | 1025/1076 | 1020/1076 | −0.46 |
| Light | 1112/1142 | 1101/1142 | −0.96 |
| Layout | 1336/1525 | 1327/1525 | −0.59 |
| Robot initial state | 1278/1550 | 1291/1550 | +0.84 |
| Plain LIBERO | 1946/2000 | 1939/2000 | −0.35 |

Observation gains are not being masked by the physical-state tracks. All individual track intervals include zero; sensor noise is an exploratory lead, not an established win. One training seed, imperfectly matched warmup CUDA RNG and unpaired action noise in the historical evaluator are real limitations. Do not claim equivalence or reliable harm from these results.

The new frozen-weight analysis has already established:
- On 1024 shared rows from the training cache, clean-view relative teacher velocity error advantage SD/FM is 25.98/27.72% at 10k, 2.69/0.79% at 20k, 0.08/0.38% at 30k. FM alone reduces EMA cross-view velocity disagreement by 95.6% by 20k. These are on-cache measures, not proof about rollout failures.
- At 30k (2048 rows), changing Student to EMA at the perturbed input explains 99.6% of the mean teacher error advantage (point estimate); the clean-view contribution is near zero. Around 87% of the SD residual projection is same-input teacher/student discrepancy. Neither ratio measures parameter gradients.
- Current SD lowers same-coordinate velocity disagreement by 25.1%, but the view-variance term accounts for only 2.21% of FM's measured two-view velocity risk. About 76% of the improvement is in the last five of ten predicted actions, which are not directly executed with replan=5.
- After actual Euler sampling, first-five continuous action MSE against demonstrations increases 12.2%; both mean-to-demo and sampling variance contribute. Gripper switching disagreement is concentrated in a small tail. A demonstration is not the unique optimal action, so this is not a closed-loop causal attribution.
- In 320 static simulator starts, camera disagreement is +18.0% (interval crosses zero), image noise disagreement −48.6% (one task contributes much of the difference), and same-view sampling noise disagreement +17.5%. Static starts do not measure contact, recovery, or terminal success.

**Interpretation:** the current training objective spends much of its late budget on a signal that is no longer strongly observation-specific, and its measured invariance improvements do not translate into executed-action quality. This is stronger than a generic “FM too strong” story but still does not explain the residual closed-loop failures. Do not infer that increasing lambda, changing EMA decay, masking the wrist, or introducing a new loss will fix them.

The older positive DirectVel (+1.56 pp) and AEFD (+1.07 pp) results remain useful leads, not definitive evidence: mature initialization, different budgets, clean-FM exposure, teacher dynamics and the old pairs_v1 cache differ. See [mature results](2026-12-03-aefd-10k-closed-loop.md) and [cache provenance correction](2026-12-10-continuous-ema-review-resolution.md).

## 2. Literature comparison: why equal augmentation is not equal learning opportunity

Rechecked original HTML/abstracts and the PICA author repository on 2026-12-15. Keep each author's metric and protocol separate; these are related-work evidence, not our reproduced benchmarks.

| Work | Within-paper comparison | Relevant difference |
|---|---|---|
| [Cross-View Action Consistency, arXiv:2608.06965v1](https://arxiv.org/html/2608.06965v1), Tables 1–2, Appendix A/C | Same rerendered pairs FM 79.8±0.8 → bilateral 87.2±0.4 on camera track, 3 training seeds. Stop-gradient 84.3 (also changes flow-time distribution). | Wrist masked in both training and testing, both views get FM, same-model bilateral loss; residual viewpoint problem is larger than in our two-camera FM (93.06%). Absolute scores not comparable; no causal attribution to wrist or bilateral alone. |
| [RoVLA, arXiv:2605.19678v1](https://arxiv.org/html/2605.19678v1), Sec. 3 and Table 4 | Perturbation-trained backbone 77.1; EC 78.2; IC+EC 80.5; full 82.0. | IC uses semantic instruction variants as training data rather than an additional explicit loss; the large language gain must not be presented as a same-data effect of loss alone. OC and EC target distinct failures. Different VLM/action generator. |
| [PICA-WAM, arXiv:2610.26813](https://arxiv.org/abs/2610.26813), [author repository](https://github.com/YudeZou/PICA-WAM-release) | Fast-WAM Plus 51.5→85.2; InternW0-Δ 92.8→93.3 (author backbone comparisons, not matched-augmentation ablations). | WAM video prediction can retain appearance and propagate it into action representations; PICA aligns action features across appearance, layer depth and noise, not final velocity targets. Its small increment on a strong backbone is a relevant counterexample to “all other methods gain a lot.” |
| [AlignVLA, arXiv:2612.01027](https://arxiv.org/abs/2612.01027), Table 5 | Expanded demonstrations + DBC: LIBERO/Plus 84.6/39.0; APC only 94.8/68.9; PPC only 92.4/61.4; full 97.2/78.7. | Action-preserving correspondences and task-stage alignment offer different learning signals. Its starting policy is far weaker; stage equivalence is not numerical action equivalence. Do not copy the losses or claim that it solves our setting. |

Cross-View v1 HTML was accessible; v2 HTML and PICA full-text retrieval were not reliable in this pass. The PICA author README supports the mechanism and backbone scores, but a fresh exact Table 5 augmentation comparison is not claimed here. For paper submission, pin revisions and verify full protocols, especially train/test camera overlap, data budget, rollout count, and which comparison truly uses identical data. No external numbers are to be mixed into our formal table without protocol labels.

Research implication: a paired objective only adds meaningful learning when it acts on a real remaining capability gap. Cross-View reinforces same-model disagreement without directly shifting the mean output target (in output coordinates); our EMA SD also shifts the target toward teacher velocity and increases real-channel weighting. AlignVLA illustrates a different source of supervision across trajectory stages. Neither literature nor the current cache probe establishes what missing signal our FM actually needs. The decisive test is whether *the same physical situation that defeats the strong FM policy is solvable by a clean view and an existing competent policy*.

## 3. One decisive investigation, two linked frozen-weight experiments

### E1 — Temporal and observation counterfactual in actual closed loop (primary)

Question: is there an early period with usable SD gain, and is there still a recoverable observation gap at convergence?

**Fixed sample before running:** use official LIBERO-Plus camera IDs (160, stratified by suite, task and available camera perturbation subtype, approximately proportional to subtype; deterministic manifest seed 20261215) and sensor IDs (80, stratified by suite/task). If a stratum is too small, include it completely and document the allocation. Keep original task instructions, initial conditions, objects, robot state, native two-camera interface and full episode horizon. These are development diagnostics on a previously consulted benchmark, not independent final paper evidence. Save manifest before inspecting new outcomes. Use same IDs in every arm. Do not select tasks by past SD advantage. Report weighted track summaries and raw subset counts; this is not a full benchmark estimate without appropriate weighting.

**Checkpoint matrix (EMA weights):**
- FM 10k, SD 10k (pre-SD sanity; separate warmups, not identical weights), FM 20k, SD 20k, FM 30k, SD 30k.
- For all six, run the normal perturbed-input evaluation. Reuse old per-instance predictions only if exact manifest, action-noise seed and protocol match; otherwise rerun.
- For FM 20k and FM 30k, rerun with the relevant perturbation removed *from the observation provided to the same policy*, at every replan, while retaining the same physical initial state, physics, task, controller, and wrist image. For camera, render the nominal scene camera from the current live simulator state; for sensor, use pre-corruption RGB from the same state. For sensor, generate the identical corruption for the normal arm from a separate deterministic stream. If a perturbation includes something that cannot be cleanly isolated, flag and exclude that instance symmetrically before looking at results. Do not substitute a separately reset plain LIBERO episode for the clean counterfactual.
- If the 30k clean counterfactual shows meaningful rescue, extend the clean/perturbed comparison to released pi0.5-LIBERO and the 10k EMA checkpoint(s) as teacher candidates. If the budget permits, include SD30 clean to distinguish lost competence from observation sensitivity. No retraining.
- Use existing `ecsd/eval/{libero_env,libero_plus,actors,cluster}.py` and `ecsd/data/render.py`; inspect exact camera and sensor semantics first. Render-only intervention must leave qpos/qvel, sim time, object state, wrist observation and controller state unchanged. Check against the normal observation and document actual camera extrinsics/intrinsics. If this cannot be implemented faithfully, stop that counterfactual and report the blocker, not a substitute benchmark.

**Protocol:** same 10-action horizon, 10 Euler steps, replan 5, max steps and success rule as existing evaluation. Pin checkpoint identities and normalization stats. Derive the per-episode environment seed and per-replan action noise from stable IDs, independent of batching/worker assignment; use matched draws across arms, keep action noise independent of environment and sensor RNG. Validate reproducibility on a few cases before evaluation; preserve previous evaluation artifacts. Start with one fixed eval seed. If conclusions depend on a few episodes, repeat the same manifest under one additional independent eval seed or expand camera IDs as resource permits; not an independent training seed.

**Report:** per-checkpoint success, SD−FM with task-cluster paired intervals, clean−perturbed, and 2×2 transition counts (both succeed, clean only, perturbed only, neither). Report rescue rate among normal failures *and* new failures among normal successes. No claim of a strict oracle upper bound: clean observations can also harm and rollouts diverge. The same-policy clean/perturbed contrast establishes a specific observation intervention, not a training-method effect. Archive action chunks, physical states, timestamps, replan noise seeds and terminal status for E2. Compare 10k pre-SD differences to put 20k effects into context; do not subtract warmup differences and call the result causal.

### E2 — On-policy state rescue and teacher adequacy (primary, use E1 rollouts)

Question: if a clean view helps, is the corrective signal available at realistic decision states, and can a clean teacher actually finish the task rather than just match an expert label?

Use all available FM30 perturbed failures from E1 (cap 40 per track using manifest-order sampling), plus one task-matched successful trajectory per failure where available (cap 40 per track). State this outcome-conditioned selection explicitly; it is diagnostic, not a population win rate. Include failures from both arms' outcomes in reporting, never tune on a hand-picked visualization. From each original trajectory choose two deterministic checkpoints near 1/3 and 2/3 of its replan count (clamp to valid nonterminal replans, deduplicate); log phase/contact/gripper status, but do not select by model disagreement. If snapshot restoration lacks full simulator/controller/RNG fidelity, replay the exact executed action prefix from reset and verify physical and controller state plus observation hashes. No branching from a terminal state. If validation fails, restrict conclusions to E1, do not fake paired replay.

From each verified state compare these continuations with shared noise and remaining original horizon:
1. FM30, perturbed observation (control).
2. Same FM30, corresponding clean observation at every replan.
3. Released mature teacher, clean observation at every replan.
4. Same mature teacher, perturbed observation at every replan.

If teacher identity/normalization differs, validate inputs and output action semantics before comparison. Optionally replace the released teacher with existing early EMA if E1 specifically identifies it as stronger; keep a same-teacher perturbed control. No teacher is presumed correct by virtue of being clean. Log paired success/rescue/harm, time to success, actual gripper events and motion; report aggregate and task-cluster uncertainty. Multiple branch states from one episode are correlated. For successful controls, measure how often the intervention destroys otherwise successful behavior.

For the subset with a verified clean rescue, inspect the first divergent actual decision: on the identical saved state and noise, compute clean and perturbed velocity at each *perturbed policy's own* Euler state using the existing `sample_with_path()` in `ecsd/flow.py`. Record per-step output residual in first five vs last five actions, and six continuous channels vs gripper. For a matched non-rescue/success subset, repeat the same analysis. If computation permits, perform one additional frozen diagnostic: swap only the clean-conditioned vector field into the perturbed sampler on the first chunk, then revert to original perturbed policy for the remainder. Compare to the original one-chunk control and full clean continuation. This tests whether a local correction is sufficient, not whether training with that supervision will work. No tuning mixture weights, denoising-step searches, or new losses. If this optional diagnostic is costly, E1 and E2 success counts take precedence.

**Important:** no expert action is known on off-demonstration physical states. Do not reuse a demonstration label from a different state or present the clean teacher's action as ground truth. Closed-loop completion, not agreement with teacher, establishes the usefulness of the intervention. State-dependent correction is possible even if the nominal cache averages are nearly identical.

### What is NOT requested in this round

No rerunning the completed 4096-row cache probe, full gradient calibration, large wrist-mask ablation, new data cache, training, new hyperparameter sweep or formal all-baseline evaluation. No model parameter changes or paper claims from counterfactual results. A wrist-mask check is only optional if the first experiment leaves a specific question about the scene-view shortcut; use both arms and label input-distribution shift. Do not make wrist removal the main task.

## 4. How the outcomes change the next decision

| Result pattern | Interpretation and next research decision |
|---|---|
| SD20 has a useful closed-loop advantage, SD30 loses it; early clean privilege verified | Timing is a credible development direction. Retain existing SD objective; consider an early-only schedule in a subsequent authorized training round. This is not a causal proof until matched branching/independent training runs. |
| FM30 fails under perturbed input but same FM30 clean rescues a substantial fraction; clean teacher also rescues where perturbed teacher fails | There is residual observation-specific competence to transfer. Prioritize coverage of real visited decision states and supervision of actually executed actions, not globally stronger alignment. Use E2 local field intervention to distinguish a generation-path issue from a physical-state coverage issue. Develop one coherent modification only after reviewing evidence. |
| Full clean rollout rescues but one-chunk intervention rarely does | Persistent perception/control error or later decision states matter; do not assume one flow query or early velocity matching is enough. |
| Both mature teacher views rescue, while FM30 clean and perturbed fail | Teacher capability, not specifically clean observation, is the plausible bottleneck. Reassess whether cross-observation SD is the right causal explanation; do not claim privilege from teacher strength alone. |
| Same-model clean rescue exists but mature teacher fails | Teacher selection/competence is a bottleneck; do not simply strengthen distillation. Check candidate early EMA clean vs perturbed. |
| Few clean rescues, and no early SD advantage | No evidence that remaining failures are primarily due to the observation signal we transfer. Do not spend another 30k on schedule/weight variants. Preserve the research question, reconsider the learning signal or narrow claim only if an independently meaningful capability is supported. |
| Intervals wide or replay/seed control invalid | Report unresolved; prioritize the one comparison whose outcome would change the decision. No interpreting a small inconclusive subset as decisive negative. |

Define a useful rescue in advance as a net positive clean-minus-perturbed difference that is practically relevant to the desired overall improvement, with consistent task distribution and no comparable harm in successful controls. As a planning reference, +1 pp on the full benchmark corresponds to about 100 successes out of 10030; the camera track contains 1599 cases, so a +1 pp overall gain from camera alone requires about +6.27 pp on that track. Do not turn the reference into an automatic gate or claim a small subset can resolve 1 pp. Also calculate the available rescue headroom per track from actual counts and uncertainty. A diagnostic success is not proof that learning can reproduce it.

## 5. Deliverables and paper timeline

Target this as a single short inference/simulation round (roughly one day of available cluster time, not a measured runtime promise). E1 primary matrix then E2 using stored trajectories; if resource-limited, prioritize FM30 clean/perturbed and FM20/SD20 paired evaluation, report completed scope and actual cost. Reuse existing environment, batching and workqueue; no new framework. Preserve raw logs/trajectories on the research server and commit a compact results report, manifests, scripts, success-count CSVs, paired estimates, protocol checks and decision recommendation. Pin code/checkpoint provenance; report missing files and any replay divergence.

Paper writing proceeds now: introduction, problem formulation (observation shifts vs physical-state changes), related work, matched strong FM setup, and failure-analysis figures are already possible. Distinguish contribution from diagnosis; the present continuous SD is not a successful method yet. Do not use real-robot evaluation as a substitute for a simulation gain or turn this into an analysis paper without an explicit research decision. The December 31 target requires convergence: reserve the remaining budget for one evidence-driven method development round and claim-matched confirmation only if supported, with separate training seeds and independent generalization evidence where feasible. No authorization for that training is given in this document.

**Decision:** retain the research idea and existing implementations; first establish how much of the strong policy's remaining failure is clean-view recoverable, where the corrective signal occurs, and whether the early distillation window produced useful closed-loop behavior. Only then choose the smallest justified next development investment.
