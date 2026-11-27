# Historical measurements before AEFD

Preserved from `aefd` commit `62618b1`; raw logs are not included here. These are
separate experiments with different objectives and input/evaluation interfaces.
They do not establish the effectiveness of AEFD or validate its evaluation client.

## 1. Same-state re-render fidelity and cost

MAE change of the frame under a same-state re-render at 224 px (mild settings). The 256²
numbers measured next to the renderer code are in `ecsd/data/render.py`; these are the 224²
ones the training pipeline renders.

| perturbation | MAE |
|---|---|
| camera (mild) | 7.8–15.5 |
| lighting (mild) | 8.2–11.3 |
| background (mild) | 19–32 |

One extra render at 224 px costs 2.1 ms (2.5 ms for both cameras at 256²), against a
0.77 s training step.

## 2. Renderer symmetry is mandatory

A re-render at the ORIGINAL camera pose differs from the recorded LeRobot frame by
MAE 3.34–4.22, i.e. 30–50% of a mild camera perturbation. Both branches of a pair must
therefore go through the same renderer.

## 3. State alignment

`frame t <-> states[t]` with offset 0 is verified on one task (5/5 frames; residual
2.57–2.90 is the video re-encode). The other three suites and the wrist camera are
unverified.

## 4. Frame orientation

LeRobot frames are the 180-degree-rotated renders. Any re-render must go through the same
`[::-1, ::-1]` + resize-with-pad preprocessing, or the pair carries a spurious rotation
difference.

## 5. Prior result: velocity-field distillation (the objective AEFD replaces)

Three historical arms, on the historical LIBERO-plus evaluation protocol:

| arm | LIBERO-plus | standard LIBERO |
|---|---|---|
| perturbed-SFT control | 84.66% | 97.50% |
| clean -> perturbed velocity-field distillation | 84.69% (p = 0.95) | 97.55% |
| + generated physical-state data | 84.41% | 97.75% |

Standard LIBERO: paired McNemar p = 1.000, 27 vs 26 discordant episodes. None of the three
arms separates from the control.

These are the historical `paired_flow_sd` arms: the 84.66%/84.69% comparison
changed a clean-to-perturbed flow-velocity consistency loss. It did **not** train on
filtered teacher-sampled action chunks. The 10-step sampler and 43% acceptance below
belong to a separate offline distribution audit, and cannot explain this null result.
These figures were inherited from prior records, not re-evaluated with the AEFD client.

## 6. Reported camera signal

The two arms trained with paired camera re-renders sit above their baselines on the Camera
Viewpoints track: +2.75 pt, p = 0.079; +1.7 pt, p = 0.29. Same direction twice, neither
significant.

---


## 7. Separate teacher-action sampling audit

the pi0.5 checkpoint on disk at the time as the teacher, 64 states drawn from the dataset it was
trained on, 8 noise seeds each, horizon 8, 10 Euler steps. Final report:
the archived Gate-B measurement.

| | teacher | `a* + eps` control | iid reference |
|---|---|---|---|
| accepted by the filter | 43.0% | 99.8% | |
| diversity before -> after | 0.222 -> 0.137 | 0.191 -> 0.190 | |
| states with >= 2 accepted | 32/64 | 63/64 | |
| **jerk gain** | **10.56** | **19.63** | 20.0 |

Paired over 32 states: mean(control - teacher) = +17.6, one-sided sign-flip permutation
**p = 5e-05**, which is the resolution of 20000 permutations -- every pair went the same way.
**Continue.**

The statistic is the one that survives magnitude matching: the control is iid Gaussian with the
teacher's own across-seed sigma (~0.025 per channel), so by construction it has the same spread and
cannot be separated by level variance or diversity. What it cannot have is temporal coherence, and
that is where the teacher is far from iid -- its across-seed variation is *smoother* than independent
noise of the same size (10.6 against 20), which is what a conditional action distribution with real
structure looks like.

### The calibration was measuring a different random variable

`check_demo_compat` decides a chunk by its **worst** step, but the threshold was read off the
distribution of *single* step distances at the 0.95 quantile. Those are different random variables: a
0.95 per-step bound applied to a max over 8 steps admits roughly `rate**8` of chunks, so a
0.95-quantile threshold accepted only 16.8% of the teacher's chunks. With the population measured the
way the check is applied -- `max` over 8-step windows, then the 0.95 quantile -- the threshold is
0.520 instead of 0.339, acceptance is 43%, paired states 32 instead of 13, and the p-value improves by
an order of magnitude. The teacher's numbers (jerk gain 10.56, diversity 0.222) do not move: only how
much of them survives the filter does.

### Why the gripper left the range check

With the gripper range-checked *every* out-of-range rejection was the gripper (233 of 512 teacher
samples; the six continuous channels 0 of 512). Its demonstration sits on the controller's own bound,
so the teacher's excursions land one step past it, and `OSC_POSE` clips them to +-1 -- the same
checkpoint scores 20/20 through that clip. The gripper keeps the phase check, which is the check whose
semantics it has.

### Two silent defects the audit had

* `DatasetSpace` was written for a `{0=closed, 1=open}` gripper and flipped it, so a legal closed
  command un-normalised to +3 and *every* teacher sample failed the range check at rate 0.0. Gate B's
  stop rule then fires with zero paired states -- a false negative manufactured by the audit tool.
* The control perturbed all seven channels. The demonstration's gripper sits on the bound, so matched
  noise there is out of range by construction: the control was rejected 100%, nothing was paired, and
  the test was unpowered.


The 43% acceptance is a sample count, not a gradient-norm measurement. It cannot
be multiplied by a row fraction and loss coefficient to infer a gradient share.
The obsolete sampler audit/filter implementation was removed from the active tree;
its source remains at commit `62618b1` (`ecsd/audit.py`, `ecsd/filters.py`).
