# Should the method be trained from `pi05_base`? — analysis, not yet an experiment

**Status:** decision note, 2026-12-03. No training was launched for this question. It records why
the answer is "not in the current framing", what would have to change for the answer to flip, and
the cheapest probe that would settle it before eight GPU-hours are spent.

## 1. The question, and why it comes up

After `2026-12-03-aefd-10k-closed-loop.md` §9 measured that **freezing the expert is neutral**
(±0.15 pp, both intervals containing zero), two consequences follow:

- the freeze is no longer load-bearing, so nothing in the method requires the initialisation to be a
  converged specialist;
- `direct_vel` (trainable expert + frozen-reference distillation) is therefore available from *any*
  initialisation, including `pi05_base_jax2pt`, which would let the paper claim the method is not
  just post-training of an already-specialised policy.

That is a real claim, and it is the only reason to train from base. It is not a reason to switch the
current matrix's initialisation: the four arms in §9 are internally consistent, and swapping the
init invalidates all four numbers at once.

## 2. The blocker is the teacher, not the freeze

The distillation target does not come from the student. `ecsd/train.py` builds it from `--init`:

```python
reference_net = VelocityNet(build_model(config, args.init, device)) \
                  .requires_grad_(False).eval()          # L841-842
...
reference_out = reference_net(inputs.observation(batch, image_key=CLEAN, device=device), x_t, time)
```

so the target is `v_T = D_ref(E_ref(o_clean, l_canonical), x_t, t)`. With `--init=pi05_libero` the
teacher is a converged LIBERO specialist and the target is a competent action. With
`--init=pi05_base` the teacher is a *general* policy that cannot do these tasks, so the target is not
a competent action, and `mean₇(v_S − sg(v_T))²` pulls the student toward it. The failure mode is not
"the term does nothing", it is "the term actively teaches the wrong function".

This is the same mechanism the 30k from-base runs already ran into, from the other side: with an
*EMA* teacher the problem was drift (`2026-12-02-aefd-diagnosis-and-improvement-plan.md` §12.2:
96.4% of the step-30k AEFD loss was student-vs-teacher lag on identical clean images, and the term
degraded clean `FM_7` by +19.1%). A frozen-but-incompetent teacher trades drift for bias; both are
"the target is not the thing you want to match".

There is a second, independent cost: budget. The from-base arms in that document needed 30,000 steps
(1.92 M samples) to reach 87.9% on LIBERO-Plus with FM only, against 10,000 (640 k) for the
post-training arms. A 10k from-base run would be undertrained by the earlier runs' own evidence, and
a comparison against undertrained arms says nothing about the method.

## 3. Three self-consistent ways to train from base

| | teacher | student expert | code change | what the paper would claim |
|---|---|---|---|---|
| **A. Decoupled teacher** | frozen `pi05_libero` | trainable, init from `pi05_base` | `--reference PATH` (build the reference from a path separate from `--init`, ~10 lines) + recalibrate λ at the base init | "distil a mature policy's action function into a student that starts from a general checkpoint" |
| **B. Self-SG** | the student's own clean-view decode (stop-grad) | trainable | replace the target construction (`v_T` from `v_S` on `o_clean`), recalibrate | "consistency regularisation", not knowledge reuse; the diagnosis document's arm C measured this shape of teacher as the weakest of the ones tried |
| **C. Two-stage from base** | a snapshot of the student taken when the term is switched on | trainable | stage the schedule (FM-only convergence, then distillation with cosine LR and a fast EMA), which §12.7 of the diagnosis document already recommends for exactly this ablation | "the term survives being turned on mid-training", a scheduling claim rather than an initialisation claim |

**Option A is the only one that is both new and cheap.** B is a different (weaker) method. C answers
a scheduling question nobody asked and needs the most tuning.

## 4. The probe, measured (2026-12-05)

`tools/probe_teacher_gap.py`, one 1×A100 job (`ecsd-teacher-probe`), 8 batches × 8 rows of
`pairs_v1`, one shared `(ε, t)` draw per batch, 7 physical channels, error against the
demonstration velocity `u_t = ε − a`:

| candidate teacher | clean-view `mse7(v_T − u_t)` | perturbed-view `mse7(v_T − u_t)` |
|---|---|---|
| `pi05_libero_jax2pt` (the mature policy) | **0.0454** | 0.0641 |
| `pi05_base_jax2pt` (the general checkpoint) | **0.3386** | 0.3363 |
| two teachers, clean view, against each other | 0.3249 | — |

Read against the scale of the training losses: `L_FM` at the end of a 10k arm is **0.0035–0.0075**
and `L_AEFD` is **0.0138**. `pi05_libero`'s own decode error (0.0454)
is the same order as the distillation term it supervises, which is what a usable target looks like.
`pi05_base`'s decode error (0.3386) is **~50× the FM loss** and **~25×
the distillation term the student would be optimising**: distilling toward it would not be a weak
signal, it would be the dominant term pulling toward a wrong function. The two teachers are
0.3249 apart, i.e. 7.2× the mature
teacher's own error.

So the framing question is settled quantitatively, not by argument: **`--init` cannot serve as the
teacher when the init is `pi05_base`**. From-base training needs a decoupled teacher (option A) or
self-SG (option B); no amount of extra steps fixes a target that is off by two orders of magnitude
relative to the loss it feeds.

Reproduce: `bash sh/ecsd_teacher_probe.sh` (1 card, minutes) → `runs/teacher_probe/probe.json`.

## 5. Cost, if it is run anyway (option A)

| item | 30k steps, 8×H800 | notes |
|---|---|---|
| `calibrate` for the base init | ~10 min | `r₀` changes with the init: the base expert is not converged, so the 7-channel term is relatively larger; the measured λ for the mature init (0.2882) does not transfer |
| arm `full_fm` @ base | 3.1 h | 0.37 s/step measured on H800 with the expert frozen; ~0.41 with it trainable |
| arm `direct_vel` @ base (teacher = `pi05_libero`) | 4.1 h | 0.49 s/step |
| evaluation, 2 arms | 4.3 h each, 2 concurrent | LIBERO-Plus 3 h 53 m + plain LIBERO 14 m per arm, 8×A100 |

Two arms at a time on H800 is ~4.5 h of training, then ~4.5 h of evaluation: about one day of the
two-8-GPU-slot budget this project has been running in.

## 6. Recommendation

**Do not train from base now, and not with `--init` as the teacher ever.** The claim it buys is narrower than it looks — same benchmark, same
same-state data, one different initialisation — and the cheapest honest version of it (option A)
still needs a code change, a recalibration and a full second matrix with its own evaluation before it
can be compared with §9's numbers.

Order of work, by value per GPU-hour:

1. **Seeds.** `aefd` and `direct_vel`, two more each: four jobs, ~3 h wall at two concurrent, and the
   only thing that turns "no measured difference" into "no difference": the current intervals are
   ±0.9 pp (Plus) / ±1.0 pp (base) on a single seed, which is wider than the 0.35 pp that separates
   the two distilling arms.
2. **Turn on the language lever.** `data/paraphrases_libero_v1.json` now exists and
   `cluster_train.sh` defaults `ECSD_PARAPHRASES` to it, so the next round runs at
   `--paraphrase-prob 0.5`. Every arm so far ran with the paraphrase term at 0.0, so `Language
   Instructions` (84.2% against 84.7% for the init) is currently untested by design, not measured.
3. **Only then**, if the paper needs the generality claim, build option A and run its two arms.

What would change the recommendation: a reviewer or a target venue that requires a from-base
ablation, or a result in step 1 that makes the post-training matrix look init-specific (it would
have to be an effect that only exists because `pi05_libero` is already good at these tasks, which the
Camera-Viewpoints gain of +18.9 pp over the init argues against).

## 7. What is settled regardless

- The frozen expert is not the source of the gain (§9: freezing alone +0.14 pp [−0.56, +0.84]).
- Output distillation through the deployed action generator is: +1.07 pp under a frozen expert,
  +1.56 pp under a trainable one, both excluding zero on 10,030 instances.
- Base-task retention is where distillation separates from plain fine-tuning: both FM-only arms sit
  ~1.5 pp below the initialisation, both distilling arms at or above it.
- None of that depends on the initialisation being `pi05_libero`, which is exactly why the from-base
  question is worth asking *later* rather than now.
