# AEFD at 10k steps: the 2×2 closed loop, first two arms

**Status:** the four arms of `docs/experiments/2026-12-02-aefd-final-method.md` §6.2 are trained
(10,000 steps each) and evaluated on LIBERO-Plus (10,030 instances) and plain LIBERO (2,000
episodes). §9 reports the complete 2×2 and the freeze × distillation interaction; **the interaction
is null and the expert freeze is neutral**, which changes what the method may claim — read §9 before
quoting §5.

## 1. Runs

All four arms: same initialisation (released `pi05_libero_jax2pt`), same `pairs_v1` cache (six
categories, 1,536 episodes), same 10,000-step budget, `batch=64`, `accum=1`, `lr 1e-5 → 1e-6`
cosine with 500 warmup steps, `clean_fm_prob 0.3`, `--online-aug-prob 0.6`, `--no-grad-checkpoint`,
`torch.compile` on, evaluation EMA 0.999, state prompt off (`discrete_state=false`).

| arm | expert | λ | job | node | wall | s/step | `fm_demo` @10k | `aefd` @10k |
|---|---|---|---|---|---|---|---|---|
| `frozen_fm` | frozen | 0 | `ecsd-frozenfm` 105703976 | 8×H800 | 70 min | 0.382 | **0.00352** | 0 |
| `aefd` (ours) | frozen | **0.288151** | `ecsd-aefd-final` 105707626 | 8×H800 | 88 min | 0.489 | 0.00752 | 0.01382 |
| `direct_vel` | trainable | 0.288151 | `ecsd-directvel` 105720118 | 8×H800 | 90 min | 0.501 | 0.00740 | 0.01382 |
| `full_fm` | trainable | 0 | `ecsd-fullfm-final` 105720126 | 8×H800 | 73 min | 0.412 | **0.00354** | 0 |

λ is calibrated, not assumed: `runs/calib_aefd/grad_share.json` measured
`‖∇_VLM L_AEFD‖ / ‖∇_VLM L_FM‖ = 3.470` over 50 steps at the initial weights, giving
λ = 1/r = 0.2882 for a 50% VLM gradient share (verified `weighted_grad_share = 0.5000`,
`gradient_scope = vlm_trainable_parameters_global_batch`, `clean_fm_prob 0.3`,
`online_aug_prob 0.6`, `teacher_mode frozen`, `distill_mode shared_output`). The 150-step probe in
the method doc estimated r₀ = 2.874 (λ ≈ 0.35) from the base checkpoint; the measured value
supersedes it. `runs/calib_direct_vel/grad_share.json` is identical except `freeze_expert: false`,
which is expected: a calibration run takes no optimiser step, so both measure the same init weights
and the VLM-scoped norms cannot depend on the expert's `requires_grad` flag.

Note the training-time trade: both distilling arms end with **2.1× the FM-only training loss**
(0.0074–0.0075 vs 0.0035). Half the VLM gradient norm goes to invariance, so the training objective
is not minimised the same way; only the closed loop can say whether that is the right trade.

## 2. Evaluation protocol

`python -m ecsd.eval.cluster all --bench both` on 8×A100: one policy server per card, 8 environment
processes per card, `--flow-steps 10 --replan-steps 5`, per-suite step budgets 220/280/300/520,
`task.language` prompts, `env.seed(7)` before every reset, runtime EGL binding, input contract read
from each checkpoint's `aefd.json`. Timeouts count as failures. LIBERO-Plus: 1,005 units × 10 =
**10,030 instances**; plain LIBERO: 200 units × 10 = **2,000 episodes**.

Every column is comparable: each `protocol.json` differs from the others only in the checkpoint path
and its `weights_bytes` / `weights_mtime_ns`; flow steps, replan interval, horizon, token length,
seeds, per-suite step budgets and the simulator stack are identical.

Wall time per arm: `libero_plus` 3 h 53 min, `libero` 14 min, plus ~15 min of load and phase change.

## 3. LIBERO-Plus

| track | AEFD 10k (ours) | Frozen-Expert FM 10k | old AEFD 30k ¹ | old FM 30k ¹ | pi0.5-LIBERO init ² |
|---|---|---|---|---|---|
| Background Textures | 93.9% | 94.4% | 93.7% | 93.9% | 96.3% |
| Camera Viewpoints | 90.5% | 87.9% | 91.9% | 91.1% | 71.6% |
| Language Instructions | 84.2% | 83.0% | 80.7% | 82.1% | 84.7% |
| Light Conditions | 96.5% | 96.0% | 95.3% | 95.2% | 96.6% |
| Objects Layout | 85.3% | 86.0% | 85.3% | 85.4% | 86.0% |
| Robot Initial States | 77.8% | 76.3% | 76.5% | 78.3% | 74.9% |
| Sensor Noise | 92.0% | 89.8% | 91.7% | 92.9% | 85.8% |
| **ALL** | **88.1%** | **87.0%** | **87.3%** | **87.9%** | **84.1%** |
| n | 10030 | 10030 | 10030 | 10030 | 10030 |

## 4. Plain LIBERO

| suite | AEFD 10k (ours) | Frozen-Expert FM 10k | old AEFD 30k ¹ | old FM 30k ¹ | pi0.5-LIBERO init ² |
|---|---|---|---|---|---|
| libero_10 | 92.8% | 91.2% | 91.6% | 93.8% | 92.0% |
| libero_goal | 97.8% | 94.8% | 97.8% | 97.8% | 98.0% |
| libero_object | 99.2% | 98.4% | 96.2% | 97.8% | 99.2% |
| libero_spatial | 98.6% | 97.0% | 97.8% | 98.8% | 99.0% |
| **ALL** | **97.1%** | **95.3%** | **95.9%** | **97.0%** | **97.0%** |
| n | 2000 | 2000 | 2000 | 2000 | 2000 |

¹ The 30k columns are the previous recipe (from-scratch `pi05_base` init, flat `lr 5e-5`,
`warmup 10000`, `clean_fm_prob 0.2`, gradient checkpointing on). They are reference points, **not**
a controlled comparison: initialisation, schedule and data contract all changed.
² The released LIBERO-finetuned pi0.5, i.e. the checkpoint every arm starts from.

## 5. Paired tests

The same unit (`from<k>_10`) is the same instances under the same seed in every arm, so differences
are paired per unit: 1,005 units for LIBERO-Plus, 200 for plain LIBERO, 20,000-draw bootstrap over
units.


**LIBERO-Plus**

| comparison | A | B | diff | 95% CI |
|---|---|---|---|---|
| AEFD 10k (ours) − Frozen-Expert FM 10k | 88.1% | 87.0% | **+1.07 pp** | [+0.36, +1.76] |
| AEFD 10k (ours) − pi0.5-LIBERO init ² | 88.1% | 84.1% | **+3.99 pp** | [+3.03, +4.97] |
| Frozen-Expert FM 10k − pi0.5-LIBERO init ² | 87.0% | 84.1% | **+2.92 pp** | [+1.96, +3.90] |

**plain LIBERO**

| comparison | A | B | diff | 95% CI |
|---|---|---|---|---|
| AEFD 10k (ours) − Frozen-Expert FM 10k | 97.1% | 95.3% | **+1.75 pp** | [+0.65, +2.80] |
| AEFD 10k (ours) − pi0.5-LIBERO init ² | 97.1% | 97.0% | **+0.05 pp** | [-1.00, +1.10] |
| Frozen-Expert FM 10k − pi0.5-LIBERO init ² | 95.3% | 97.0% | **-1.70 pp** | [-2.90, -0.50] |

## 6. Where the gain comes from (AEFD − Frozen-Expert FM, LIBERO-Plus)

| track | AEFD | Frozen-Expert FM | diff | 95% CI | timeouts A / F |
|---|---|---|---|---|---|
| Background Textures | 93.9% | 94.4% | -0.56 pp | [+0.35, +1.76] | 66 / 60 |
| Camera Viewpoints | 90.5% | 87.9% | +2.63 pp | [+0.37, +1.77] | 152 / 194 |
| Language Instructions | 84.2% | 83.0% | +1.17 pp | [+0.36, +1.77] | 243 / 261 |
| Light Conditions | 96.5% | 96.0% | +0.53 pp | [+0.37, +1.77] | 40 / 46 |
| Objects Layout | 85.3% | 86.0% | -0.72 pp | [+0.37, +1.77] | 224 / 213 |
| Robot Initial States | 77.8% | 76.3% | +1.48 pp | [+0.36, +1.77] | 344 / 367 |
| Sensor Noise | 92.0% | 89.8% | +2.19 pp | [+0.35, +1.76] | 128 / 163 |

The per-track paired test localises the whole effect: only **Camera Viewpoints** (+2.63 pp
[+1.19, +5.20]) and **Sensor Noise** (+2.19 pp [+0.55, +3.90]) separate the two arms, and both are
tracks the same-state pairing directly perturbs. The other five are indistinguishable (Background
−0.56 [−2.57, +1.39], Objects Layout −0.72 [−2.88, +0.66], Light +0.53 [−1.03, +2.14], Language
+1.17 [−1.22, +2.75], Robot Initial States +1.48 [−0.69, +3.58]). Timeouts drop on exactly those two
tracks as well (194 → 152 on camera, 163 → 128 on sensor noise, against 454 and 227 for the
initialisation). The aggregate +1.07 pp is a targeted gain, not a diffuse one — which is the
behaviour the method claims, and the reason tracks it never perturbs physically stay flat.

## 7. What this supports, and what it does not

Supports:

1. **The distillation term is worth something under a frozen expert.** +1.07 pp on LIBERO-Plus
   [+0.36, +1.76] and +1.75 pp on plain LIBERO [+0.65, +2.80], both excluding zero. The 30k
   two-expert design failed the same test (87.3% vs 87.9%, CI [−1.31, +0.09]); this one passes.
2. **Freezing the expert costs base-task performance, and distillation pays it back.** `frozen_fm`
   loses 1.70 pp on plain LIBERO [−2.90, −0.50] against the initialisation; `aefd` loses nothing
   (+0.05 pp [−1.00, +1.10]) while gaining +3.99 pp [+3.03, +4.97] on LIBERO-Plus.
3. **The budget is small.** 10,000 steps = 640,000 samples ≈ 8.3% of the 7.68 M official
   post-training budget (256 × 30k); 88 minutes on 8×H800, 4 h 20 min of closed loop per arm.

Does not support (yet):

1. **"The shared frozen expert is the active ingredient."** Decided in §9, against it: `direct_vel`
   matches `aefd` (−0.35 pp [−0.90, +0.18] on LIBERO-Plus), freezing on its own does nothing
   (+0.14 pp [−0.56, +0.84] against full-parameter FM), and the interaction term contains zero.
2. **Seed robustness.** One training seed per arm. The intervals above are over evaluation
   instances and measure evaluation noise only; they say nothing about variance across training
   runs. Three seeds of the core pair would cost ~4.5 h of 8×H800 at two jobs at a time.
3. **Language robustness.** `Language Instructions` is flat against the initialisation (84.2% vs
   84.7%) and only +1.17 pp [−1.22, +2.75] over the FM arm. No paraphrase bank existed when these
   four arms were trained, so `--paraphrase-prob` fell back to 0.0 and the language lever the method
   describes was never exercised in any arm. Do not read these numbers as language robustness.
   A bank now exists — `data/paraphrases_libero_v1.json`, built and reviewed 2026-12-03 by
   `tools/build_paraphrase_bank.py` — so the next round can turn the lever on; this round cannot
   claim it.
4. **Background robustness.** 93.9% vs 96.3% for the initialisation — the one track that drops by a
   non-trivial amount (−2.4 pp) and the one out of scope for a same-state method.

## 8. Reproduce

```bash
# training (per arm; the two distilling arms need their own calibration first)
bash scripts/train.sh calibrate aefd        # -> runs/calib_aefd/grad_share.json
bash scripts/train.sh aefd                  # also: frozen_fm, direct_vel, full_fm
# evaluation
bash scripts/cluster_eval.sh runs/aefd/final_ema runs/eval_aefd10k_ema
```

Evaluation needs a node where MuJoCo can open an EGL display. Measured 2026-12-03 on two `8*H800`
pods: the container receives one shared GPU and exposes `/dev/nvidia1` only (no `/dev/nvidia0`, no
`/dev/dri`), `eglQueryDevicesEXT` returns zero devices, and every shard dies at import with
`ImportError: Cannot initialize a EGL device display`; the same NFS glvnd prefix works on the
`8*A100` pack. Training is unaffected (no rendering). A failed sweep leaves lease files behind and
`workqueue.CLAIM_TTL_SECONDS` re-issues them, so the identical command resumes rather than restarts.


## 9. The complete 2×2 (all four arms, 2026-12-03 20:30)

`DirectVel` and `Full-Param FM` finished afterwards; the matrix is now closed.

| | LIBERO-Plus | plain LIBERO |
|---|---|---|
| **AEFD** (frozen expert + shared-expert distillation) | **88.1%** (8833/10030) | **97.1%** (1942/2000) |
| **Frozen-Expert FM** (frozen expert, FM only) | 87.0% (8726/10030) | 95.3% (1907/2000) |
| **DirectVel** (trainable expert + frozen-reference distillation) | **88.4%** (8868/10030) | 96.5% (1930/2000) |
| **Full-Param FM** (trainable expert, FM only) | 86.9% (8712/10030) | 95.5% (1910/2000) |
| released pi0.5-LIBERO (the initialisation) | 84.1% | 97.0% |

Paired per unit (1,005 units for LIBERO-Plus, 200 for plain LIBERO, 20,000-draw bootstrap):

| contrast | LIBERO-Plus | plain LIBERO |
|---|---|---|
| AEFD − Frozen-Expert FM | **+1.07 pp [+0.36, +1.76]** | **+1.75 pp [+0.65, +2.80]** |
| DirectVel − Full-Param FM | **+1.56 pp [+0.85, +2.28]** | +1.00 pp [−0.20, +2.20] |
| Frozen-Expert FM − Full-Param FM (freezing alone) | +0.14 pp [−0.56, +0.84] | −0.15 pp [−1.35, +1.15] |
| AEFD − DirectVel (which distillation) | −0.35 pp [−0.90, +0.18] | +0.60 pp [−0.40, +1.60] |
| **interaction (AEFD − FrozenFM) − (DirectVel − FullFM)** | **−0.49 pp [−1.37, +0.40]** | **+0.75 pp [−0.70, +2.20]** |

### What the closed loop says, including the part that is inconvenient

1. **Distillation is the active ingredient, and it replicates.** Adding the term to a frozen-expert
   arm is +1.07 pp [+0.36, +1.76]; adding it to a trainable-expert arm is +1.56 pp [+0.85, +2.28].
   Both exclude zero, on the same 10,030 instances, so the effect is not a property of one arm.
2. **Freezing the expert is not.** Frozen-Expert FM against Full-Param FM is +0.14 pp
   [−0.56, +0.84] on LIBERO-Plus and −0.15 pp [−1.35, +1.15] on plain LIBERO: no effect either way.
   Freezing the expert remains a defensible *simplification* — half the trainable parameters, one
   fewer model to keep consistent, and no measurable cost — but it is not what produces the gain.
3. **There is no freeze × distillation synergy in these numbers.** The interaction term is
   −0.49 pp [−1.37, +0.40] and +0.75 pp [−0.70, +2.20]; both intervals contain zero. AEFD and
   DirectVel are statistically indistinguishable on both benchmarks (−0.35 pp [−0.90, +0.18] and
   +0.60 pp [−0.40, +1.60]), with DirectVel ahead by a non-significant 0.3 pp on LIBERO-Plus.
4. **What still separates distillation from plain fine-tuning is base-task retention.** Both FM-only
   arms sit ~1.5 pp below the initialisation on plain LIBERO (95.3% and 95.5% against 97.0%), and
   both distilling arms sit at or above it (97.1% and 96.5%). So the claim the data support is
   "distillation against a frozen reference preserves base-task performance while improving
   robustness", not "the shared frozen expert is the active ingredient".

### Consequence for the method document

§2 of `2026-12-02-aefd-final-method.md` argues the shared expert should be both the functional
evaluator and the deployed generator, and §7 says the advantage over `DirectVel` is unestablished.
It is now established in the direction that costs the argument: **freezing the expert is neutral**.
The honest options are (a) keep AEFD as the recommended recipe for its cost profile — same accuracy,
half the trainable parameters, the evaluator is exactly the deployed expert so it cannot drift — and
report the null on freezing; or (b) drop the freeze and use `DirectVel`, which is the simpler code
path and is 0.3 pp ahead on the headline benchmark. Either way the loss is "output distillation with
a frozen reference", which the method document itself already concedes is what the MSE computes.

## 10. Open follow-ups

- **Seeds.** Every number here is one training seed; the paired intervals above are over evaluation
  instances, so they bound evaluation noise only. Two more seeds of `aefd` and `direct_vel` is the
  cheapest way to keep the nulls honest.
- **Language.** `data/paraphrases_libero_v1.json` was built after these arms trained, so all four ran
  with `paraphrase_prob = 0.0`. The next round exercises it.
- **Initialisation.** Whether the method also works from `pi05_base` is analysed in
  [2026-12-03-base-init-analysis.md](2026-12-03-base-init-analysis.md): the teacher is built from
  `--init`, so from-base needs a decoupled reference before the question can even be asked.
