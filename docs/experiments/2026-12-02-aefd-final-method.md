# AEFD Final: Reusing Manipulation Knowledge

**Status:** fixed method proposal, not yet implemented or validated by closed-loop experiments.

**Proposed paper title:** Reusing Manipulation Knowledge: Action-Expert Functional Distillation for Robust Vision-Language-Action Models

## 1. Research motivation

For a mature VLA, observation shifts do not necessarily change the physical manipulation problem. Robust perception should enable the reuse of existing manipulation capabilities under observation shifts, rather than require the policy to relearn manipulation.

The original AEFD uses a teacher action expert to evaluate functional equivalence, but deploys a separately trained student expert. Functional equivalence under one expert does not necessarily transfer to the other. The latest completed experiment and diagnosis (2026-12-02) motivate removing this separation:

- Paired FM raises LIBERO-Plus from 84.1% (released pi0.5 LIBERO) to 87.9%; original AEFD obtains 87.3%.
- Original AEFD reduces sampled-action invariance MSE by approximately 21x, but does not improve closed-loop success over FM.
- The same-clean-input model discrepancy MSE is 10.4x the pure observation-perturbation discrepancy MSE.
- Cross-expert discrepancy is 34.5% larger in AEFD than in FM.

These measurements motivate the design but do not establish the cause of all performance regressions.

## 2. Final method

Initialize from the released, LIBERO-finetuned pi0.5 checkpoint. Write the mature policy as

$$\pi_0 = D_0 \circ E_0.$$

Freeze the mature action expert $D_0$ and the reference observation encoder $E_0$. Train the student encoder $E_\theta$:

$$\pi_\theta = D_0 \circ E_\theta.$$

The shared expert is both the functional evaluator during training and the action generator at deployment. It includes the action expert transformer, action input/output projections and time-conditioning modules. The student VLM, including vision encoder and native prefix K/V projections, remains trainable.

### 2.1 Action-equivalent observation pairing

For a recorded physical state, pair its clean observation and canonical instruction $(o_c,l_c)$ with a perturbed observation and semantically equivalent instruction $(o_p,l_p)$. Both have the same physical state and expert action chunk $A$.

Use the existing six-category offline cache (camera, lighting, background, sensor, appearance, combined), supplemented with online observation augmentation and verified semantic paraphrases. Preserve task-relevant information. No new physical-state trajectories or PE-SD transport.

### 2.2 Shared action-expert functional distillation

Use the native per-layer prefix K/V caches that the action expert actually consumes:

$$C_T=E_0(o_c,l_c),\qquad C_S=E_\theta(o_p,l_p).$$

For expert action chunk $A$ and a shared draw of noise $\epsilon$ and flow time $t$,

$$x_t=(1-t)A+t\epsilon,\qquad u_t=\epsilon-A.$$

The same frozen action-generation mechanism decodes both conditions:

$$v_T=D_0(C_T,x_t,t),\qquad v_S=D_0(C_S,x_t,t).$$

The functional distillation objective (seven real robot control channels, full horizon $H$) is

$$\mathcal L_{\mathrm{AEFD}}=\mathbb E_{\mathrm{pert}}\left[\frac{1}{7H}\|P_7(v_S)-\operatorname{sg}(P_7(v_T))\|_F^2\right].$$

Use the student's native K/V projections, not a reconstruction of its hidden states through the teacher's projections. No hidden-state or K/V matching loss. No separate cross-expert decode is necessary.

### 2.3 Joint correctness and functional supervision

Keep native 32-channel flow matching on every student sample, including clean and perturbed observations:

$$\mathcal L_{\mathrm{FM}}=\mathbb E\left[\frac{1}{32H}\|v_S-u_t\|_F^2\right].$$

The final objective has exactly two terms:

$$\boxed{\mathcal L=\mathcal L_{\mathrm{FM}}+\lambda\mathcal L_{\mathrm{AEFD}}.}$$

FM preserves action correctness; functional distillation teaches the student to use the mature action generator under altered observation conditions. Both losses optimize the same deployed student VLM through the same action-generation path. The expert is frozen, but gradients must pass through it to student prefix computations.

This is inspired by PhysWord's joint supervision of shared attributes and concrete physical behavior, not its word tokens or architecture.

### 2.4 Inference

Deploy the student VLM and the same frozen expert. Standard pi0.5 architecture, no additional parameters, sensors, or inference steps. Reference VLM is training-only.

## 3. Differences from original AEFD

| Design | Original AEFD | Final AEFD |
|---|---|---|
| Goal | Functional invariance | Reuse manipulation knowledge under observation shifts |
| Initialization | pi05_base | pi05_libero |
| Reference | EMA teacher | Frozen reference |
| Interface | Per-layer hidden states | Native per-layer K/V |
| Projection | Teacher reprojects student states | Student native K/V |
| Evaluator | Teacher expert | Shared frozen expert |
| Deployment | Separately trained student expert | Same shared expert |
| Student expert | Trainable | Frozen |
| FM and SD paths | Separate | Unified |
| Inference overhead | None | None |

## 4. Fixed training recipe

| Setting | Value |
|---|---|
| Initialization | Released pi05_libero_jax2pt |
| Reference VLM | Frozen |
| Student VLM | Full training, including vision encoder and native K/V |
| Action expert | Fully frozen, including action input/output projections and time-conditioning |
| Training steps | 10,000 |
| Global batch | 64 |
| Peak LR | 1e-5 |
| Minimum LR | 1e-6 |
| Warmup | 500 steps |
| Schedule | Cosine decay |
| Optimizer | FP32 master AdamW |
| Clean samples | 30% |
| Perturbed samples | 70% |
| FM | All samples, 32 channels |
| AEFD | Perturbed samples, 7 channels |
| Initial SD gradient share | 20% |
| Lambda | Calibrate once on trainable VLM parameters, then fix |
| Evaluation EMA | 0.999, student only; not the distillation reference |
| Action horizon | 10 |
| Flow steps | 10 |
| Replan interval | 5 |
| State prompt | Off, consistent with pi05_libero |

Let $r=\|\nabla_\theta \mathcal L_{\mathrm{AEFD}}\|/\|\nabla_\theta \mathcal L_{\mathrm{FM}}\|$; set $\lambda=0.2/(0.8r)$ using the initial gradient calibration. The share is defined relative to the sum of gradient norms, not the norm of their vector sum. No dynamic gradient balancing, timestep weights, channel weights, or extra auxiliary losses.

Data: retain the existing six offline observation perturbations. Supplement with online observation augmentation and verified instruction paraphrases that preserve objects, spatial relations, direction and order. Do not use LIBERO-Plus test instructions or instances for training. Preserve the canonical clean reference. Robot Initial States and Objects Layout remain in the full evaluation but are not claimed to be explicitly solved by this same-state method.

## 5. Implementation specification (plan only)

- `ecsd/train.py`: freeze action expert and reference, remove distillation EMA updates, keep separate student evaluation EMA, use student velocity for both losses.
- `ecsd/flow.py`: use native model computation; no cross-model prefix K/V reconstruction for the final method.
- `ecsd/data/pairset.py`: add verified language paraphrases.
- `ecsd/model.py`: integrate online observation augmentation.
- `scripts/train.sh`: fixed final training settings.

Illustrative training step (not a code change):

```python
x_t, u_t = flow_terms(actions, noise, time)

with torch.no_grad():
    v_teacher = reference_policy(obs_clean, x_t, time)

# Expert parameters are frozen, but this forward must retain gradients.
v_student = student_policy(obs_student, x_t, time)
loss_fm = (v_student - u_t).square().mean()
row_sd = (v_student[..., :7] - v_teacher[..., :7]).square().mean(dim=(1, 2))
loss_aefd = (row_sd * perturbed_mask).sum() / perturbed_mask.sum().clamp_min(1)
loss = loss_fm + weight * loss_aefd
loss.backward()
optimizer.step()
```

The reference and student use identical fixed expert weights, either shared or stored as identical frozen copies. Normalize the distillation term over valid perturbed samples; use correct global normalization in distributed training.

## 6. Final experiments

Only three new full training arms, with the same mature initialization, training data, augmentations and budget:

| Arm | VLM | Action expert | Objective |
|---|---|---|---|
| Frozen-Expert FM | Train | Freeze | FM |
| DirectVel | Train | Train | FM + direct output distillation from frozen reference |
| AEFD (ours) | Train | Freeze | FM + shared-expert functional distillation |

Frozen-Expert FM tests the incremental value of distillation. DirectVel is the natural end-to-end distillation comparator. These three arms do not isolate the effect of freezing versus full-parameter FM. Historical paired FM and original AEFD are reported as historical experiments, not matched Stage-2 controls.

External baselines: released pi0.5 LIBERO, OpenVLA-OFT, Cross-View Action Consistency; disclose protocol and input differences rather than claim a direct ranking where settings differ.

Evaluate full LIBERO (2,000 episodes) and LIBERO-Plus (10,030 instances) using the existing corrected protocol. Report all perturbation tracks and base-task retention. Closed-loop success is the primary outcome; functional invariance is a diagnostic, not a replacement for task performance.

## 7. Research claim and limitations

The central hypothesis is that fixing mature manipulation computation as the shared functional reference allows targeted distillation to learn robust perception more effectively than end-to-end adaptation.

The loss is mathematically equivalent to output distillation with a shared frozen action expert; do not claim that the MSE itself or the eliminated cross-expert decode is novel. Freezing the expert may limit adaptation, and the method's advantage over direct distillation is not yet established. The 10k-step budget, learning rate and gradient share are fixed research choices, not empirically established optima. No new full closed-loop result is claimed.

## References within this repository

- [Original AEFD](../ECSD.md)
- [2026-12-02 full experiment](2026-12-02-aefd-vs-paired-fm-8xa100.md)
- [2026-12-02 diagnosis](2026-12-02-aefd-diagnosis-and-improvement-plan.md)
