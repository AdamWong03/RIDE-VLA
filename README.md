# RIDE-VLA

**Evidence-Coupled Self-Distillation (ECSD) for robust Vision-Language-Action models.**

> **Status (2026-10-21): research prototype / integration candidate.** CPU unit tests have passed for the isolated ECSD and perturbation components. The code has **not** been validated on the exact private StarVLA fork, real LIBERO batches, distributed training, or closed-loop rollout results. Do not treat it as an experimentally validated method.

RIDE-VLA is being developed on top of [StarVLA](https://github.com/starVLA/starVLA). It retains Qwen VLM and the GR00T flow-matching action expert, introduces Visual-Action Memory by combining VLM action queries with spatially ordered visual tokens, and applies self-distillation to *the actual action expert's cross-attention responses*. The EMA teacher receives a clean demonstration view; the student receives a task-preserving perturbed view. Both evaluate at identical noisy action and flow time. Only the student is used at inference.

## Core mechanism

```text
Demonstration: RGB views, language, state, action chunk
    |                                  |
    +-> Clean view -> EMA Policy ------+-------> Teacher cross-attention evidence
    |                                  |                    |
    +-> Perturbed view -> Student Policy +--> Student evidence (distilled)
                                          +--> Flow-matching action supervision
```

- Visual-Action Memory: original 32 action-query tokens + a configurable visual-token budget (96 by default).
- No separate Evidence Network: reuse existing cross-attention in GR00T DiT.
- Self-distillation: two late cross-attention responses (configurable), stop-gradient teacher.
- Teacher: complete EMA policy (VLM and action head), frozen, no teacher-side optimizer loss.
- Paired data: sampled photometric/sensor perturbations and **verified** semantic-preserving paraphrases; original state/actions unchanged.
- No claim of automatic task preservation for geometric changes or unverified language substitutions.

## Repository organization

```text
starVLA/model/framework/
    intent_vla.py                # RIDE-VLA / ECSD training and inference integration
    ecsd_core.py                # memory construction, DiT evidence capture, shared-flow supervision
    ride_perturbation.py        # task-preserving paired perturbation sampler
RIDE_VLA/
    config/                    # merge-only example config snippets
    data/                      # verified paraphrase preparation tool
    tests/                     # unit tests and trainer static checker
docs/                          # integration and validation notes
tools/                         # locally build a full StarVLA-derived project; publish safely
```

**This distributed package contains the RIDE-VLA overlay, not the complete upstream StarVLA codebase, training scripts or third-party weights.** Its paths deliberately match the StarVLA project organization. To form a complete independent working repository from your own checked-out StarVLA fork, see the next section.

## Create a complete independent repository from local StarVLA

Copy this repository package to the training server, then run:

```bash
python tools/build_from_local_starvla.py \
  --source /home/wyd/starVLA \
  --destination /home/wyd/RIDE-VLA
cd /home/wyd/RIDE-VLA
```

The builder copies *Git-tracked* StarVLA files and user-local RIDE_VLA train/eval shell scripts (if present), excludes Git metadata and common machine-specific data/secrets, then overlays ECSD source. The original directory remains untouched. Your local framework/action-head APIs may differ from the version reviewed for the prototype, so make a real-batch integration test before training.

**Review files before publishing.** Scripts may contain personal mount paths, configuration defaults, and credentials. Do not add training datasets, large weights, checkpoints, tokens, `.env` files or unreviewed paraphrase banks.

To create a fresh **private** GitHub repository after authenticating securely with the GitHub CLI:

```bash
gh auth login --web
git init -b main
git add .
git status --short
git diff --cached --check
git commit -m "Initial RIDE-VLA ECSD research prototype"
gh repo create RIDE-VLA --private --source=. --remote=origin --push
```

Never put account passwords or PATs in a Git URL or repository file. If a GitHub connection is authorized in ChatGPT, publishing may be done through that authorization instead.

## Configuration and train/eval

`RIDE_VLA/config/ecsd_v1.yaml` and `ride_perturbation_v1.yaml` are **partial** YAML blocks, not complete training configs. Merge their `framework` subkeys into your own checked training YAML. Use a fresh run ID; don't confuse prior `LIBERO_full` and `LIBERO_full_new` runs. Reuse your existing `RIDE_VLA/train/` and `RIDE_VLA/eval/` scripts only after checking their machine-specific paths and trainer behavior.

- Loss backpropagation must use `out["loss"]`, not detached logging terms.
- EMA must run exactly once after each successful optimizer step (not each gradient-accumulation microbatch).
- This prototype does **not** implement a safe partitioned-parameter EMA for DeepSpeed ZeRO-3.
- The student and teacher must evaluate the same noisy action, flow time, robot state and demonstration action chunk.
- The public GR00T DiT structure was checked, **not** the pinned private fork. Failure to find its cross-attention triggers a runtime error instead of silently skipping distillation.

## Tests

```bash
python -m pytest -q RIDE_VLA/tests/test_ecsd_core.py RIDE_VLA/tests/test_ride_perturbation.py
python -m compileall -q starVLA/model/framework/intent_vla.py starVLA/model/framework/ecsd_core.py
python RIDE_VLA/tests/check_ecsd_trainer.py starVLA/training/train_starvla.py
```

The trainer checker is a conservative static check; it does not replace a real forward/backward, optimizer/EMA, checkpoint reload, and inference smoke test.

## Upstream and licensing

StarVLA is an MIT-licensed open-source platform. Retain its original notices and LICENSE when creating a complete derived repository. This prototype includes derivative framework code and retains upstream copyright headers. See [NOTICE](NOTICE.md).
