# OPSD for VLAs: on-policy self-distillation with a privileged reference

Code: `opsd/`, `scripts/opsd/`, `tests/opsd/`. Built on openpi (PyTorch pi0.5, pinned commit `215abfb`), which is a pinned git submodule.

## 1. Idea

The policy's own simulator rollouts play the role a world model would play: they expand a
few demonstrations into many trajectories, with real physics, over exactly the states the
policy visits. Self-distillation then turns those rollouts into dense supervision, the way
OPSD (arXiv 2601.18734) does for LLMs: one model is both the student and the teacher, the
teacher sees privileged information the student does not, and the teacher supervises the
student on the student's *own* samples, failures included. The comparison that matters is
reinforcement learning (piRL, arXiv 2510.25889) on the same interactions: RL gets one bit per
episode, OPSD gets a target at every query.

What the teacher sees: **a frame from a successful trajectory of the same task**, chosen
where that trajectory was `offset` env steps after the point that best matches the student's
current robot state (`opsd/reference.py`). Priority: a successful sibling from the same start
(the policy's own solution to exactly this problem), then a success from another start, then a
demonstration.

Why a frame and not text: ROAD-VLA (arXiv 2606.25800, §4.2.1, Table 2) gave a VLA's teacher
text references (retrieved actions, simulator spatial descriptions, plans) and got 4.68%-75.8%
against PPO's 87.2%. Its two diagnoses are that VLA fine-tuning erodes in-context use of text
and that text is far from continuous control. Here the reference is visual and the channel is
*trained*: Stage 0 fits it on hindsight frames from the demonstrations themselves (their own
future), with dropout, as pi-Distill (arXiv 2602.04942) trains the privileged teacher jointly.

Where it goes: pi0.5 already has a third image slot, `right_wrist_0_rgb`, that LIBERO fills
with a masked zero image. The reference goes there; the student keeps the mask off, the
teacher turns it on. No new parameters, and a trained student is an ordinary `pi05_libero`
checkpoint that openpi's own server and client run unchanged.

## 2. Algorithm

Stage 0 (shared by every arm). `pi05_base` -> few-shot SFT on `PER_TASK` demonstrations per
task (default 1 -> 40 trajectories, piRL's pi0.5 budget), FM loss, reference slot on with
probability 1 - `ref_dropout` (0.5) showing the demo's frame 10-30 steps ahead. Norm stats
are computed on those demonstrations only.

Round r = 1..R:

1. **Collect** (`opsd.collect`). For each task and initial state (default the first 10 of
   LIBERO's 50 per task, `TRAIN_INIT_IDS`), G = 8 rollouts of the
   current policy from the same start (GRPO's group). Each query records the observation,
   the flattened MuJoCo state, the initial noise, every flow state x_t the Euler sampler
   visited (`flow.sample_with_path`), and the sampled chunk.
2. **Assign references** (`data.DistillDataset`). For every recorded query, a reference frame
   from a successful trajectory as above, fixed when the dataset is built.
3. **Train** (`opsd.train`), from the round's starting weights, one forward per step over
   rows of three kinds:
   * demo rows: FM on the demonstrations (the anchor), hindsight reference with dropout;
   * success rows: FM on what successful rollouts actually executed (the next 10 raw
     actions from the query on, normalised like demo actions), same hindsight reference;
   * distill rows: at a recorded (observation, x_t, t) of the student,
     `|| v_S(o, x_t, t) - sg[v_T(o + ref, x_t, t)] ||^2` on the 7 real action channels,
     teacher = frozen copy of the round's starting weights (`--teacher snapshot`; `current`
     is the detached live weights).
4. **Evaluate** the new student (no reference) on LIBERO.

Distillation happens at the flow states the student's sampler actually visited, not at
x_t drawn from (noise, label): that is the "on-policy" part inside the action expert, in
addition to the on-policy states in the environment.

## 3. Arms

Same Stage 0, same round-1 rollouts, same batch and steps (`opsd/train.py`):

| arm | rows | question |
|---|---|---|
| `sft` | demos | is it just more training? |
| `rft` | demos + successes | is it just rejection sampling on own successes? |
| `opsd` | demos + successes + distill | **the method** |
| `opsd_wrongref` | as `opsd`, reference from another task | does the gain come from the reference's content? (cf. arXiv 2608.09228, where an unrelated problem's solution did as well in LLMs) |
| `opsd_noref` | as `opsd`, teacher without reference | is it privileged information, or distilling toward a snapshot? |

External baselines, run with their own code on the same Stage 0 checkpoint and the same
interaction budget: piRL (GRPO/PPO, RLinf), ROAD-VLA-style advantage teacher, VLA-OPD with an
expert teacher as a ceiling. The headline plot is success rate against environment steps.

## 4. Gate 1 (before training any `opsd` arm)

`scripts/opsd/gate.sh`:

1. `opsd.check_restore`: restoring a saved state and replaying the executed actions must
   reproduce the recorded robot states (worst eef error < 1 mm). Otherwise restores are
   meaningless and the script stops.
2. `opsd.rescue_probe`: from states the Stage 0 student reached in episodes it then failed
   (at 25/50/75% of the episode), continue under `student`, `teacher` (matched reference)
   and `wrong_task`, 4 trials each.

Go only if `teacher` rescues clearly more often than `student` and `wrong_task` clearly less
than `teacher`. If the teacher is no better, the method has nothing to distil; that is
ROAD-VLA's failure, and it should be fixed in the reference channel (offset, Stage 0
dropout, what the frame shows), not by training longer.

## 5. Running

```bash
git submodule update --init third_party/openpi   # pinned openpi, not recursed
cp .env.example .env                             # LIBERO_DIR=..., GPUS=..., ... (gitignored)
bash scripts/opsd/setup.sh --convert             # openpi venv + transformers patch + pi05_base
bash scripts/opsd/smoke.sh                       # 1 suite, 1 start, 20 steps: the pipeline runs
ARM=rft  bash scripts/opsd/run_pipeline.sh       # Stage 0, round-1 rollouts, rft rounds
bash scripts/opsd/gate.sh                        # gate 1 on the shared round-1 rollouts
ARM=opsd bash scripts/opsd/run_pipeline.sh       # reuses Stage 0 and round-1 rollouts
ARM=opsd_wrongref bash scripts/opsd/run_pipeline.sh
ARM=opsd_noref    bash scripts/opsd/run_pipeline.sh
ARM=sft  bash scripts/opsd/run_pipeline.sh
python -m opsd.summarize RUN/*/round*/eval       # or per directory
```

Every knob is an environment variable, documented in `.env.example`. Knobs: `RUN`, `GPUS`,
`ACTORS_PER_GPU`, `PER_TASK`, `STAGE0_STEPS` (5000),
`ROUNDS` (3), `ROUND_STEPS` (2000), `BATCH` (64), `GROUP_SIZE` (8), `TRAIN_INIT_IDS` (0-9),
`EVAL_INIT_IDS` (0-49), `TRAIN_EXTRA` (passed to `opsd.train`, e.g. `--lambda-distill 0.5`).

LIBERO-plus: install LIBERO-plus into the actor venv in place of LIBERO and run
`with_servers.sh CKPT opsd.collect --eval --suites ...`; every task is tried once per
initial state it ships.

## 6. Protocol notes and open items

* Evaluation follows openpi's `examples/libero/main.py` exactly (`opsd/libero_env.py`): 180°
  rotation, 224 resize-with-pad, 10 settle steps, per-suite budgets, replan 5, horizon 10,
  50 trials per task. The served model is the plain student (reference mask off).
* Training rollouts use LIBERO's 50 initial states per task, which are also the evaluation
  states, as RL-on-LIBERO work commonly does. For a held-out variant set
  `TRAIN_INIT_IDS=0-24 EVAL_INIT_IDS=25-49`.
* `STAGE0_STEPS=5000` is a guess: piRL reports its few-shot SFT result (77.1% average) but I
  have not checked its SFT step count. Match it before comparing against piRL's numbers.
* Nothing here has run yet. `tests/opsd/test_store_reference.py` (numpy) passes;
  `tests/opsd/test_flow.py` checks `velocity`/`sample_with_path` against openpi's
  `forward`/`sample_actions` on a small model and must be run in the openpi venv.
* Storage: two 224x224 frames per query, ~15 MB per episode, ~50 GB per round at the
  defaults. All 50 starts per task would be ~240 GB per round.
* Demonstration windows are built in `DemoDataset`, not with LeRobot's `delta_timestamps`:
  the LeRobot revision openpi pins indexes a subset's episode bounds with the global episode
  index (`lerobot_dataset.py` `_get_query_indices`), which breaks any `episodes=` subset.
* Throughput: one policy query per actor at a time, one server per GPU, no request batching.
  If the servers saturate, raise `GPUS` or add batching to `opsd/serve.py`.

## 7. Same-setting results to compare against (few-shot pi0.5, 40 trajectories, LIBERO)

All start from a few-shot SFT pi0.5; numbers as reported, 4-suite average.

| work | how it improves | SFT start | result | note |
|---|---|---|---|---|
| piRL (arXiv 2510.25889) | online PPO / GRPO, 64 envs, RLinf | 77.1 | PPO 97.9 (Flow-SDE) / 98.3 (Flow-Noise), GRPO 91.5 | SFT steps unpublished; checkpoint `RLinf/RLinf-Pi05-LIBERO-SFT` |
| pi-StepNFT (arXiv 2603.02083) | critic-free online RL, step-wise contrastive | 77.1 (piRL's checkpoint) | 94.0 | OOD only on ManiSkill |
| Q-VGM (arXiv 2606.08015) | off-policy RL from own rollouts, then online | 79.0 or 75.0 (versions differ) | 92.5 offline, 98.4 online | |
| VLA-MOPD (arXiv 2611.12286), Multi-Teacher OPD (arXiv 2610.21522) | distillation from external expert teachers | full SFT | - | not a few-shot setting; teacher is not the policy itself |

What this means for the claims. PPO is already at 97.9-98.3 on the clean LIBERO average, so a
higher final average is not a realistic headline. The defensible ones are: (1) success at a
matched number of environment steps (`opsd.summarize` reports `env_steps`; piRL's budget is
64 envs x 8 rollout epochs per update x hundreds of updates, far above three rounds of 3200
episodes); (2) LIBERO-10, where GRPO stops at 77.6 and pi-StepNFT at 79.8; (3) LIBERO-Plus,
which none of these report. No 2026 work found uses a privileged same-weights teacher on a
VLA in this setting; the closest are ROAD-VLA (text references failed, falls back to
advantages) and FIRE-VLA (driving, future trajectory, token outputs).

A second Stage 0 would start exactly where these papers start: piRL's released SFT checkpoint,
plus a short reference-channel SFT on the demonstrations (the `sft` arm then controls for that
extra training). Not implemented: the checkpoint's format and its 40 demonstration IDs are not
documented on its model card.
