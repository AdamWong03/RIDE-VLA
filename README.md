# OPSD for VLAs

On-policy self-distillation for π₀.₅ on [openpi](https://github.com/Physical-Intelligence/openpi),
evaluated on LIBERO. The policy's own grouped rollouts stand in for a world model, and a
same-weights teacher that sees a privileged reference frame supervises the student on the flow
states the student itself visited. Method, arms, gate and protocol: **[docs/OPSD.md](docs/OPSD.md)**.

## What is here

| path | contents |
|---|---|
| `opsd/` | rollouts, reference selection, datasets, trainer, policy server, evaluation |
| `scripts/opsd/` | `setup.sh`, `run_pipeline.sh`, `gate.sh`, `smoke.sh`, `train.sh`, `with_servers.sh`, `make_base_ckpt.py` |
| `tests/opsd/` | numpy tests (episode store, reference selection) and the flow check that runs in openpi's venv |
| `third_party/openpi` | pinned git submodule, never edited by this repository |

## Requirements

Linux, one or more CUDA GPUs, `git`, `uv`, a LIBERO checkout, and network access for the Python
packages, the 40 demonstration episodes and `pi05_base`. Nothing in this repository hardcodes a
host, a disk or a package index; machine-specific values live in `.env` (gitignored).

## Setup

```bash
git submodule update --init third_party/openpi   # pinned openpi; not recursed (LIBERO is external)
cp .env.example .env                             # set LIBERO_DIR, GPUs, ...
bash scripts/opsd/setup.sh --convert             # openpi venv + transformers patch + pi05_base
```

`--convert` downloads `pi05_base` from `OPENPI_BASE_URI` and converts it to PyTorch. If that
transfer is impractical on your machine, `scripts/opsd/make_base_ckpt.py` produces the same
tensors from a local LeRobot-format export:

```bash
python scripts/opsd/make_base_ckpt.py --src /path/to/lerobot-pi05-base/model.safetensors \
    --embed-src /path/to/a-checkpoint-with-the-paligemma-text-embedding \
    --out "${BASE_CKPT:?}"
```

## Run

```bash
bash scripts/opsd/smoke.sh                  # 1 suite, 1 start, 20 steps: does the pipeline run?
ARM=rft  bash scripts/opsd/run_pipeline.sh  # Stage 0 + round-1 rollouts + rft rounds
bash scripts/opsd/gate.sh                   # gate 1, before any opsd arm
ARM=opsd bash scripts/opsd/run_pipeline.sh  # reuses Stage 0 and round-1 rollouts
ARM=opsd_wrongref bash scripts/opsd/run_pipeline.sh
ARM=opsd_noref    bash scripts/opsd/run_pipeline.sh
ARM=sft  bash scripts/opsd/run_pipeline.sh
python -m opsd.summarize RUN/*/round*/eval
```

Every step is skipped when its output already exists, so a run resumes and the arms share what
they can. Every knob is an environment variable; see `.env.example` and `docs/OPSD.md` §5.

## Layout of a run

```
runs/opsd/
  demo_episodes.json  assets/  demos/     # 40 few-shot demos, their norm stats, the reference store
  round0/{sft,eval}                       # Stage 0 checkpoint and its LIBERO score
  round1/rollouts                         # rollouts of the Stage 0 policy, shared by every arm
  <arm>/round<r>/{rollouts,train,eval}    # per-arm rounds (rollouts from round 2 on)
  gate/                                   # restore determinism + rescue probe
```

`runs/` and `.env` are gitignored.

## Cost and memory

The global batch is 64 -- 8 rows per rank on eight GPUs. One rank holds the student (3.62B in
bfloat16, 7.2 GB), its gradients (7.2 GB), AdamW state (14.4 GB) and a frozen teacher copy
(7.2 GB): 36 GB before any activation. That is the sizing for 80 GB cards, where gradient
checkpointing can stay off and the batch needs no compromise; a 48 GB card cannot host batch 64
and the batch is a hyperparameter, so the answer is a node that fits it, not a smaller batch.

Measured on a single A6000 at 4 rows per rank with the frozen teacher, five steps:

| variant (batch 4 per rank, frozen teacher) | s/step | peak VRAM |
|---|---|---|
| gradient checkpointing + AdamW | 1.72 | 37.8 GB |
| checkpointing off | 1.47 | 37.8 GB |
| checkpointing off + fused AdamW | 1.38 | 34.0 GB |

Without the frozen teacher the same step is 1.28 s (the teacher is ~13% of a step for one
distill row). `torch.compile(mode="default")` then takes it to **0.995 s**, 1.28x, at 31 GB of
card memory -- it compiles once (a few minutes; `max-autotune` spends tens of minutes
benchmarking kernels on this model and is not worth it). Compiling is on by default; `--no-compile`
turns it off, `--compile-mode` picks the inductor mode.

What the code does with that, none of which touches the batch, the learning rate, bf16 or the
clip: fused AdamW, DDP `static_graph` (the unused-parameter search runs once instead of per step),
the frozen teacher under `inference_mode` in eval mode set once, `sdpa` attention (bit-identical
velocity, max absolute difference 0.0), DDP all-reduce in 100 MB buckets with no buffer
broadcasts, and gradient checkpointing decided once at startup from the precision
(`--grad-checkpoint auto`: on for `amp`/`fp32`, whose 58 GB of optimiser state leaves no room for
un-checkpointed activations; off for `bf16`). A configuration that does not fit fails on the spot
with the knobs named, rather than healing itself mid-run. `metrics.jsonl` records `data_s` and `compute_s` beside
each loss, so a slow loader is visible instead of hidden in the step time.

The third camera slot costs what it looks like it costs. LIBERO pads it with a zero image and
`mask=False`, and openpi still runs the vision tower over it and drags its 256 tokens through
every layer -- only to mask them inside `embed_prefix`. `opsd` drops such a slot before the model
runs, so the prefix is 712 tokens instead of 968 whenever the reference is off, which is every
evaluation, every rollout and the `sft`/`rft` arms: ~17% faster steps at a difference of one
bfloat16 ulp (max |delta| 0.0156 on order-one values). Distillation rows put a real reference
frame in that slot, so they keep all three.

### Precision

`--precision` decides what the training arithmetic runs in:

| mode | weights, gradients, AdamW state | speed | needs |
|---|---|---|---|
| `amp` (default) | float32 master weights and optimiser state, bfloat16 matmuls | ~bf16 | 80 GB (58 GB of state) |
| `bf16` | bfloat16 | fastest | 48 GB cards (36 GB of state) |
| `fp32` | float32 everywhere | ~1.5-2x slower | 80 GB (58 GB of state) |

Loading a bf16 checkpoint into float32 parameters is lossless, so all three start from the same
weights; they differ in the arithmetic afterwards. `bf16` keeps the AdamW moments in bfloat16 too,
which makes the second-moment estimate coarse -- consistent across arms, but not the same run as
float32. `amp` is the default: the optimiser arithmetic is float32 and only the matmuls are bfloat16,
which is what an 80 GB card can afford. `--precision bf16` is the 48 GB option (it also keeps the
AdamW moments in bfloat16, whose second moment is the coarse estimate); `fp32` is the reference.
Serving always loads bf16.

## Serving, and how many actors one GPU carries

Evaluation and rollout collection spend their time in the policy server, not in MuJoCo: one
A6000 answers **12.5 requests/s** at batch 8 with two cameras (10 Euler steps, prefix cached),
12-13 at batch 16 and 15.9 at batch 32 -- per-request latency drops from 79 ms to 51 ms, but the
sampler is compute-bound per row, so a bigger batch buys ~25%, not 4x. `sdpa` and `eager` return a
bit-identical sample here too.

An actor asks for one chunk per 5 simulation steps, ~0.16 s, i.e. 6.25 requests/s. So one A6000
saturates at **2-3 actors** and an A100 at 4-5; `ACTORS_PER_GPU` above that only queues work,
which is harmless (the claim list keeps the card busy) but does not make evaluation faster. The
2000-episode protocol is ~80k requests: at 15 requests/s and 8 cards that is ~11 minutes of GPU
time, which is also roughly what the simulators need for 32 actors, so eight A100s with
`ACTORS_PER_GPU=4` is balanced.

## Results

One full run of the protocol in `docs/OPSD.md` §2-3, on eight A100-80G. Stage 0 is
`pi05_base` -> 3000-step few-shot SFT on 40 demonstrations (1 per task), batch 64, `--precision
amp`. Every arm then starts from that checkpoint, shares the same 480 round-1 rollouts
(`TRAIN_INIT_IDS=0-2`, `GROUP_SIZE=8`, two suites) and trains 2 x 2000 steps.

Stage 0, `libero_spatial` against fine-tuning steps -- it saturates at 2000:

| steps | 221 | 1000 | 2000 | 3000 |
|---|---|---|---|---|
| success | 25% | 54% | 67% | 67% |

Stage 0 across the four suites, 100 episodes each (10 tasks x 10 initial states):

| libero_spatial | libero_object | libero_goal | libero_10 | mean |
|---|---|---|---|---|
| 67% | 71% | 63% | 33% | **58.5%** |

Then two rounds of each arm, 200 episodes per evaluation (2 suites x 10 tasks x 10 initial
states). The last column is the paired difference against Stage 0 over the 20 task cells --
the honest error bar, since episodes of one task are correlated (the naive standard error over
200 episodes is 3x too small):

| arm | round | libero_spatial | libero_10 | mean | vs Stage 0 |
|---|---|---|---|---|---|
| -- (Stage 0) | 0 | 67% | 33% | 50.0% | -- |
| `sft` | 1 | 52% | 29% | 40.5% | -9.5% +- 7.1 |
| `sft` | 2 | 73% | 34% | 53.5% | +3.5% +- 7.6 |
| `opsd` | 1 | 44% | 30% | 37.0% | -13.0% +- 5.8 |
| `opsd` | 2 | 37% | 22% | 29.5% | **-20.5% +- 5.3** |

`opsd` minus `sft` in round 2 is **-24.0% +- 7.3** (t = -3.3). So on this budget the method
*hurts*: more training is neutral, and adding successes plus the privileged-reference
distillation is reliably worse, worsening with each round.

The audit that followed found no deviation from `docs/OPSD.md` (student mask off / teacher on,
frozen snapshot teacher, distillation at the recorded flow states, 7 real action channels).
What does not hold is the reference's informativeness. Measured over the 28,728 distillation
rows of round 1, the distance between the student's state and the frame the teacher is shown,
in the units `opsd/reference.py` itself defines (5 cm of end-effector, 1 cm of gripper, 100
env steps):

| p10 | p25 | p50 | p75 | p90 | share < 1 | share >= 5 |
|---|---|---|---|---|---|---|
| 1.51 | 2.41 | 3.57 | 4.89 | 7.01 | 4.0% | 23.5% |

The median row is ~18 cm away from the frame the teacher sees, and a fixed `offset=20` clipped
at the end of short reference trajectories (`index_after` returns the goal frame) is a large
part of it. A teacher conditioned on another part of the task predicts a velocity field that is
not the student's, which is consistent with the distillation term being 4x the FM term
(0.042 vs 0.010) and with `opsd`'s own FM term rising from 0.004 (`sft`) to 0.010-0.012.

### Does the policy use the reference channel at all?

A negative answer would explain why distillation cannot help. Evaluating the **same** checkpoint
(`sft` round 1) on the same 200 episodes, with the server allowed to see the reference frame it
was trained with (`opsd.collect --mode teacher`):

| reference shown to the policy | libero_spatial | libero_10 | mean |
|---|---|---|---|
| none -- the deployment protocol | 52% | 29% | 40.5% |
| matched (a success of the same task) | 52% | 23% | 37.5% |
| wrong task (a success of another task) | 53% | 27% | 40.0% |

The three agree within noise: the policy does not use the channel at inference, and the
reference's *content* does not matter either -- which also rules out the failure mode
arXiv 2608.09228 warns about, for the trivial reason that there is no gain to mis-attribute. A
frame that sits a median 3.6 units away from the student's state (previous table) is not
informative enough to be used, which is consistent with the distillation term being 4x the FM
term and with `opsd`'s FM error rising.

### Gate 1: mid-episode restore is not deterministic

`opsd.rescue_probe` asks whether the reference-conditioned teacher rescues states the student
failed from, which is only meaningful if restoring the simulator mid-episode replays exactly.
`opsd.check_restore` replays 20 recorded episodes from a saved `sim.get_state()` and compares:

| end-effector error (m) | gripper error (m) |
|---|---|
| median 0.046, p90 0.070, max 0.071 | median 0.028, max 0.036 |

Every one of the 20 replays exceeds the 5 mm tolerance, so `scripts/opsd/gate.sh` stops there
and the probe was not run: the restore does not carry the rest of the simulator state
(controller targets, warm-start caches), and until it does, a counterfactual episode has to
start from the episode's beginning rather than from a recorded state.

Step time on eight A100s: **1.02 s** (`sft`), **1.22 s** (`opsd`), i.e. ~1.4 PFLOPS. Getting
there needed one fix worth remembering: the camera-slot trimming that serving does must be
**off** during training, otherwise `len(images)` varies with the batch's masks, dynamo's guards
fail and every step recompiles the 3B graph -- 43-93 s/step. `flow.set_mask_trimming` does
that, and `metrics.jsonl` reports `data_s` / `compute_s` / `wall_s` per step so the three
phases stay distinguishable.

## Tests

```bash
uv run --group dev pytest tests/opsd -q                # numpy only
PYTHONPATH=. third_party/openpi/.venv/bin/python -m pytest tests/opsd/test_flow.py -q
```

The second compares `opsd/flow.py` against openpi's own `forward`/`sample_actions` and needs
openpi's venv. It currently fails *inside openpi*: the small model it builds has a 2048-wide
multi-modal projector and a 64-wide language model, so openpi's own `embed_prefix` cannot
concatenate them. It fails identically on the original branch, so it is a test/config mismatch
with the pinned openpi revision, not a problem in the flow code.
