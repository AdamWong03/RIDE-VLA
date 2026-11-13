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
