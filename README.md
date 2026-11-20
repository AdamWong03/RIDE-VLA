# ECSD

Same-state observation pairs + clean EMA teacher + action-expert functional distillation (AEFD),
for pi0.5 on LIBERO / LIBERO-plus.

The distillation term does not compare representations and does not compare predicted actions. It
feeds the student's visual-language prefix to the *teacher's* frozen action expert and asks whether
the decision comes out the same as the teacher's own:

```
L = |v_S - u_t|^2  +  weight * | D_T(z_S, x_t, t) - sg(D_T(z_T, x_t, t)) |^2
```

Method, frozen scope, measured facts, performance budget, gates and the stop condition:
**[docs/ECSD.md](docs/ECSD.md)**.

## Environment

One venv, `third_party/openpi/.venv`, created by `scripts/setup.sh` from the pinned submodule's
own lock (torch 2.7.1, jax, transformers 4.53.2, numpy<2, pillow, h5py, mujoco 2.3.7, pytest,
ruff). The root `pyproject.toml` records what the code imports; it is not a second environment,
and `uv sync` at the root would create one whose torch disagrees with the one the model code was
measured on.

```bash
set -a; . ./.env; set +a                                   # machine paths, EGL vendor dir
PYTHONPATH=. third_party/openpi/.venv/bin/python -m pytest tests -q
third_party/openpi/.venv/bin/python tools/check_egl.py     # must print >= 1 device
```

`.env` holds only what the code or a library reads (paths, the EGL vendor directory, the caches).
Every run knob -- batch, steps, the AEFD weight and its warmup, the EMA schedule, workers,
compile, DDP -- is a CLI flag on `python -m ecsd.train`; nothing reads it from the environment, so
there is one place to look.

## Run

```bash
bash scripts/setup.sh                                              # submodule, one venv, checkpoint
python -m ecsd.data.render_cache --help                            # build the paired cache (needs EGL)
python tools/check_cross_expert.py --checkpoint "$CKPT" --batch 4  # Gate C: the cross decode is exact
python -m ecsd.audit --checkpoint "$CKPT" --out gate_b.json        # Gate B: the teacher's own audit
python -m ecsd.train --init "$CKPT" --data "$CACHE" ...            # the 30k arm
python -m ecsd.eval.libero_plus --ckpt "$CKPT" --gpus 8 --out runs/eval
```

## Status

Written: `ecsd/data/`, `ecsd/flow.py`, `ecsd/model.py`, `ecsd/train.py`, `ecsd/audit.py`,
`ecsd/eval/`, `tools/`, `tests/`.

Not written: a standalone policy server -- evaluation loads the checkpoint in-process.

No result in this repository comes from the AEFD trainer yet; the numbers in `docs/ECSD.md` are
the previous objective's runs plus the cross-decode check and one step's measured cost.

## What is here

| path | contents |
|---|---|
| `ecsd/data/space.py` | q99 + gripper convention |
| `ecsd/data/index.py` | LeRobot-frame <-> MuJoCo-state index |
| `ecsd/data/render.py` | same-state re-render |
| `ecsd/data/cameras.py` | camera ranges |
| `ecsd/data/pairs.py` | perturbation taxonomy |
| `ecsd/data/cache.py` | offline episode cache |
| `tools/verify_state_alignment.py` | frame / state alignment check |
| `tools/check_render.py` | same-state re-render check |
| `tools/check_egl.py` | EGL availability check |
| `ecsd/flow.py` | joint layer loop, prefix cache, cross decode |
| `ecsd/model.py` | the model, its inputs, the sampler evaluation uses |
| `ecsd/train.py` | `L_FM + weight * L_AEFD`, EMA teacher, DDP, gradient-share calibration |
| `ecsd/eval/` | work queue, LIBERO client, one-command LIBERO-plus evaluation |
| `tests/` | numpy + GPU tests |
| `docs/ECSD.md` | the method document |

## How to read it

1. `docs/ECSD.md` §1 -- the objective, why not hidden-state MSE or action consistency, and the
   per-layer pi0.5 interface. Then §1.3, the frozen scope.
2. §3 -- what the previous runs measured, including the null result the new objective answers.
3. §4 -- the performance budget the code is written against.
4. §8 -- the gates, in the order they run: A, then C, then the comparison runs. Gate B is no
   longer on the path; its measured result is what makes the cross decode worth querying.
5. §9 -- the stop condition: the cross decode has to be exact and the gradient share calibrated
   before a comparison run is launched.
