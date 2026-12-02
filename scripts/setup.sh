#!/usr/bin/env bash
# Prepare a machine to run ECSD: the pinned openpi checkout, its venv, and a loadable base
# checkpoint. Everything machine-specific comes from .env or the environment.
#
#   cp .env.example .env      # OPENPI_DATA_HOME, BASE_CKPT, PI05_SRC, GITHUB_MIRROR, ...
#   bash scripts/setup.sh
#
# The submodule is pinned and must stay pristine. A slow or blocked github.com is handled with
# a git url rewrite (GITHUB_MIRROR), never by editing a file inside third_party/openpi -- that
# is what the previous branch did, and it left every checkout dirty with a workaround nobody
# could reproduce.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$ROOT/.env" ]; then
    set -a; . "$ROOT/.env"; set +a
fi

OPENPI_DIR="${OPENPI_DIR:-$ROOT/third_party/openpi}"

# 1. the pinned checkout
git -C "$ROOT" submodule update --init third_party/openpi
dirty="$(git -C "$OPENPI_DIR" status --porcelain)"
if [ -n "$dirty" ]; then
    printf 'error: %s has local changes:\n%s\n' "$OPENPI_DIR" "$dirty" >&2
    printf 'the submodule is pinned; revert them, and use GITHUB_MIRROR for slow fetches.\n' >&2
    exit 1
fi

# 2. optional mirror, in the user's git config, so no tracked file changes
if [ -n "${GITHUB_MIRROR:-}" ]; then
    git config --global "url.${GITHUB_MIRROR}.insteadOf" "https://github.com/"
    echo "git: github.com -> ${GITHUB_MIRROR}"
fi

# 3. the project's only venv. --frozen on purpose: the lock belongs to the pinned checkout,
#    and re-locking would rewrite it for this machine's mirror. Everything ECSD imports
#    (torch, jax, transformers, numpy, pillow, h5py, mujoco, pytest, ruff) comes from here;
#    there is no second environment and `uv sync` at the repo root would create one.
(cd "$OPENPI_DIR" && uv sync --frozen)

# OpenPI requires these patched Transformers modules (its README PyTorch setup).
"$OPENPI_DIR/.venv/bin/python" - "$OPENPI_DIR" <<'PYTHON'
import pathlib
import shutil
import sys
import transformers
source = pathlib.Path(sys.argv[1]) / "src/openpi/models_pytorch/transformers_replace"
shutil.copytree(source, pathlib.Path(transformers.__file__).parent, dirs_exist_ok=True)
PYTHON

# 4. a base checkpoint in openpi's PyTorch format
: "${BASE_CKPT:?set BASE_CKPT (output dir) in .env}"
if [ -f "$BASE_CKPT/model.safetensors" ]; then
    echo "checkpoint: $BASE_CKPT"
else
    : "${PI05_SRC:?set PI05_SRC to a pi0.5 export (model.safetensors) in .env}"
    "$OPENPI_DIR/.venv/bin/python" "$ROOT/tools/convert_base_ckpt.py" --src "$PI05_SRC" --out "$BASE_CKPT"
fi

# 5. the PaliGemma tokenizer, from a local copy when one is available. openpi fetches it from
#    gs://big_vision and caches it under OPENPI_DATA_HOME; the cache path is what it checks first,
#    so seeding it needs no code change and no network.
if [ -n "${PALIGEMMA_TOKENIZER:-}" ]; then
    mkdir -p "${OPENPI_DATA_HOME:?set OPENPI_DATA_HOME}/big_vision"
    cp "$PALIGEMMA_TOKENIZER" "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
    echo "tokenizer: $OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
fi

# 6. Evaluation loads the policy and simulator in the same process.
# Keep the physics versions used by the benchmark; do not create an unused second venv.
if [ "${WITH_LIBERO:-0}" = "1" ]; then
    uv pip install --python "$OPENPI_DIR/.venv/bin/python" \
        "numpy<2" "mujoco==2.3.7" "robosuite==1.4.0" "bddl==1.0.1" \
        easydict future cloudpickle "hydra-core>=1.3" termcolor "numba<0.62" pynput psutil \
        wand scikit-image "gym==0.25.2" einops "opencv-python-headless<4.12" matplotlib scipy
fi

# 7. the library directory `.env` points LD_LIBRARY_PATH at: LIBERO's `wand` needs libMagickWand, and
#    putting a whole environment's lib/ there would shadow the C++ runtime torch was built against.
if [ -n "${MAGICK_HOME:-}" ]; then
    if [ -n "${LD_LIBRARY_PATH:-}" ] && [ "${LD_LIBRARY_PATH#*:}" = "$LD_LIBRARY_PATH" ]; then
        bash "$ROOT/scripts/magick_libs.sh" --from "$MAGICK_HOME/lib" --out "$LD_LIBRARY_PATH" >/dev/null
        echo "magick: $LD_LIBRARY_PATH"
    else
        echo "magick: set LD_LIBRARY_PATH to one directory and rerun, or run scripts/magick_libs.sh yourself" >&2
    fi
fi

# 8. prove the stack imports before anything is scheduled
"$OPENPI_DIR/.venv/bin/python" - <<'PY'
import lerobot, openpi, torch
print(f"lerobot {getattr(lerobot, '__version__', '?')}  torch {torch.__version__}  cuda {torch.cuda.is_available()}")
PY

VENV="$OPENPI_DIR/.venv"
echo
echo "venv: $VENV"
echo "next: PYTHONPATH=. $VENV/bin/python -m pytest tests -q"
echo "      $VENV/bin/python tools/verify_state_alignment.py --help   # gate A: frame <-> state"
echo "      $VENV/bin/python tools/check_render.py --help             # gate A: same-state re-render"
