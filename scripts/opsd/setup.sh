#!/usr/bin/env bash
# One-time setup: pinned openpi submodule, its venv, transformers_replace, and optionally
# pi05_base in PyTorch.
#
#   bash scripts/opsd/setup.sh                 # submodule + openpi venv + transformers patch
#   bash scripts/opsd/setup.sh --convert       # also convert pi05_base (OPENPI_BASE_URI)
#   bash scripts/opsd/setup.sh --libero-venv   # also build openpi's LIBERO client venv
#   bash scripts/opsd/setup.sh --clean         # undo the optional lerobot source patch
#
# Package installation is plain `uv sync` inside the submodule: no index is configured here, uv
# uses your own configuration (~/.config/uv/uv.toml, UV_DEFAULT_INDEX, ...).
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
OPENPI_COMMIT=${OPENPI_COMMIT:-215abfb}
CONVERT=0; LIBERO_VENV=0; CLEAN=0
for arg in "$@"; do
    case "${arg}" in
        --convert) CONVERT=1 ;;
        --libero-venv) LIBERO_VENV=1 ;;
        --clean) CLEAN=1 ;;
        *) echo "unknown argument: ${arg}" >&2; exit 2 ;;
    esac
done

# ---- 1. openpi at the pinned commit. A submodule, not a clone: the pin lives in the gitlink.
git -C "${REPO_ROOT}" submodule update --init third_party/openpi
[ -f "${OPENPI_DIR}/pyproject.toml" ] || { echo "no openpi checkout at ${OPENPI_DIR}" >&2; exit 2; }
pin=$(git -C "${OPENPI_DIR}" rev-parse --short=7 HEAD)
[ "${pin}" = "${OPENPI_COMMIT}" ] || echo "WARNING: openpi is at ${pin}, expected ${OPENPI_COMMIT}" >&2

# ---- 2. optional: take lerobot from a local checkout instead of `git+https://github.com/...`
# Only for machines where a full-history GitHub fetch is impractical. The pinned revision is the
# `rev` in openpi's pyproject.toml; openpi itself stays unmodified on disk except this one line,
# which `--clean` reverts.
if [ "${CLEAN}" = 1 ]; then
    git -C "${OPENPI_DIR}" checkout -- pyproject.toml
    echo "openpi pyproject.toml restored"
fi
if [ -n "${LEROBOT_PATH:-}" ]; then
    python3 - "${OPENPI_DIR}/pyproject.toml" "${LEROBOT_PATH}" <<'PY'
import pathlib
import re
import sys

path, local = pathlib.Path(sys.argv[1]), sys.argv[2]
text = path.read_text()
new, n = re.subn(r"^lerobot = \{ git = .*\}$", f'lerobot = {{ path = "{local}" }}', text, count=1, flags=re.M)
if n != 1:
    sys.exit(f"could not find openpi's lerobot source line in {path}")
path.write_text(new)
print(f"lerobot -> {local} (local source patch; revert with --clean)")
PY
fi

# ---- 3. openpi venv, then openpi's transformers patch (required by PI0Pytorch)
(cd "${OPENPI_DIR}" && GIT_LFS_SKIP_SMUDGE=1 uv sync)
SITE=$("${OPENPI_PY}" -c "import transformers, os; print(os.path.dirname(transformers.__file__))")
cp -r "${OPENPI_DIR}/src/openpi/models_pytorch/transformers_replace/"* "${SITE}/"
"${OPENPI_PY}" -c "import torch, jax; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count(), '| jax', jax.__version__)"

# ---- 4. optional: upstream's LIBERO client venv (python 3.8). Any environment that can
# `import libero` works as LIBERO_PY, so this is only needed when you have none.
if [ "${LIBERO_VENV}" = 1 ]; then
    require_libero
    [ -x "${LIBERO_PY}" ] || (cd "${OPENPI_DIR}" && uv venv --python 3.8 examples/libero/.venv \
        && uv pip sync --python examples/libero/.venv/bin/python examples/libero/requirements.txt \
               "${LIBERO_DIR}/requirements.txt" --index-strategy=unsafe-best-match \
        && uv pip install --python examples/libero/.venv/bin/python -e packages/openpi-client \
        && uv pip install --python examples/libero/.venv/bin/python -e "${LIBERO_DIR}")
fi

# ---- 5. optional: pi05_base -> PyTorch, the Stage 0 initialisation
if [ "${CONVERT}" = 1 ]; then
    (cd "${OPENPI_DIR}" && "${OPENPI_PY}" examples/convert_jax_model_to_pytorch.py \
        --checkpoint_dir "${OPENPI_BASE_URI:-gs://openpi-assets/checkpoints/pi05_base}" \
        --config_name pi05_libero \
        --output_path "${BASE_CKPT}")
fi

echo "openpi: ${OPENPI_PY}"
echo "libero: ${LIBERO_PY}"
echo "base:   ${BASE_CKPT}"
