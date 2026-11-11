#!/usr/bin/env bash
# One-time setup: openpi (pinned), its LIBERO client venv, and pi0.5 base in PyTorch.
#
#   bash scripts/opsd/setup.sh            # openpi + LIBERO venvs
#   bash scripts/opsd/setup.sh --convert  # also convert gs://openpi-assets/checkpoints/pi05_base
#
# Follows openpi's README (PyTorch section) and examples/libero/README.md.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
OPENPI_COMMIT=${OPENPI_COMMIT:-215abfb}
CONVERT=0
[ "${1:-}" = "--convert" ] && CONVERT=1

if [ ! -d "${OPENPI_DIR}/.git" ]; then
    git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git "${OPENPI_DIR}"
fi
git -C "${OPENPI_DIR}" checkout -q "${OPENPI_COMMIT}"
git -C "${OPENPI_DIR}" submodule update --init --recursive

# openpi env (trainer + policy server). transformers_replace is required by PI0Pytorch.
(cd "${OPENPI_DIR}" && GIT_LFS_SKIP_SMUDGE=1 uv sync)
SITE=$("${OPENPI_PY}" -c "import transformers, os; print(os.path.dirname(transformers.__file__))")
cp -r "${OPENPI_DIR}/src/openpi/models_pytorch/transformers_replace/"* "${SITE}/"

# LIBERO env (actors): openpi's own client environment, python 3.8.
if [ ! -x "${LIBERO_PY}" ]; then
    (cd "${OPENPI_DIR}" && uv venv --python 3.8 examples/libero/.venv \
        && uv pip sync --python examples/libero/.venv/bin/python examples/libero/requirements.txt \
            third_party/libero/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113 \
            --index-strategy=unsafe-best-match \
        && uv pip install --python examples/libero/.venv/bin/python -e packages/openpi-client \
        && uv pip install --python examples/libero/.venv/bin/python -e third_party/libero)
fi

if [ "${CONVERT}" = "1" ]; then
    (cd "${OPENPI_DIR}" && "${OPENPI_PY}" examples/convert_jax_model_to_pytorch.py \
        --checkpoint_dir gs://openpi-assets/checkpoints/pi05_base --config_name pi05_libero \
        --output_path "${BASE_CKPT}")
fi
echo "openpi: ${OPENPI_PY}"
echo "libero: ${LIBERO_PY}"
echo "base:   ${BASE_CKPT}"
