#!/usr/bin/env bash
# Cluster (k8s job) entry point for the ECSD-v2 visual-evidence probe.
#
#   bash scripts/cluster_probe_pi05.sh                # 1 GPU, real init + real data, batch 4
#   bash scripts/cluster_probe_pi05.sh --batch 2      # if the card is shared / small
#   bash scripts/cluster_probe_pi05.sh --synthetic    # no dataset, no checkpoint (plumbing only)
#   bash scripts/cluster_probe_pi05.sh --perturb sensor --severity moderate   # strongest photometric
#   bash scripts/cluster_probe_pi05.sh --perturb mixed                        # the shipped mix
#   bash scripts/cluster_probe_pi05.sh --dry-run      # print the resolved command, run nothing
#
# What it answers, without training anything:
#   1. transparency  – recording the visual contribution must not change v_t
#   2. alignment     – sum(parts) == full over (visual | prompt | action suffix)
#   3. signal        – per-layer 1-cos, |E| and visual attention mass, clean vs perturbed,
#                      next to the hidden-state 1-cos on the same batch
#   4. scale         – |g_VE|/|g_FM| on 3 parameter sets and the implied distill_weight
#
# The last line of the log is `PROBE_SUMMARY {json}`; everything above it is for humans.
#
# GPU budget: **1 card is enough** (single-model mode keeps one 3.3B policy resident,
# ~7 GiB bf16; peak measured on the log's [memory] line). 2 cards only help by running
# the bf16 and fp32 variants side by side -- they are separate `--` invocations, not
# a distributed job, so do not pass --gpus 2 expecting a speedup. 8 cards buy nothing:
# the probe is 4 forwards + 2 backwards on one minibatch.
#
# Pod prerequisites are the same as scripts/cluster_train_pi05.sh: the /nfs/ofs-* mounts
# (launched through any.sh), ${LIBC_ENV}/lib on LD_LIBRARY_PATH, and a writable HOME.
# Anything the probe writes goes to ${RUN_ROOT_DIR}/probe_pi05_visual_evidence/.
set -euo pipefail

REPO=/nfs/ofs-llm-ssd/user/shengrenren_i/research/RIDE-VLA
LIBC_ENV=/nfs/ofs-llm-ssd/user/shengrenren_i/envs/bin

BATCH=4
SYNTHETIC=0
PRECISION=""
PERTURB=""
SEVERITY=""
DRYRUN=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --batch) [ "$#" -ge 2 ] || { echo "--batch needs a value" >&2; exit 2; }; BATCH=$2; shift 2 ;;
        --precision) [ "$#" -ge 2 ] || { echo "--precision needs a value" >&2; exit 2; }; PRECISION=$2; shift 2 ;;
        --perturb) [ "$#" -ge 2 ] || { echo "--perturb needs a value" >&2; exit 2; }; PERTURB=$2; shift 2 ;;
        --severity) [ "$#" -ge 2 ] || { echo "--severity needs a value" >&2; exit 2; }; SEVERITY=$2; shift 2 ;;
        --synthetic) SYNTHETIC=1; shift ;;
        --dry-run) DRYRUN=1; shift ;;
        -*) echo "unknown option: $1 (see the header of this script)" >&2; exit 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [ -f "${REPO}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "${REPO}/.env"
    set +a
fi

PY="${RIDEVLA_ENV:-${REPO}/.venv}/bin/python"
CKPT=${PI05_CKPT:-${REPO}/openpi_converted_protocol/pi05_libero_starvla/model.safetensors}
TOKENIZER=${PI05_TOKENIZER:-playground/Pretrained_Models/paligemma-3b-pt-224-tokenizer/tokenizer.model}
DATA_ROOT=${DATA_ROOT:-playground/Datasets/LEROBOT_LIBERO_DATA}
OUT_DIR="${RUN_ROOT_DIR:-${REPO}/playground/Checkpoints}/probe_pi05_visual_evidence"

export HOME="${HOME:-/tmp}"
export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
export PATH="${LIBC_ENV}/bin:${REPO}/.venv/bin:${PATH}"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
# One 3.3B policy plus a retained graph for two autograd.grad calls; keep the allocator
# from fragmenting around the (B, heads, S, S) attention weights of the two record layers.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# The probe never uses torch.compile: recording is checked against the uncompiled path.
export PI05_JOINT_COMPILE=0
export PI05_JOINT_ATTN=eager

ARGS=(--single-model --batch "${BATCH}" --tokenizer "${TOKENIZER}")
if [ -n "${PRECISION}" ]; then ARGS+=(--precision "${PRECISION}"); fi
if [ -n "${PERTURB}" ]; then ARGS+=(--perturb "${PERTURB}"); fi
if [ -n "${SEVERITY}" ]; then ARGS+=(--severity "${SEVERITY}"); fi
if [ "${SYNTHETIC}" = "1" ]; then
    ARGS+=(--no-pretrained)
else
    ARGS+=(--pretrained "${CKPT}" --real-data "${BATCH}" --data-root "${DATA_ROOT}")
fi

echo "=== $(hostname) $(date '+%F %T') ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
git -C "${REPO}" log --oneline -1
echo

if [ ! -x "${PY}" ]; then
    echo "Missing venv: ${PY} -- is /nfs/ofs-llm-ssd mounted?" >&2
    exit 1
fi
if [ ! -f "${TOKENIZER}" ]; then
    echo "Missing paligemma tokenizer.model: ${TOKENIZER}" >&2
    echo "Set PI05_TOKENIZER in .env (the yaml default is repo-relative and only exists on a workstation)." >&2
    exit 1
fi
if [ "${SYNTHETIC}" = "0" ] && [ ! -f "${CKPT}" ]; then
    echo "Missing converted pi0.5 checkpoint: ${CKPT}" >&2
    echo "Run tools/convert_lerobot_pi05.py first, or pass --synthetic for a plumbing-only run." >&2
    exit 1
fi

if [ "${DRYRUN}" = "1" ]; then
    echo "--dry-run: ${PY} RIDE_VLA/tests/check_pi05_visual_evidence.py ${ARGS[*]}" >&2
    exit 0
fi

mkdir -p "${OUT_DIR}"
LOG="${OUT_DIR}/probe_$(date '+%Y%m%d_%H%M%S').log"
echo "log: ${LOG}" >&2
cd "${REPO}"

set +e
"${PY}" RIDE_VLA/tests/check_pi05_visual_evidence.py ${ARGS[@]+"${ARGS[@]}"} 2>&1 | tee "${LOG}"
STATUS=${PIPESTATUS[0]}
set -e

echo
echo "=== summary (from ${LOG}) ==="
grep -h "PROBE_SUMMARY " "${LOG}" | tail -1 | sed 's/^PROBE_SUMMARY //' \
    | "${PY}" -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps(d, indent=2, sort_keys=True))' \
    || echo "(no PROBE_SUMMARY line: the probe failed before the end; see the log)" >&2

exit "${STATUS}"
