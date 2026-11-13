#!/usr/bin/env bash
# Gate 1, before any OPSD training: is restoring deterministic, and does the reference help?
#
#   bash scripts/opsd/gate.sh            # after run_pipeline.sh has produced Stage 0 + round-1 rollouts
#
# Reads RUN/round0/sft/final and RUN/round1/rollouts. Writes RUN/gate/{restore.txt,rescue*.jsonl}.
# Decision rule (docs/OPSD.md): go only if teacher rescues clearly more than student, and
# wrong_task clearly less than teacher.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
CKPT=${CKPT:-${RUN}/round0/sft/final}
ROLLOUTS=${ROLLOUTS:-${RUN}/round1/rollouts}
REPEATS=${REPEATS:-4}
MAX_EPISODES=${MAX_EPISODES:-200}
require_libero
mkdir -p "${RUN}/gate"
cd "${REPO_ROOT}"

"${LIBERO_PY}" -m opsd.check_restore --rollouts "${ROLLOUTS}" --episodes 10 | tee "${RUN}/gate/restore.txt"
grep -q '"verdict": "deterministic"' "${RUN}/gate/restore.txt" || { echo "restore is not deterministic" >&2; exit 1; }

bash scripts/opsd/with_servers.sh "${CKPT}" opsd.rescue_probe --rollouts "${ROLLOUTS}" \
    --library "${RUN}/demos" "${ROLLOUTS}" --out "${RUN}/gate/rescue.jsonl" --repeats "${REPEATS}" \
    --max-episodes "${MAX_EPISODES}"
"${LIBERO_PY}" -m opsd.rescue_probe --rollouts "${ROLLOUTS}" --library "${RUN}/demos" --out "${RUN}/gate/rescue.jsonl" \
    --summarize | tee "${RUN}/gate/rescue_summary.json"
