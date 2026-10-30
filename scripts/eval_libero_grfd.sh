#!/usr/bin/env bash
# GRFD requires state at inference. This opt-in wrapper patches only the client,
# leaves the old ECSD clients unchanged unless RIDE_GRFD_PASS_STATE=1 is set.
#   bash scripts/eval_libero_grfd.sh standard
#   bash scripts/eval_libero_grfd.sh plus [libero_spatial|libero_object|libero_goal|libero_10]
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PATCH="$ROOT/third_party/patches/libero-grfd-pass-state.patch"
SUB="$ROOT/third_party/starVLA"
MODE=${1:-standard}
shift || true
if git -C "$SUB" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "GRFD state adapter already applied"
elif git -C "$SUB" apply --check "$PATCH" 2>/dev/null; then
  git -C "$SUB" apply "$PATCH"
elif grep -q '"state": observation\["observation.state"\]' \
        "$SUB/examples/simBenchmarks/LIBERO/eval_files/eval_libero.py"; then
  # patches/starVLA-pi05-eval.patch already forwards state unconditionally, which
  # subsumes this opt-in adapter (the pi0.5 path always needs proprioception).
  echo "state is already forwarded by patches/starVLA-pi05-eval.patch; adapter not needed"
else
  echo "GRFD state adapter patch cannot be applied cleanly. Check pinned StarVLA revision and existing modifications." >&2
  exit 2
fi
export RIDE_GRFD_PASS_STATE=1
if [ "$MODE" = standard ]; then
  exec bash "$ROOT/scripts/eval_libero.sh" "$@"
elif [ "$MODE" = plus ]; then
  exec bash "$ROOT/scripts/eval_libero_plus.sh" "$@"
else
  echo "Usage: $0 standard|plus [suite ...]" >&2
  exit 2
fi
