#!/bin/bash
# Train one model, resuming from its own latest checkpoint if OUT_DIR already holds one.
#
#   scripts/train.sh OUT_DIR RUN_NAME configs/113m.yaml [more.yaml ...] [key=value ...]
#
# Environment:
#   NPROC=N   GPUs; N > 1 runs under torchrun. Each GPU draws its own batches, so the data order
#             depends on N.
#
# Examples (113M; README has the others):
#   scripts/train.sh runs/113m/deter      113m-deter      configs/113m.yaml
#   scripts/train.sh runs/113m/filtering  113m-filtering  configs/113m.yaml configs/filtering.yaml
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

if [[ $# -lt 3 ]]; then
  echo "usage: $0 OUT_DIR RUN_NAME config.yaml [more.yaml ...] [key=value ...]" >&2
  exit 1
fi
OUT_DIR=$1
RUN_NAME=$2
shift 2
NPROC="${NPROC:-1}"
mkdir -p "$OUT_DIR"

ARGS=("$@" out_dir="$OUT_DIR" run_name="$RUN_NAME")
LATEST=$(find "$OUT_DIR" -maxdepth 1 -type f -name "${RUN_NAME}_step*.pt" | sort -V | tail -1)
if [[ -n "$LATEST" ]]; then
  ARGS+=(init_from="$LATEST")   # later arguments win, so this replaces a fork point set in the config
  echo "[train] resuming from $LATEST"
fi
if [[ "$NPROC" -gt 1 ]]; then
  exec torchrun --standalone --nproc-per-node="$NPROC" -m deter.train "${ARGS[@]}"
else
  exec python -u -m deter.train "${ARGS[@]}"
fi
