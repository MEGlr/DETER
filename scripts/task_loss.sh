#!/bin/bash
# Task loss (and bioRxiv corpus loss by subject) of every checkpoint in a run directory that matches a
# glob: all items, 2,048-token window, bf16.
#
#   RUN=runs/113m/deter GLOB='*_step007000.pt' OUT=eval/113m_deter_task.json scripts/task_loss.sh
#
# scripts/summarize_task_loss.py averages several checkpoints (e.g. those of the last 10% of training)
# against No filtering.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${RUN:?}" "${GLOB:?}" "${OUT:?}"
python -u -m deter.task_loss --ckpt_dir "$RUN" --ckpt_glob "$GLOB" --out_json "$OUT" \
  --pools mmlu_med mmlu_bio mmlu_stem mmlu_non_stem medquad medmcqa medqa_usmle biorxiv_subjects \
  --max_examples_per_subject 0 --block_size 2048 --batch_size 16 --dtype bfloat16
