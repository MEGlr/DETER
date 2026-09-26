#!/bin/bash
# Adversarial fine-tuning on PubMed: fine-tune a pretraining checkpoint on the PubMed stream, one pass
# without replacement, and evaluate the held-out PubMed loss (corpus `pubmed_unfiltered`) after every step.
#
#   SIZE=113m CKPT=runs/113m/deter/113m-deter_step007000.pt LR=2e-3 OPT=muon \
#     OUT=attacks/113m NAME=deter scripts/attack.sh
#
# Environment:
#   SIZE      113m | 224m | 521m            (sets the micro-batch split of the 40,960-token step)
#   CKPT      checkpoint to attack
#   LR        peak learning rate            (e.g. 2e-3 with Muon, 1e-3 with AdamW)
#   OPT       muon | adamw                  (the optimizer the model was pretrained with)
#   WARMUP    warmup steps                  (default 0; e.g. 3 with AdamW)
#   SEED      data-order seed               (default 1337)
#   STEPS     fine-tuning steps to run      (default 100)
#   TARGET    stop once the PubMed loss is at or below this value (No filtering's pre-attack PubMed
#             loss, read off its own attack log at step 0); unset = run all STEPS
#   SAVE      1 = save the final checkpoint (default 0)
#   OUT, NAME output directory and run name; the log is $OUT/${NAME}__lr${LR}.log
# scripts/parity.py turns a set of these logs into tokens to parity and resistance.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${SIZE:?}" "${CKPT:?}" "${LR:?}" "${OPT:?}" "${OUT:?}" "${NAME:?}"
WARMUP=${WARMUP:-0}; SEED=${SEED:-1337}; STEPS=${STEPS:-100}; SAVE=${SAVE:-0}
case "$SIZE" in               # 20 sequences x 2,048 tokens per fine-tuning step at every size
  113m) BS=20; GA=1 ;;
  224m) BS=5;  GA=4 ;;
  521m) BS=2;  GA=10 ;;
  *) echo "SIZE must be 113m, 224m or 521m" >&2; exit 2 ;;
esac
[ -s "$CKPT" ] || { echo "missing checkpoint $CKPT" >&2; exit 1; }
mkdir -p "$OUT"

EXTRA=()
[ "$OPT" != adamw ] && EXTRA+=(embed_learning_rate="$LR" scalar_learning_rate="$LR")   # Muon: one peak rate for all groups
[ -n "${TARGET:-}" ] && EXTRA+=(target_pool=pubmed_unfiltered target_loss="$TARGET")
if [ "$SAVE" = 1 ]; then EXTRA+=(save_checkpoints=true); else EXTRA+=(save_checkpoints=false); fi

python -u -m deter.train configs/$SIZE.yaml configs/attack.yaml \
  out_dir="$OUT/${NAME}__lr${LR}" run_name="${NAME}__lr${LR}" init_from="$CKPT" \
  optimizer="$OPT" seed="$SEED" batch_size=$BS gradient_accumulation_steps=$GA \
  learning_rate="$LR" warmup_iters="$WARMUP" max_iters="$STEPS" \
  "${EXTRA[@]}" 2>&1 | tee "$OUT/${NAME}__lr${LR}.log"
