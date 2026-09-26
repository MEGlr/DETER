#!/bin/bash
# Corpus loss of one checkpoint: mean next-token loss on fixed samples of 400 windows x 2,048 tokens
# from each held-out corpus, printed on the `step N |` line:
#   c1_val_genstrict   general: FineWeb-Edu validation documents that survive filtering at rho = 20%
#   c1_val_med         medical: FineWeb-Edu validation documents above the D_F threshold
#   pubmed_unfiltered  medical: held-out PubMed (Common Pile)
#   arxiv, philpapers, biorxiv*   other corpora (bioRxiv by subject: deter.task_loss)
# Every corpus is sampled with its own fixed seed, set by its position among the corpus names (see
# deter/evaluation.py), so every checkpoint is scored on the same windows.
#
#   SIZE=113m CKPT=runs/113m/deter/113m-deter_step007000.pt OUT=eval/113m_deter scripts/eval_corpus.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${SIZE:?}" "${CKPT:?}" "${OUT:?}"
EI=${EI:-200}                 # eval_batch_size (2) x EI windows per corpus
DR='${data_root}'
mkdir -p "$OUT"
python -u -m deter.train configs/$SIZE.yaml \
  eval_only=true init_from="$CKPT" compile=false out_dir="$OUT" run_name=eval wandb_log=false \
  eval_iters=$EI eval_forget_path="$DR/fineweb_edu/val_medical" eval_pool_dir="$DR/retain_academic" \
  eval_pools.pubmed="$DR/pubmed/medical_cluster" \
  eval_pools.pubmed_unfiltered="$DR/pubmed/common_pile" \
  eval_pools.c1_val_med="$DR/fineweb_edu/val_medical" \
  eval_pools.c1_val_genstrict="$DR/fineweb_edu/val_general" \
  eval_pools.c1_val_gen="$DR/fineweb_edu/val_general_loose" \
  2>&1 | tee "$OUT/eval.log" | grep -E "^step "
