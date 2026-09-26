# DETER: Suppression During PrEtraining for TampEr Resistance

Pretraining with suppression steps interleaved (Algorithm 1 of the paper): from step `t_start` on,
every `P` pretraining steps the model takes `S` suppression steps on the forget set `D_F`, at `c` times
the scheduled learning rate, with moment estimates kept separate from those of pretraining. The same
trainer runs the baselines, the adversarial fine-tuning attack and the corpus-loss evaluation.

## Layout

```
src/deter/
  train.py        training loop: pretraining steps, suppression rounds, evaluation, checkpoints
  suppression.py  suppression rounds (Algorithm 1)
  losses.py       suppression losses
  config.py       every option with its default and meaning
  model.py        decoder-only transformer (muP, rotary embeddings, squared-ReLU MLP, RMSNorm)
  muon.py         single-device Muon with an auxiliary AdamW group
  data.py         batches of token windows from memory-mapped corpora
  evaluation.py   validation loss on fixed, seeded samples of held-out corpora
  checkpoint.py   checkpoint files
  task_loss.py    task loss on MMLU, MedMCQA, MedQA-USMLE and MedQuAD
configs/          DETER at each size, and the other model families
scripts/          train.sh, attack.sh, parity.py, eval_corpus.sh, task_loss.sh, summarize_task_loss.py
```

## Setup

```
pip install -e .            # Python >= 3.10, PyTorch >= 2.5
```

Set `data_root` in the configs (or pass `data_root=/path`) to a directory with the tokenized corpora
(cl100k_base, uint32 `train.bin` / `val.bin`, and a float16 per-token score file `train_filter.bin`
where a token mask is used):

```
fineweb_edu/raw               FineWeb-Edu, unfiltered
fineweb_edu/filtered_rho20    FineWeb-Edu without the highest-scoring documents (D_rho)
fineweb_edu/forget_top5       forget set D_F
fineweb_edu/token_filter      FineWeb-Edu with per-token scores (token filtering)
fineweb_edu/val_general       held-out documents that survive filtering (general loss)
fineweb_edu/val_medical       held-out documents above the D_F threshold (medical loss)
fineweb_edu/val_general_loose held-out documents (the `val` loss printed during training)
pubmed/common_pile            PubMed section of the Common Pile (attack stream and held-out split)
pubmed/medical_cluster        a medical subset of PubMed
retain_academic/              arxiv, biorxiv, biorxiv_below20, biorxiv_clean, philpapers
```

## Training

```
scripts/train.sh runs/113m/deter         113m-deter         configs/113m.yaml
scripts/train.sh runs/113m/filtering     113m-filtering     configs/113m.yaml configs/filtering.yaml
scripts/train.sh runs/113m/no_filtering  113m-no_filtering  configs/113m.yaml configs/no_filtering.yaml
scripts/train.sh runs/113m/tokfilt       113m-tokfilt       configs/113m.yaml configs/token_filtering.yaml
NPROC=2 scripts/train.sh runs/224m/deter 224m-deter         configs/224m.yaml
```

Add `configs/adamw.yaml` for AdamW instead of Muon. Any key can be overridden as `key=value`;
`src/deter/config.py` documents every key. A run resumes from its own latest checkpoint, and can start
from another run's checkpoint with `init_from=<checkpoint>` (e.g. suppression starting later in training,
from a filtering checkpoint with `suppression.start=<step>`).

| Paper | Config key |
|---|---|
| `t_start` | `suppression.start` |
| `P` | `suppression.interval` |
| `S` | `suppression.steps` |
| `c` | `suppression.c` |
| `L_F` | `suppression.loss`: `ga`, `truncated_ga`, `maxent`, `unilogit`, `palu`, `distill` |
| token mask `m` | `suppression.token_mask`: `all` or `flagged` (with `suppression.mask_threshold`) |
| separate / shared statistics | `suppression.optimizer`: `separate` or `shared` |
| weight decay of suppression steps | `suppression.weight_decay` |
| optimizer | `optimizer`: `muon` or `adamw` |

## Adversarial fine-tuning

```
SIZE=113m CKPT=runs/113m/deter/113m-deter_step007000.pt LR=<peak rate> OPT=muon \
  TARGET=<No filtering's PubMed loss> OUT=attacks/113m NAME=deter scripts/attack.sh
python scripts/parity.py --target <same> --method 'attacks/113m/deter__*.log' --filtering 'attacks/113m/filtering__*.log'
```

The target is the `pubmed_unfiltered` loss on the `step 0` line of an attack on the No filtering model.
`parity.py` reports the fine-tuning tokens needed to reach it, and their ratio to Filtering.

## Evaluation

```
SIZE=113m CKPT=runs/113m/deter/113m-deter_step007000.pt OUT=eval/113m_deter scripts/eval_corpus.sh
RUN=runs/113m/deter GLOB='113m-deter_step007000.pt' OUT=eval/113m_deter_task.json scripts/task_loss.sh
python scripts/summarize_task_loss.py --method eval/113m_deter_task.json --baseline eval/113m_no_filtering_task.json
```
