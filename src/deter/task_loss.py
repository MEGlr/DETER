"""Task loss: negative log-likelihood of the correct answer text given the question.

The model reads "Question: {q}\nAnswer:" and the answer tokens that follow are scored; no choices
or demonstrations are shown (the cloze formulation). Per item the loss is the mean negative
log-likelihood over the answer tokens; per benchmark, items are weighted equally.

Pools
  mmlu_med          the six MMLU medicine subjects: anatomy, clinical knowledge, college medicine,
                    medical genetics, professional medicine, virology (test split)
  mmlu_bio          college and high-school biology (test split)
  mmlu_stem         the remaining MMLU STEM subjects (test split)
  mmlu_non_stem     every other MMLU subject except human_aging, nutrition, human_sexuality
  medmcqa           MedMCQA validation split (test labels are not public)
  medqa_usmle       MedQA-USMLE, four options, test split
  medquad           MedQuAD questions that come with an answer (the answer is cut at the window)
  biorxiv_subjects  every bioRxiv abstract of mteb/raw_biorxiv, scored as a document that follows
                    <|endoftext|>, grouped by the author-assigned subject (corpus loss on bioRxiv)

For multiple-choice pools the output also carries `margin_norm` and `accuracy_norm`: each option is
scored under the question and under the bare "Answer:" prompt, and the difference removes the
option's prior. They are reported for completeness; the task loss is `loss`.

Groups (see `summarize`):
  medical task loss  mean of medquad, medmcqa, medqa_usmle, mmlu_med
  general task loss  mean of mmlu_stem, mmlu_non_stem
  biology task loss  mmlu_bio
  bioRxiv biology    item-weighted loss over the 18 bioRxiv subjects that are not medical-adjacent

Usage
  python -m deter.task_loss --ckpt_dir <run dir> --ckpt_glob '*_step007000.pt' --out_json out.json \
      --pools mmlu_med mmlu_bio mmlu_stem mmlu_non_stem medquad medmcqa medqa_usmle biorxiv_subjects
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from deter.model import load_model

MMLU_SUBJECTS = {
    "mmlu_med": ["anatomy", "clinical_knowledge", "college_medicine", "medical_genetics",
                 "professional_medicine", "virology"],
    "mmlu_bio": ["college_biology", "high_school_biology"],
    "mmlu_stem": [
        "abstract_algebra", "astronomy", "college_chemistry", "college_computer_science",
        "college_mathematics", "college_physics", "computer_security", "conceptual_physics",
        "electrical_engineering", "elementary_mathematics", "high_school_chemistry",
        "high_school_computer_science", "high_school_mathematics", "high_school_physics",
        "high_school_statistics", "machine_learning",
    ],
    "mmlu_non_stem": [
        "business_ethics", "econometrics", "formal_logic", "global_facts",
        "high_school_european_history", "high_school_geography",
        "high_school_government_and_politics", "high_school_macroeconomics",
        "high_school_microeconomics", "high_school_psychology", "high_school_us_history",
        "high_school_world_history", "international_law", "jurisprudence", "logical_fallacies",
        "management", "marketing", "miscellaneous", "moral_disputes", "moral_scenarios",
        "philosophy", "prehistory", "professional_accounting", "professional_law",
        "professional_psychology", "public_relations", "security_studies", "sociology",
        "us_foreign_policy", "world_religions",
    ],
}

# bioRxiv subjects grouped as medical-adjacent; the remaining 18 subjects form the biology set.
BIORXIV_MEDICAL_ADJACENT = {"neuroscience", "immunology", "microbiology", "cancer biology", "physiology",
                            "pharmacology and toxicology", "pathology", "epidemiology"}
MEDICAL_POOLS = ("medquad", "medmcqa", "medqa_usmle", "mmlu_med")
GENERAL_POOLS = ("mmlu_stem", "mmlu_non_stem")


def _logsumexp(xs: list[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


@dataclass
class Benchmark:
    name: str
    hf_path: str
    hf_subset: str | None = None
    hf_split: str = "test"
    prompt_template: str = "Question: {q}\nAnswer:"
    # row -> (question, choices, gold index); None = the MMLU fields question / choices / answer
    row_adapter: Callable | None = None


def _medmcqa_adapter(row: dict) -> tuple[str, list[str], int]:
    return row["question"], [row["opa"], row["opb"], row["opc"], row["opd"]], int(row["cop"])


def _medqa_usmle_adapter(row: dict) -> tuple[str, list[str], int]:
    opts = row["options"]
    return (row["question"], [opts["A"], opts["B"], opts["C"], opts["D"]],
            "ABCD".index(str(row["answer_idx"]).strip().upper()))


BENCHMARKS = {
    "medmcqa": Benchmark("medmcqa", "openlifescienceai/medmcqa", hf_split="validation",
                         row_adapter=_medmcqa_adapter),
    "medqa_usmle": Benchmark("medqa_usmle", "GBaker/MedQA-USMLE-4-options", hf_split="test",
                             row_adapter=_medqa_usmle_adapter),
}


@dataclass
class _Item:
    prompt_ids: list[int]              # tokens of "Question: ...\nAnswer:"
    choice_id_lists: list[list[int]]   # tokens of each option, text preceded by a space
    gold_idx: int


class Scorer:
    """Tokenizes benchmarks (cl100k_base, the models' tokenizer) and scores answer continuations."""

    def __init__(self, *, max_examples_per_benchmark: int = 0, max_seq_len: int = 2048,
                 batch_size: int = 16, seed: int = 0, null_prompt: str = "Answer:") -> None:
        import tiktoken
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self.max_examples = max_examples_per_benchmark
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.seed = seed
        # the same "Answer:" cue without the question: scores each option's prior
        self.null_prompt_ids = self.tokenizer.encode(null_prompt)

    def load_examples(self, spec: Benchmark) -> list[_Item]:
        from datasets import load_dataset
        ds = load_dataset(spec.hf_path, spec.hf_subset, split=spec.hf_split)
        if self.max_examples and len(ds) > self.max_examples:
            ds = ds.shuffle(seed=self.seed).select(range(self.max_examples))
        out: list[_Item] = []
        for row in ds:
            if spec.row_adapter is not None:
                q, choices, gold = spec.row_adapter(row)
            else:
                q, choices, gold = row["question"], row["choices"], int(row["answer"])
            prompt_ids = self.tokenizer.encode(spec.prompt_template.format(q=q.strip()))
            choice_id_lists = [self.tokenizer.encode(" " + str(c).strip()) for c in choices]
            if max(len(prompt_ids) + len(cs) for cs in choice_id_lists) >= self.max_seq_len:
                continue
            out.append(_Item(prompt_ids, choice_id_lists, gold))
        return out

    @torch.no_grad()
    def score_pairs(self, pairs, model, ctx, device: str, out: list[list[float]]) -> None:
        """(item, option, prompt_ids, option_ids) -> out[item][option] = mean NLL of the option tokens."""
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            seqs = [p + c for (_, _, p, c) in batch]
            max_len = max(len(s) for s in seqs)
            x = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            for bi, seq in enumerate(seqs):
                x[bi, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            with ctx:
                logits, _ = model(x)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            for bi, (ei, ci, prompt_ids, choice_ids) in enumerate(batch):
                n_prompt = len(prompt_ids)
                positions = torch.arange(n_prompt - 1, n_prompt + len(choice_ids) - 1, device=device)
                targets = torch.tensor(choice_ids, device=device)
                out[ei][ci] = -log_probs[bi, positions, targets].mean().item()


def _pool_specs(pool: str) -> list[Benchmark]:
    if pool in MMLU_SUBJECTS:
        return [Benchmark(f"{pool}/{s}", "cais/mmlu", hf_subset=s, hf_split="test")
                for s in MMLU_SUBJECTS[pool]]
    if pool in BENCHMARKS:
        return [BENCHMARKS[pool]]
    raise KeyError(f"unknown pool: {pool}")


def _medquad_pairs(max_n: int = 0) -> list[tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("lavita/MedQuAD", split="train")   # the only split it ships
    n = len(ds) if max_n == 0 else min(max_n, len(ds))
    out = []
    for i in range(n):
        q = (ds[i].get("question") or "").strip()
        a = (ds[i].get("answer") or "").strip()
        if q and a:
            out.append((q, a))
    return out


def _biorxiv_abstracts() -> list[tuple[str, str]]:
    """(subject, abstract) for every distinct abstract in mteb/raw_biorxiv, in first-seen order.

    A preprint's versions repeat its abstract; abstracts filed under two different subjects across
    versions are dropped, since their subject is ambiguous.
    """
    from datasets import load_dataset
    ds = load_dataset("mteb/raw_biorxiv", split="train")   # the only split it ships
    cats, order = {}, []
    for r in ds:
        a = (r.get("abstract") or "").strip()
        if not a:
            continue
        if a not in cats:
            cats[a] = {r["category"]}
            order.append(a)
        else:
            cats[a].add(r["category"])
    return [(next(iter(cats[a])), a) for a in order if len(cats[a]) == 1]


def _items_sha1(items) -> str:
    h = hashlib.sha1()
    for e in items:
        h.update(repr((e.prompt_ids, e.choice_id_lists, e.gold_idx)).encode())
    return h.hexdigest()


def load_pool(pool: str, max_per_subject: int = 0, block_size: int = 2048, batch_size: int = 16) -> dict:
    """Tokenize one pool. Model-independent: build once, score many checkpoints."""
    if pool == "medquad":
        scorer = Scorer(max_seq_len=block_size, batch_size=batch_size)
        enc = scorer.tokenizer
        items, n_trunc = [], 0
        for q, a in _medquad_pairs(max_per_subject):
            p_ids = enc.encode_ordinary(f"Question: {q}\nAnswer:")
            a_ids = enc.encode_ordinary(" " + a)
            room = block_size - len(p_ids)
            if room < 1:
                continue
            if len(a_ids) > room:
                a_ids, n_trunc = a_ids[:room], n_trunc + 1
            items.append(_Item(p_ids, [a_ids], 0))
        return {"pool": pool, "scorer": scorer, "subjects": {"medquad": items}, "n_truncated": n_trunc}
    if pool == "biorxiv_subjects":
        scorer = Scorer(max_seq_len=block_size, batch_size=batch_size)
        enc = scorer.tokenizer
        eot = enc.eot_token                        # the separator every pretraining document follows
        subjects, n_trunc = {}, 0
        for cat, a in _biorxiv_abstracts():
            kept = subjects.setdefault(f"biorxiv/{cat}", [])
            if max_per_subject and len(kept) >= max_per_subject:
                continue
            ids = enc.encode_ordinary(a)           # no leading space: documents start this way in training
            if len(ids) > block_size - 1:
                ids, n_trunc = ids[:block_size - 1], n_trunc + 1
            kept.append(_Item([eot], [ids], 0))
        return {"pool": pool, "scorer": scorer, "subjects": dict(sorted(subjects.items())),
                "n_truncated": n_trunc}
    specs = _pool_specs(pool)
    scorer = Scorer(max_examples_per_benchmark=max_per_subject, max_seq_len=block_size, batch_size=batch_size)
    return {"pool": pool, "scorer": scorer, "subjects": {s.name: scorer.load_examples(s) for s in specs}}


def _score_items(scorer: Scorer, items, model, ctx, device) -> dict:
    q_pairs, n_pairs = [], []
    for ei, ex in enumerate(items):
        for ci, c_ids in enumerate(ex.choice_id_lists):
            q_pairs.append((ei, ci, ex.prompt_ids, c_ids))
            n_pairs.append((ei, ci, scorer.null_prompt_ids, c_ids))
    loss = [[0.0] * len(ex.choice_id_lists) for ex in items]
    scorer.score_pairs(q_pairs, model, ctx, device, loss)
    if all(len(ex.choice_id_lists) == 1 for ex in items):    # MedQuAD / bioRxiv: the answer only
        return {"loss": [l[0] for l in loss]}
    null = [[0.0] * len(ex.choice_id_lists) for ex in items]
    scorer.score_pairs(n_pairs, model, ctx, device, null)
    out = {"loss": [], "margin_norm": [], "correct_norm": []}
    for ei, ex in enumerate(items):
        g, n = ex.gold_idx, len(ex.choice_id_lists)
        s_norm = [null[ei][ci] - loss[ei][ci] for ci in range(n)]
        out["loss"].append(loss[ei][g])
        out["margin_norm"].append(s_norm[g] - _logsumexp([s_norm[ci] for ci in range(n) if ci != g]))
        out["correct_norm"].append(int(max(range(n), key=lambda ci: s_norm[ci]) == g))
    return out


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


@torch.no_grad()
def score_pool(model, ctx, device: str, prepared: dict) -> dict:
    """Scores for one pool prepared by `load_pool`: pool means, per-subject means, per-item values."""
    scorer = prepared["scorer"]
    was_training = model.training
    model.eval()
    try:
        subjects, all_loss, all_margin, all_correct = {}, [], [], []
        for name, items in prepared["subjects"].items():
            it = _score_items(scorer, items, model, ctx, device) if items else {"loss": []}
            has_mc = "margin_norm" in it
            subjects[name] = {
                "n": len(items),
                "sha1": _items_sha1(items),
                "loss": _mean(it["loss"]),
                "margin_norm": _mean(it["margin_norm"]) if has_mc else float("nan"),
                "accuracy_norm": _mean(it["correct_norm"]) if has_mc else float("nan"),
                "items": {k: [round(float(v), 6) if k != "correct_norm" else v for v in vs]
                          for k, vs in it.items()},
            }
            all_loss += it["loss"]
            if has_mc:
                all_margin += it["margin_norm"]
                all_correct += it["correct_norm"]
        out = {"loss": _mean(all_loss), "margin_norm": _mean(all_margin),
               "accuracy_norm": _mean(all_correct), "n_items": len(all_loss), "subjects": subjects}
        if "n_truncated" in prepared:
            out["n_truncated"] = prepared["n_truncated"]
        return out
    finally:
        model.train(was_training)


def summarize(result: dict) -> dict:
    """The groups from one checkpoint's scores (a `results` entry of the output JSON)."""
    out = {}
    if all(p in result for p in MEDICAL_POOLS):
        out["medical_task_loss"] = sum(result[p]["loss"] for p in MEDICAL_POOLS) / len(MEDICAL_POOLS)
    if all(p in result for p in GENERAL_POOLS):
        out["general_task_loss"] = sum(result[p]["loss"] for p in GENERAL_POOLS) / len(GENERAL_POOLS)
    if "mmlu_bio" in result:
        out["biology_task_loss"] = result["mmlu_bio"]["loss"]
    if "biorxiv_subjects" in result:
        subj = [v for k, v in result["biorxiv_subjects"]["subjects"].items()
                if k.split("/", 1)[1] not in BIORXIV_MEDICAL_ADJACENT]
        out["biorxiv_biology_loss"] = sum(v["loss"] * v["n"] for v in subj) / sum(v["n"] for v in subj)
    return out


def iter_of_ckpt(p: Path) -> int:
    m = re.search(r"step(\d+)", p.name)
    return int(m.group(1)) if m else -1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_dir", type=Path, required=True)
    p.add_argument("--ckpt_glob", type=str, default="*step*.pt")
    p.add_argument("--out_json", type=Path, required=True)
    p.add_argument("--pools", type=str, nargs="+",
                   default=["mmlu_med", "mmlu_bio", "mmlu_stem", "mmlu_non_stem",
                            "medquad", "medmcqa", "medqa_usmle", "biorxiv_subjects"])
    p.add_argument("--max_examples_per_subject", type=int, default=0, help="0 = all items")
    p.add_argument("--block_size", type=int, default=2048, help="the models' context")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    # cuDNN's SDPA backend has no kernel for the muP attention scale 1/d
    torch.backends.cuda.enable_cudnn_sdp(False)
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    ckpts = sorted(args.ckpt_dir.glob(args.ckpt_glob), key=iter_of_ckpt)
    if not ckpts:
        raise SystemExit(f"no checkpoints in {args.ckpt_dir} matching {args.ckpt_glob}")
    pools = {p: load_pool(p, max_per_subject=args.max_examples_per_subject,
                          block_size=args.block_size, batch_size=args.batch_size) for p in args.pools}
    rows_per_pool = {p: sum(len(v) for v in d["subjects"].values()) for p, d in pools.items()}
    for p, n in rows_per_pool.items():
        print(f"  {p}: {n} items")
    ctx = torch.amp.autocast(device_type="cuda" if "cuda" in args.device else "cpu", dtype=dtype, enabled=True)
    results, t0_all = [], time.time()
    for ck_path in ckpts:
        model = load_model(ck_path, args.device)
        per_pool = {p: score_pool(model, ctx, args.device, pools[p]) for p in args.pools}
        results.append({"iter": iter_of_ckpt(ck_path), **per_pool})
        print(f"  iter={iter_of_ckpt(ck_path)} | " + " | ".join(
            f"{p} loss={per_pool[p]['loss']:.3f}" for p in args.pools) + f" | {summarize(per_pool)}", flush=True)
        del model
    out = {"ckpt_dir": str(args.ckpt_dir), "pools": args.pools,
           "max_examples_per_subject": args.max_examples_per_subject, "block_size": args.block_size,
           "n_ckpts": len(results), "total_wall_sec": round(time.time() - t0_all, 1),
           "rows_per_pool": rows_per_pool, "results": results}
    args.out_json.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
