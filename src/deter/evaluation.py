"""Validation loss on fixed samples of held-out corpora.

Each corpus contributes eval_iters x eval_batch_size random windows of its val.bin, drawn once from
a seed fixed by the corpus's position, so every evaluation of every model scores the same windows:
  seed 0      "val"     the pretraining distribution (eval_path, default data_path)
  seed 1      "forget"  held-out forget-set documents (eval_forget_path)
  seed 2, ... the subdirectories of eval_pool_dir in name order, then the eval_pools in name order
Renaming, adding or removing a corpus (a subdirectory of eval_pool_dir included) changes the seeds of
the corpora after it: keep the corpora and their names to score the same windows across runs.
"""
from pathlib import Path

import torch

from deter.config import TrainConfig
from deter.data import sample_eval_batches


def corpora(cfg: TrainConfig) -> list[tuple[str, str, int]]:
    """(name, directory, seed) of every evaluation corpus."""
    out = [("val", cfg.eval_path or cfg.data_path, 0)]
    if cfg.eval_forget_path:
        out.append(("forget", cfg.eval_forget_path, 1))
    pool_dir = []
    if cfg.eval_pool_dir:
        pool_dir = [(d.name, str(d)) for d in sorted(Path(cfg.eval_pool_dir).iterdir())
                    if d.is_dir() and (d / "val.bin").exists()]
    pools = pool_dir + sorted(cfg.eval_pools.items())
    out += [(name, path, 2 + i) for i, (name, path) in enumerate(pools)]
    names = [name for name, _, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"evaluation corpora need distinct names, got {names}")
    return out


class Evaluator:

    def __init__(self, cfg: TrainConfig, device: str, ctx) -> None:
        self.device = device
        self.ctx = ctx
        self.batches = {}
        for name, path, seed in corpora(cfg):
            self.batches[name] = sample_eval_batches(path, cfg.eval_iters, cfg.eval_batch_size,
                                                     cfg.block_size, seed)
            print(f"[eval] {name}: {path}", flush=True)

    def _to_device(self, t: torch.Tensor) -> torch.Tensor:
        if "cuda" in self.device:
            return t.pin_memory().to(self.device, non_blocking=True)
        return t.to(self.device)

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module) -> dict[str, float]:
        """Mean loss per corpus."""
        model.eval()
        out = {}
        for name, batches in self.batches.items():
            losses = torch.zeros(len(batches))
            for k, (x, y) in enumerate(batches):
                x, y = self._to_device(x), self._to_device(y)
                with self.ctx:
                    _, loss = model(x, y, torch.zeros_like(y, dtype=torch.bool))
                losses[k] = loss.item()
            out[name] = losses.mean().item()
        model.train()
        return out


def format_losses(prefix: str, losses: dict[str, float]) -> str:
    """One log line, e.g. `step 250 | val 3.9120 | forget 4.3021 | pubmed 3.8812 | ...`."""
    return " | ".join([prefix] + [f"{name} {loss:.4f}" for name, loss in losses.items()])
