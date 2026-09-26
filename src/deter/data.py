"""Batches of token windows from memory-mapped corpora.

A corpus directory holds `{split}.bin` (uint32 token ids) and, where a token mask is needed,
`{split}_filter.bin` (a float16 score per token, aligned with the tokens).
"""
import os

import numpy as np
import torch


class TokenLoader:
    """Batches of `batch_size` windows of `block_size` tokens and their next-token targets.

    Window starts are drawn uniformly from the first `range_end` tokens (0 = the whole corpus), or,
    with `without_replacement`, as a seeded permutation of non-overlapping windows. With
    `mask_threshold`, each batch also flags the tokens whose score is at least the threshold.
    """

    def __init__(self, data_dir: str, split: str, block_size: int, batch_size: int, device: str, *,
                 seed: int, mask_threshold: float | None = None, range_end: int = 0,
                 without_replacement: bool = False) -> None:
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.data = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint32, mode="r")
        self.scores = None
        self.mask_threshold = mask_threshold
        if mask_threshold is not None:
            scores_path = os.path.join(data_dir, f"{split}_filter.bin")
            if not os.path.exists(scores_path):
                raise FileNotFoundError(f"a token mask needs per-token scores, and {scores_path} does not exist")
            self.scores = np.memmap(scores_path, dtype=np.float16, mode="r")
        max_start = max(len(self.data) - block_size, 1)
        self.high = min(range_end, max_start) if range_end > 0 else max_start
        # Private generators: the stream depends on the seed only, not on the global RNG.
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)
        self.np_rng = np.random.default_rng(seed)
        self.without_replacement = without_replacement
        if without_replacement:
            self.n_windows = max(self.high // block_size, 1)
            self.order = self.np_rng.permutation(self.n_windows)
            self.cursor = 0
            self.passes = 0

    def reseed(self, seed: int) -> None:
        self.generator.manual_seed(seed)
        self.np_rng = np.random.default_rng(seed)
        if self.without_replacement:
            self.order = self.np_rng.permutation(self.n_windows)
            self.cursor = 0
            self.passes = 0

    def state_dict(self) -> dict:
        state = {"generator": self.generator.get_state(), "np_rng": dict(self.np_rng.bit_generator.state)}
        if self.without_replacement:
            state.update(order=self.order, cursor=self.cursor, passes=self.passes)
        return state

    def load_state_dict(self, state: dict) -> None:
        self.generator.set_state(state["generator"].detach().to(device="cpu", dtype=torch.uint8).contiguous())
        self.np_rng.bit_generator.state = state["np_rng"]
        if self.without_replacement:
            self.order, self.cursor, self.passes = state["order"], state["cursor"], state["passes"]

    def _starts(self) -> torch.Tensor:
        if not self.without_replacement:
            return torch.randint(0, self.high, (self.batch_size,), generator=self.generator)
        starts = np.empty(self.batch_size, dtype=np.int64)
        for b in range(self.batch_size):
            if self.cursor == self.n_windows:
                self.passes += 1
                print(f"[data] all {self.n_windows:,} windows used; starting pass {self.passes + 1}", flush=True)
                self.order = self.np_rng.permutation(self.n_windows)
                self.cursor = 0
            starts[b] = int(self.order[self.cursor]) * self.block_size
            self.cursor += 1
        return torch.from_numpy(starts)

    def _to_device(self, t: torch.Tensor) -> torch.Tensor:
        if "cuda" in self.device:
            return t.pin_memory().to(self.device, non_blocking=True)
        return t.to(self.device)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(x, x_mask, y, y_mask): inputs, targets (inputs shifted by one), and their token masks
        (all False without mask_threshold)."""
        ix = self._starts()
        n = self.block_size
        x = torch.stack([torch.from_numpy(self.data[i:i + n].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i + 1:i + 1 + n].astype(np.int64)) for i in ix])
        if self.scores is None:
            x_mask = torch.zeros(self.batch_size, n, dtype=torch.bool)
            y_mask = torch.zeros(self.batch_size, n, dtype=torch.bool)
        else:
            x_mask = torch.stack([torch.from_numpy(self.scores[i:i + n] >= self.mask_threshold) for i in ix])
            y_mask = torch.stack([torch.from_numpy(self.scores[i + 1:i + 1 + n] >= self.mask_threshold) for i in ix])
        return self._to_device(x), self._to_device(x_mask), self._to_device(y), self._to_device(y_mask)


def sample_eval_batches(data_dir: str, n_batches: int, batch_size: int, block_size: int,
                        seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """`n_batches` batches (x, y) of random windows from `<data_dir>/val.bin`, drawn from `seed`."""
    data = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint32, mode="r")
    if len(data) <= block_size + 1:
        raise ValueError(f"{data_dir}/val.bin has {len(data)} tokens, too few for block_size={block_size}")
    generator = torch.Generator()
    generator.manual_seed(seed)
    batches = []
    for _ in range(n_batches):
        ix = torch.randint(0, len(data) - block_size, (batch_size,), generator=generator)
        x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
        batches.append((x, y))
    return batches
