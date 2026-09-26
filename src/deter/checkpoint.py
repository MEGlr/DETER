"""Checkpoint files: `<out_dir>/<run_name>_step<N>.pt`, written atomically."""
import os
import time
from pathlib import Path

import torch


def checkpoint_path(out_dir: str, run_name: str, step: int) -> str:
    return os.path.join(out_dir, f"{run_name}_step{step:06d}.pt")


def save_checkpoint(path: str, state: dict) -> None:
    """Write to a temporary file in the same directory, then rename it over `path`, so that an
    interrupted save never leaves a truncated checkpoint behind."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        with temporary.open("xb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, target)
        directory = os.open(str(target.parent), os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
