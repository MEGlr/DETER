"""Pretraining with interleaved suppression steps (DETER), and the baselines, attack and evaluation.

    python -m deter.train configs/113m.yaml [overlay.yaml ...] [key=value ...]
    torchrun --standalone --nproc-per-node=N -m deter.train configs/113m.yaml ...

The same script trains the baselines (suppression.enabled: false, on the unfiltered or the filtered
corpus) and token filtering (token_filter_threshold), runs the adversarial fine-tuning attack
(init_from + init_weights_only, on PubMed, until target_pool reaches target_loss), and evaluates a
checkpoint (eval_only). scripts/ has the commands for each.
"""
import dataclasses
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from deter.checkpoint import checkpoint_path, save_checkpoint
from deter.config import TrainConfig, load_config
from deter.data import TokenLoader
from deter.evaluation import Evaluator, corpora, format_losses
from deter.model import GPT, HIDDEN_TOKEN_ID, VOCAB_SIZE, GPTConfig, model_args_from_checkpoint, strip_compile_prefix
from deter.suppression import Suppression


def get_lr(cfg: TrainConfig, base_lr: float, step: int) -> float:
    """Linear warmup over warmup_iters, then cosine decay to min_lr at lr_decay_iters (or constant)."""
    if step < cfg.warmup_iters:
        return base_lr * (step + 1) / (cfg.warmup_iters + 1)
    if cfg.lr_schedule == "constant":
        return base_lr
    if step > cfg.lr_decay_iters:
        return cfg.min_lr
    decay_ratio = (step - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (base_lr - cfg.min_lr)


def checkpoint_due(cfg: TrainConfig, step: int) -> bool:
    if not cfg.save_checkpoints or step == 0:
        return False
    if cfg.checkpoint_interval > 0 and step % cfg.checkpoint_interval == 0:
        return True
    return (cfg.checkpoint_dense_interval > 0 and step <= cfg.checkpoint_dense_until
            and step % cfg.checkpoint_dense_interval == 0)


def main(argv: list[str] | None = None) -> None:
    cfg = load_config(sys.argv[1:] if argv is None else argv)

    # ---- distributed setup --------------------------------------------------------------------
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        # Evaluation and checkpointing run on rank 0 while the other ranks wait: allow them 2 hours.
        dist.init_process_group(backend=cfg.backend, timeout=timedelta(hours=2))
        rank, world_size, local_rank = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
    else:
        rank, world_size, device = 0, 1, cfg.device
    is_master = rank == 0
    assert cfg.gradient_accumulation_steps % world_size == 0
    grad_accum = cfg.gradient_accumulation_steps // world_size
    if is_master:
        os.makedirs(cfg.out_dir, exist_ok=True)
        print(OmegaConf.to_yaml(OmegaConf.structured(cfg)), flush=True)
        print(f"tokens per step: {grad_accum * world_size * cfg.batch_size * cfg.block_size:,}", flush=True)

    torch.manual_seed(cfg.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_cudnn_sdp(False)   # cuDNN attention rejects the muP scale 1/d on some shapes
    device_type = "cuda" if "cuda" in device else "cpu"
    ctx = (nullcontext() if device_type == "cpu"
           else torch.amp.autocast(device_type=device_type, dtype=getattr(torch, cfg.dtype)))

    # ---- model ----------------------------------------------------------------------------------
    model_args = dict(n_layer=cfg.n_layer, n_head=cfg.n_head, n_embd=cfg.n_embd, block_size=cfg.block_size,
                      vocab_size=VOCAB_SIZE, mup_width_multiplier=cfg.n_embd / cfg.mup_base_width)
    checkpoint = None
    if cfg.init_from:
        checkpoint = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        if model_args_from_checkpoint(checkpoint) != model_args:
            raise ValueError(f"{cfg.init_from} holds a model with {model_args_from_checkpoint(checkpoint)}, "
                             f"the config describes {model_args}")
    model = GPT(GPTConfig(**model_args))
    if checkpoint is not None:
        model.load_state_dict(strip_compile_prefix(checkpoint["model"]))
    model.to(device)
    if is_master:
        print(f"model: {model.get_num_params():,} parameters"
              + (f", from {cfg.init_from} (step {checkpoint['iter_num']})" if checkpoint else ""), flush=True)

    if cfg.eval_only:
        if is_master:
            losses = Evaluator(cfg, device, ctx).evaluate(model)
            print(format_losses(f"step {checkpoint['iter_num']}", losses), flush=True)
        if ddp:
            dist.destroy_process_group()
        return

    optimizer = model.configure_optimizers(cfg.weight_decay, cfg.learning_rate, cfg.embed_learning_rate,
                                           cfg.scalar_learning_rate, (cfg.beta1, cfg.beta2), device_type,
                                           cfg.optimizer)
    forward_model = model
    if cfg.compile:
        import torch._dynamo as dynamo
        # Each forward variant (grad mode, batch shape) is its own graph: raise dynamo's cache limits.
        dynamo.config.cache_size_limit = 256
        dynamo.config.accumulated_cache_size_limit = 512
        if ddp:
            dynamo.config.optimize_ddp = False   # dynamo's DDP graph splitter fails on symbolic shapes
        forward_model = torch.compile(model)
    # broadcast_buffers=False: the only buffers (the rotary tables) are constants.
    train_model = DDP(forward_model, device_ids=[local_rank], broadcast_buffers=False) if ddp else forward_model

    # ---- data, evaluation, suppression ----------------------------------------------------------
    base_seed = cfg.seed + 10_000 * rank   # each rank draws its own batches
    train_loader = TokenLoader(cfg.data_path, "train", cfg.block_size, cfg.batch_size, device,
                               seed=base_seed + 1, mask_threshold=cfg.token_filter_threshold,
                               range_end=cfg.data_range_end, without_replacement=cfg.data_without_replacement)
    if cfg.target_pool is not None and cfg.target_pool not in [name for name, _, _ in corpora(cfg)]:
        raise ValueError(f"target_pool {cfg.target_pool!r} is not an evaluation corpus")
    evaluator = Evaluator(cfg, device, ctx) if is_master else None
    suppression = None
    if cfg.suppression.enabled:
        if ddp and cfg.suppression.optimizer == "shared":
            raise ValueError("suppression.optimizer=shared needs a single GPU: the rounds run on rank 0 "
                             "only, so the ranks' pretraining optimizers would diverge")
        suppression = Suppression(cfg, model, forward_model, optimizer, device, ctx, is_master=is_master,
                                  seed=base_seed)

    # ---- resume ---------------------------------------------------------------------------------
    step, tokens_seen, wandb_id = 0, 0, None
    if checkpoint is not None and not cfg.init_weights_only:
        if "train_loader" not in checkpoint:
            raise ValueError(f"{cfg.init_from} was written by an earlier version of this trainer: only its "
                             "weights can be used (init_weights_only=true)")
        # The optimizer continues with the checkpoint's settings: they must be the config's.
        keys = ["optimizer", "learning_rate", "weight_decay", "beta1", "beta2"]
        keys += ["embed_learning_rate", "scalar_learning_rate"] if cfg.optimizer == "muon" else []
        differ = {k: (checkpoint["config"][k], getattr(cfg, k)) for k in keys
                  if checkpoint["config"][k] != getattr(cfg, k)}
        if differ:
            raise ValueError(f"{cfg.init_from} has other optimizer settings (checkpoint, config): {differ}")
        step, tokens_seen = checkpoint["iter_num"], checkpoint["tokens_seen"]
        optimizer.load_state_dict(checkpoint["optimizer"])
        train_loader.load_state_dict(checkpoint["train_loader"])
        if ddp and not is_master:
            train_loader.reseed(base_seed + 1_000_003 * step + 1)   # only rank 0's stream was saved
        if suppression is not None and checkpoint["suppression"] is not None:
            suppression.load_state_dict(checkpoint["suppression"])
        if checkpoint["config"]["run_name"] == cfg.run_name:
            wandb_id = checkpoint["wandb_run_id"]
    del checkpoint
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])   # the base rate of the schedule

    wandb = None
    if cfg.wandb_log and is_master:
        import wandb
        wandb.init(project=cfg.wandb_project, name=cfg.run_name, config=dataclasses.asdict(cfg),
                   id=wandb_id, resume="allow" if wandb_id else None)
        wandb.define_metric("step")
        wandb.define_metric("*", step_metric="step")   # a resumed run logs steps its first life already did

    def log(metrics: dict, step: int) -> None:
        if wandb:
            wandb.log({"step": step, **metrics})

    def save(step: int) -> str:
        path = checkpoint_path(cfg.out_dir, cfg.run_name, step)
        save_checkpoint(path, {
            "model": model.state_dict(),
            "model_args": model_args,
            "optimizer": optimizer.state_dict(),
            "iter_num": step,
            "tokens_seen": tokens_seen,
            "train_loader": train_state,
            "suppression": suppression.state_dict() if suppression is not None else None,
            "config": dataclasses.asdict(cfg),
            "wandb_run_id": wandb.run.id if wandb else None,
        })
        return path

    # The data stream is saved as it was before the prefetched batch, so a resumed run draws that batch again.
    train_state = None

    def next_train_batch():
        nonlocal train_state
        train_state = train_loader.state_dict()
        x, x_mask, y, y_mask = train_loader.next_batch()
        if cfg.token_filter_threshold is not None:
            # token filtering: flagged tokens become <|hidden|> and flagged targets carry no loss
            x[x_mask] = HIDDEN_TOKEN_ID
            y[y_mask] = HIDDEN_TOKEN_ID
        return x, y, y_mask

    # ---- training loop --------------------------------------------------------------------------
    x, y, y_mask = next_train_batch()
    target_reached = False
    t0, local_step, running_mfu = time.time(), 0, -1.0
    while step < cfg.max_iters and not target_reached:
        for group in optimizer.param_groups:
            group["lr"] = get_lr(cfg, group["initial_lr"], step) * group["lr_scale"]

        # evaluation and checkpoints, on rank 0
        eval_due = cfg.eval_interval > 0 and step % cfg.eval_interval == 0
        save_due = checkpoint_due(cfg, step)
        if is_master and eval_due:
            losses = evaluator.evaluate(forward_model)
            print(format_losses(f"step {step}", losses), flush=True)
            if cfg.target_pool is not None and losses[cfg.target_pool] <= cfg.target_loss:
                print(f"[target] {cfg.target_pool} {losses[cfg.target_pool]:.4f} <= {cfg.target_loss}: "
                      "stopping after this step", flush=True)
                target_reached = True
            log({f"val/{name}": loss for name, loss in losses.items()}, step)
        if is_master and save_due:
            print(f"saved {save(step)}", flush=True)
        if ddp and (eval_due or save_due):
            dist.barrier()
            if eval_due and cfg.target_pool is not None:
                flag = torch.tensor([int(target_reached)], device=device)
                dist.broadcast(flag, src=0)
                target_reached = bool(flag.item())

        # suppression round, before this step's pretraining update
        if suppression is not None:
            if suppression.setup_due(step):
                suppression.setup(step)
            elif suppression.round_due(step):
                metrics = suppression.run_round(step, [group["lr"] for group in optimizer.param_groups])
                if ddp:   # the round ran on rank 0 only: send its weights to every rank
                    for tensor in [*model.parameters(), *model.buffers()]:
                        dist.broadcast(tensor.data, src=0)
                if metrics is not None:
                    print(f"[suppression] step {step} | forget loss {metrics['forget_loss']:.4f} "
                          f"({metrics['forget_tokens']:,} tokens)"
                          + (f" | retain KL {metrics['retain_loss']:.4f}" if "retain_loss" in metrics else "")
                          + f" | lr {metrics['lr']:.3e} | grad norm {metrics['grad_norm']:.3f}", flush=True)
                    with open(os.path.join(cfg.out_dir, "suppression.jsonl"), "a") as f:
                        f.write(json.dumps({"step": step, **metrics}) + "\n")
                    log({f"suppression/{k}": v for k, v in metrics.items()}, step)

        # pretraining step, with gradient accumulation over micro-batches
        for micro_step in range(grad_accum):
            if ddp:   # all-reduce the gradients on the last micro-batch only
                train_model.require_backward_grad_sync = micro_step == grad_accum - 1
            with ctx:
                _, loss = train_model(x, y, y_mask)
                loss = loss / grad_accum
            # tokens that carry loss (under token filtering, the unflagged ones)
            n_tokens = int((~y_mask).sum()) if cfg.token_filter_threshold is not None else y.numel()
            tokens_seen += n_tokens * world_size
            x, y, y_mask = next_train_batch()   # fetch the next batch while the GPU works
            loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip,
                                                   error_if_nonfinite=True).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        t1 = time.time()
        dt, t0 = t1 - t0, t1
        if is_master and step % cfg.log_interval == 0:
            lossf = loss.item() * grad_accum   # the last micro-batch's loss
            if local_step >= 5:
                mfu = model.estimate_mfu(cfg.batch_size * grad_accum, dt)
                running_mfu = mfu if running_mfu < 0 else 0.9 * running_mfu + 0.1 * mfu
            print(f"iter {step} | loss {lossf:.4f} | tokens {tokens_seen:,} | {dt * 1000:.1f}ms | "
                  f"mfu {running_mfu * 100:.2f}%", flush=True)
            log({"train/loss": lossf, "train/lr": optimizer.param_groups[0]["lr"], "train/grad_norm": grad_norm,
                 "train/tokens_seen": tokens_seen}, step)
        step += 1
        local_step += 1

    # final evaluation and checkpoint (a run that was already complete keeps its checkpoint)
    if is_master:
        losses = evaluator.evaluate(forward_model)
        print(format_losses(f"final step {step}", losses), flush=True)
        log({f"val/{name}": loss for name, loss in losses.items()}, step)
        saved = f", saved {save(step)}" if cfg.save_checkpoints and local_step > 0 else ""
        print(f"training complete at {tokens_seen:,} tokens{saved}", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
