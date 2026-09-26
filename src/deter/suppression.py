"""Suppression rounds interleaved with pretraining (Algorithm 1 of the paper).

Suppression is set up (and a teacher taken) at the first step at or after t_start; at or after
teacher_step for a past-self teacher; at the run's first step for a fixed teacher. From then on, a
round runs before the pretraining step at every later step that is a multiple of P and at or after
t_start (e.g. with t_start = 0 and P = 50, at steps 50, 100, ...). A round
takes S suppression steps; each one draws a fresh batch from the forget set D_F and minimizes the
forget loss L_F on the selected tokens, at c times the scheduled pretraining learning rate of each
parameter group, with weight decay suppression.weight_decay (by default the pretraining one). The
steps use their own moment estimates (optimizer: separate) or the pretraining optimizer's
(optimizer: shared).

loss: distill minimizes KL(model || teacher) toward a teacher: a snapshot of the model itself (its
past self, taken at teacher_step and optionally refreshed every teacher_refresh steps) or a fixed
checkpoint (teacher). With retain_weight > 0, every step after the first also minimizes
KL(model before the round || model) on a retain batch drawn once per round.

Under DDP the rounds run on the master rank only; the trainer then broadcasts its parameters.
"""
import copy
import math

import torch

from deter import losses
from deter.config import TrainConfig
from deter.data import TokenLoader
from deter.model import GPT, load_model


class Suppression:

    def __init__(self, cfg: TrainConfig, model: GPT, forward_model: torch.nn.Module,
                 pretrain_optimizer: torch.optim.Optimizer, device: str, ctx, *, is_master: bool,
                 seed: int) -> None:
        """`model` is the bare GPT; `forward_model` runs its forward passes (the compiled model)."""
        self.cfg = cfg.suppression
        self.compile = cfg.compile
        self.grad_clip = cfg.grad_clip
        self.model = model
        self.forward_model = forward_model
        self.device = device
        self.ctx = ctx
        self.is_master = is_master
        s = self.cfg
        # Suppression is set up (and a teacher taken) at the first step >= setup_step; rounds follow
        # strictly after it. A fixed teacher is loaded when the run begins.
        if s.loss == "distill" and s.teacher is not None:
            self.setup_step = 0
        elif s.loss == "distill" and s.teacher_step is not None:
            self.setup_step = s.teacher_step
        else:
            self.setup_step = s.start
        self.setup_at = None       # the step at which suppression was set up (or the teacher last refreshed)
        self.teacher = None
        if not is_master:
            return
        self.forget_loader = TokenLoader(
            s.forget_path, "train", cfg.block_size, s.batch_size, device, seed=seed + 3,
            mask_threshold=s.mask_threshold if s.token_mask == "flagged" else None)
        self.retain_loader = None
        if s.retain_weight > 0:
            self.retain_loader = TokenLoader(s.retain_path, "train", cfg.block_size, s.batch_size, device,
                                             seed=seed + 4)
        if s.optimizer == "shared":
            self.optimizer = pretrain_optimizer
        else:
            self.optimizer = model.configure_optimizers(
                cfg.weight_decay, cfg.learning_rate, cfg.embed_learning_rate, cfg.scalar_learning_rate,
                (cfg.beta1, cfg.beta2), "cuda" if "cuda" in device else "cpu", cfg.optimizer)

    # ---- schedule (every rank) ----------------------------------------------------------------

    def setup_due(self, step: int) -> bool:
        return self.setup_at is None and step >= self.setup_step

    def setup(self, step: int) -> None:
        self.setup_at = step
        if self.is_master and self.cfg.loss == "distill":
            self._set_teacher(self._load_teacher())
            source = self.cfg.teacher or f"the model at step {step}"
            print(f"[suppression] teacher: {source}", flush=True)

    def round_due(self, step: int) -> bool:
        return (self.setup_at is not None and step > self.setup_at and step >= self.cfg.start
                and step % self.cfg.interval == 0)

    def run_round(self, step: int, lrs: list[float]) -> dict | None:
        """One round. `lrs` are the pretraining optimizer's scheduled learning rates, one per
        parameter group. Returns the round's metrics on the master rank."""
        metrics = self._suppress(lrs) if self.is_master else None
        refresh = self.cfg.teacher_refresh
        if refresh > 0 and step - self.setup_at >= refresh:
            self.setup_at = step
            if self.is_master:
                self.teacher_module.load_state_dict(self.model.state_dict())
        return metrics

    # ---- checkpoints --------------------------------------------------------------------------

    def state_dict(self) -> dict:
        """Master rank only."""
        s = self.cfg
        return {
            "setup_at": self.setup_at,
            "forget_loader": self.forget_loader.state_dict(),
            "retain_loader": self.retain_loader.state_dict() if self.retain_loader else None,
            "optimizer": self.optimizer.state_dict() if s.optimizer == "separate" else None,
            # A past-self teacher is saved; a fixed teacher is reloaded from its checkpoint.
            "teacher": (self.teacher_module.state_dict()
                        if self.teacher is not None and s.teacher is None else None),
        }

    def load_state_dict(self, state: dict) -> None:
        self.setup_at = state["setup_at"]
        if not self.is_master:
            return
        self.forget_loader.load_state_dict(state["forget_loader"])
        if self.retain_loader is not None:
            self.retain_loader.load_state_dict(state["retain_loader"])
        if self.cfg.optimizer == "separate":
            self.optimizer.load_state_dict(state["optimizer"])
        if self.cfg.loss == "distill" and self.setup_at is not None:
            self._set_teacher(self._load_teacher(state["teacher"]))

    # ---- teacher ------------------------------------------------------------------------------

    def _load_teacher(self, weights: dict | None = None) -> GPT:
        if self.cfg.teacher is not None:
            teacher = load_model(self.cfg.teacher, self.device)
            if teacher.config.vocab_size != self.model.config.vocab_size:
                raise ValueError("the teacher and the model must share the vocabulary")
            if teacher.config.block_size < self.model.config.block_size:
                raise ValueError("the teacher's context is shorter than the training windows")
            return teacher
        teacher = copy.deepcopy(self.model)
        if weights is not None:
            teacher.load_state_dict(weights)
        return teacher

    def _set_teacher(self, teacher: GPT) -> None:
        teacher.eval().requires_grad_(False)
        self.teacher_module = teacher
        self.teacher = torch.compile(teacher) if self.compile else teacher

    # ---- one round (master rank) --------------------------------------------------------------

    def _chunks(self, n: int) -> list[slice]:
        micro = self.cfg.micro_batch
        return [slice(i * micro, (i + 1) * micro) for i in range(max(math.ceil(n / micro), 1))]

    def _suppress(self, lrs: list[float]) -> dict:
        s = self.cfg
        x, _, y, y_mask = self.forget_loader.next_batch()
        reference = None
        if self.retain_loader is not None:
            retain_x = self.retain_loader.next_batch()[0]
            reference = self._reference_logprobs(retain_x)
        metrics = {}
        for k in range(s.steps):
            self.optimizer.zero_grad(set_to_none=True)
            if k > 0:
                x, _, y, y_mask = self.forget_loader.next_batch()
            metrics["forget_loss"], metrics["forget_tokens"] = self._forget_backward(x, y, y_mask)
            # At the first step the model still equals the reference: the retain KL and its gradient are zero.
            if reference is not None and k > 0:
                metrics["retain_loss"] = self._retain_backward(retain_x, reference)
            metrics["grad_norm"] = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip).item()
            metrics["lr"] = self._optimizer_step(lrs)
            self.optimizer.zero_grad(set_to_none=True)
        del reference
        torch.cuda.empty_cache()
        return metrics

    def _forget_backward(self, x, y, y_mask) -> tuple[float, int]:
        """Backpropagate L_F over the selected positions of the forget batch, one micro-batch at a
        time. Returns the loss (mean over positions) and the number of positions."""
        chunks = self._chunks(x.size(0))
        total, n_tokens = 0.0, 0
        for chunk in chunks:
            xb, yb = x[chunk], y[chunk]
            if self.cfg.token_mask == "flagged":
                rows = y_mask[chunk].reshape(-1)
            else:
                rows = torch.ones(yb.numel(), dtype=torch.bool, device=yb.device)
            n = int(rows.sum())
            if n == 0:
                continue
            teacher_logp, support = self._teacher_logprobs(xb, rows) if self.teacher is not None else (None, None)
            with self.ctx:
                logits, _ = self.forward_model(xb)
            loss = self._forget_loss(logits, yb.reshape(-1)[rows], rows, teacher_logp, support).mean()
            (loss / len(chunks)).backward()
            total += loss.item() * n
            n_tokens += n
        return total / max(n_tokens, 1), n_tokens

    @torch.no_grad()
    def _teacher_logprobs(self, xb, rows):
        """The teacher's log-probabilities at the selected positions, over its top-k tokens (the
        support, returned too) or over the whole vocabulary."""
        with self.ctx:
            logits, _ = self.teacher(xb)
        logits = logits.reshape(-1, logits.size(-1))[rows].float()
        if self.cfg.top_k > 0:
            support = logits.topk(self.cfg.top_k, dim=-1).indices
            return torch.log_softmax(logits.gather(-1, support), -1), support
        return torch.log_softmax(logits, -1), None

    def _forget_loss(self, logits, targets, rows, teacher_logp, support) -> torch.Tensor:
        """L_F per selected position."""
        loss = self.cfg.loss
        logits = logits.reshape(-1, logits.size(-1))[rows]
        if loss == "palu":
            return losses.palu(logits, self.cfg.top_k)
        flat = logits.float()
        logp = torch.log_softmax(flat.gather(-1, support) if support is not None else flat, -1)
        if loss == "distill":
            return losses.reverse_kl(logp, teacher_logp)
        if loss == "ga":
            return losses.gradient_ascent(logp, targets)
        if loss == "truncated_ga":
            return losses.truncated_gradient_ascent(logp, targets)
        if loss == "maxent":
            return losses.max_entropy(logp)
        return losses.unilogit(logp, logits, targets)

    @torch.no_grad()
    def _reference_logprobs(self, retain_x) -> list:
        """Log-probabilities of the model before the round on the retain batch, over its top-k tokens."""
        reference = []
        for chunk in self._chunks(retain_x.size(0)):
            with self.ctx:
                logits, _ = self.forward_model(retain_x[chunk])
            logits = logits.reshape(-1, logits.size(-1)).float()
            support = logits.topk(self.cfg.retain_top_k, dim=-1).indices
            reference.append((torch.log_softmax(logits.gather(-1, support), -1), support))
        return reference

    def _retain_backward(self, retain_x, reference) -> float:
        chunks = self._chunks(retain_x.size(0))
        total = 0.0
        for chunk, (ref_logp, support) in zip(chunks, reference, strict=True):
            with self.ctx:
                logits, _ = self.forward_model(retain_x[chunk])
            logits = logits.reshape(-1, logits.size(-1)).float()
            kl = losses.forward_kl(ref_logp, torch.log_softmax(logits.gather(-1, support), -1)).mean()
            (self.cfg.retain_weight * kl / len(chunks)).backward()
            total += kl.item()
        return total / len(chunks)

    def _optimizer_step(self, lrs: list[float]) -> float:
        """One step at c x the scheduled learning rate of each group, with the suppression weight decay
        on the groups that pretraining decays (not on the normalization gains). The groups' settings
        are restored afterwards (the shared optimizer takes the pretraining step next)."""
        groups = self.optimizer.param_groups
        saved = [(g["lr"], g["weight_decay"]) for g in groups]
        for g, lr in zip(groups, lrs, strict=True):
            g["lr"] = lr * self.cfg.c
            if self.cfg.weight_decay is not None and g["weight_decay"] > 0:
                g["weight_decay"] = self.cfg.weight_decay
        self.optimizer.step()
        for g, (lr, weight_decay) in zip(groups, saved, strict=True):
            g["lr"], g["weight_decay"] = lr, weight_decay
        return lrs[0] * self.cfg.c
