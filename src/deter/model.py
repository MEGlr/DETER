"""Decoder-only transformer with muP, rotary position embeddings, squared-ReLU MLPs and RMSNorm.

Adapted from nanoGPT (https://github.com/karpathy/nanoGPT). Differences from GPT-2:
  * muP (Yang et al., 2021), with width multiplier m = n_embd / mup_base_width: hidden matrices are
    initialized with std / sqrt(m), the logits are multiplied by 1/m, attention scores are scaled by
    1/d_head, and the optimizer scales the hidden-matrix learning rate by 1/m (`lr_scale`).
  * rotary position embeddings on queries and keys, no learned position embedding.
  * squared-ReLU MLP, pre-RMSNorm, no biases, tied input and output embeddings.
"""
import inspect
import math
from dataclasses import dataclass, fields

import torch
import torch.nn as nn
from torch.nn import functional as F

VOCAB_SIZE = 100288        # cl100k_base (ids 0..100276) plus <|hidden|>, padded to a multiple of 64
HIDDEN_TOKEN_ID = 100277   # <|hidden|>: stands in for the tokens that token filtering removes
INIT_STD = 0.02


class Rotary(nn.Module):

    def __init__(self, dim, base=10000):
        super().__init__()
        self.dim, self.base = dim, base
        # Not read: the angles are recomputed in float32 in forward (a bfloat16 copy would round the
        # position index). Kept so that checkpoints load strictly.
        self.register_buffer("inv_freq", (1 / base) ** (torch.arange(0, dim, 2) / dim))
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        """x: (B, T, n_head, head_dim), rotated along T."""
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached:
            t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
            inv_freq = (1 / self.base) ** (
                torch.arange(0, self.dim, 2, device=x.device, dtype=torch.float32) / self.dim)
            freqs = torch.outer(t, inv_freq)
            self.seq_len_cached = seq_len
            self.cos_cached = freqs.cos()
            self.sin_cached = freqs.sin()
        cos, sin = self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]
        x1, x2 = x.chunk(2, dim=3)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x)


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)   # q, k, v stacked
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.rotary = Rotary(config.n_embd // config.n_head)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.rotary(q.transpose(1, 2)).transpose(1, 2)
        k = self.rotary(k.transpose(1, 2)).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1 / q.size(-1))   # muP: 1/d
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.RMSNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int = 2048
    vocab_size: int = VOCAB_SIZE
    mup_width_multiplier: float = 1.0   # n_embd / mup_base_width


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.RMSNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight   # tied embeddings

        self.apply(self._init_weights)
        # muP: hidden matrices at std / sqrt(m); the residual projections also get GPT-2's depth scaling
        m = config.mup_width_multiplier
        for name, p in self.named_parameters():
            if name.endswith("c_attn.weight") or name.endswith("c_fc.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=INIT_STD / math.sqrt(m))
            elif name.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=INIT_STD / math.sqrt(2 * config.n_layer * m))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())   # the tied embedding counts once

    def forward(self, idx, targets=None, targets_mask=None):
        """Logits (B, T, vocab), and with `targets` the mean cross-entropy over the positions whose
        target is not flagged in `targets_mask` (token filtering; None flags nothing)."""
        x = self.transformer.wte(idx)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x * (1.0 / self.config.mup_width_multiplier))   # muP output multiplier
        if targets is None:
            return logits, None
        if targets_mask is None:
            targets_mask = torch.zeros_like(targets, dtype=torch.bool)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), reduction="none")
        keep = (~targets_mask).float()
        loss = (loss.view_as(targets) * keep).sum() / keep.sum().clamp(min=1)
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, embed_learning_rate, scalar_learning_rate,
                             betas, device_type, optimizer="muon"):
        """AdamW for every parameter, or Muon for the hidden matrices plus AdamW for the tied embedding
        and the normalization gains. Every group carries `lr_scale`, which the trainer multiplies into
        the scheduled learning rate: 1/m for the hidden matrices (muP), 1 otherwise."""
        hidden, embed, gains = [], [], []
        for name, p in self.named_parameters():
            if p.dim() < 2:
                gains.append(p)
            elif name.endswith("wte.weight"):
                embed.append(p)
            else:
                hidden.append(p)
        if optimizer == "adamw":
            groups = [
                {"params": hidden, "weight_decay": weight_decay, "lr": learning_rate,
                 "lr_scale": 1 / self.config.mup_width_multiplier},
                {"params": embed, "weight_decay": weight_decay, "lr": learning_rate, "lr_scale": 1},
                {"params": gains, "weight_decay": 0.0, "lr": learning_rate, "lr_scale": 1},
            ]
            fused = "fused" in inspect.signature(torch.optim.AdamW).parameters and device_type == "cuda"
            return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, eps=1e-7,
                                     **(dict(fused=True) if fused else {}))
        if optimizer != "muon":
            raise ValueError(f"optimizer must be 'adamw' or 'muon', got {optimizer!r}")
        # c_attn stacks the query, key and value matrices: Muon orthogonalizes the three separately.
        for name, p in self.named_parameters():
            if name.endswith("c_attn.weight"):
                p._muon_split = 3
        groups = [
            {"params": hidden, "weight_decay": weight_decay, "use_muon": True, "lr": learning_rate,
             "lr_scale": 1 / self.config.mup_width_multiplier},
            {"params": embed, "weight_decay": weight_decay, "use_muon": False, "lr": embed_learning_rate,
             "betas": betas, "lr_scale": 1},
            {"params": gains, "weight_decay": 0.0, "use_muon": False, "lr": scalar_learning_rate,
             "betas": betas, "lr_scale": 1},
        ]
        from deter.muon import SingleDeviceMuonWithAuxAdam
        return SingleDeviceMuonWithAuxAdam(groups)

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """Model flops utilization against the H100 bfloat16 peak (989 TFLOPS); PaLM, Appendix B."""
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        flops_per_token = 6 * self.get_num_params() + 12 * L * H * Q * T
        return flops_per_token * T * fwdbwd_per_iter / dt / 989e12


def model_args_from_checkpoint(checkpoint: dict) -> dict:
    """The GPTConfig arguments stored in a checkpoint (older checkpoints carry extra keys)."""
    args = checkpoint["model_args"]
    for key, supported in (("rope", True), ("bias", False), ("mup_input_alpha", 1.0), ("mup_output_alpha", 1.0)):
        if key in args and args[key] != supported:
            raise ValueError(f"checkpoint has {key}={args[key]!r}; this model supports {key}={supported!r} only")
    return {f.name: args[f.name] for f in fields(GPTConfig) if f.name in args}


def strip_compile_prefix(state_dict: dict) -> dict:
    """Parameter names of a torch.compile'd model carry an `_orig_mod.` prefix."""
    return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}


def load_model(path: str, device: str) -> GPT:
    """The model saved in a checkpoint, in eval mode."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    model = GPT(GPTConfig(**model_args_from_checkpoint(checkpoint)))
    model.load_state_dict(strip_compile_prefix(checkpoint["model"]))
    return model.to(device).eval()
