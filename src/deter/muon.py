"""Single-device Muon with an auxiliary AdamW group.

Parameter groups flagged `use_muon=True` (the weight matrices inside the transformer blocks) take an
orthogonalised Nesterov-momentum step; every other group (embedding, normalisation gains) takes an
AdamW step. Both groups use decoupled weight decay.

The orthogonalised update is rescaled by 0.2 * sqrt(max(rows, cols)) so that its RMS matches that of
an AdamW update (Liu et al., 2025, "Muon is scalable for LLM training"); the AdamW learning rate and
weight decay then carry over unchanged. A matrix tagged with `_muon_split = k` (the fused
query/key/value projection, k = 3) is orthogonalised as k separate matrices.

`lr` is read from the group at every step, so the trainer's learning-rate schedule acts on it; the
momentum is 0.95. State keys follow AdamW's names (`momentum_buffer` for the Muon
group, `exp_avg` / `exp_avg_sq` / `step` for the auxiliary group).
"""
import torch


@torch.no_grad()
def newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalise G by an odd quintic applied to its singular values (Jordan et al., 2024)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:                      # keep the X @ X.mT products on the small side
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class SingleDeviceMuonWithAuxAdam(torch.optim.Optimizer):
    """Groups flagged use_muon=True take an orthogonalised momentum step; the rest AdamW."""

    def __init__(self, param_groups):
        for g in param_groups:
            if g.get("use_muon", False):
                g.setdefault("momentum", 0.95)
                g.setdefault("ns_steps", 5)
            else:
                g.setdefault("betas", (0.9, 0.95))
                g.setdefault("eps", 1e-7)
            g.setdefault("weight_decay", 0.0)
        super().__init__(param_groups, dict())

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            lr = g["lr"]
            wd = g.get("weight_decay", 0.0)
            use_muon = g.get("use_muon", False)
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if wd:
                    p.mul_(1.0 - lr * wd)          # decoupled, as in AdamW
                if use_muon:
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p)
                    buf = st["momentum_buffer"]
                    buf.lerp_(p.grad, 1.0 - g["momentum"])
                    u = p.grad.lerp(buf, g["momentum"])     # Nesterov
                    k = int(getattr(p, "_muon_split", 1))
                    rows, cols = p.size(-2), p.size(-1)
                    if u.ndim >= 2 and k > 1:
                        # stacked matrices (fused q/k/v): each (rows/k x cols) slice is its own matrix
                        assert u.ndim == 2 and rows % k == 0, (tuple(p.shape), k)
                        rows = rows // k
                        u = newton_schulz5(u.reshape(k, rows, cols), g["ns_steps"]).reshape(p.shape)
                    elif u.ndim >= 2:
                        u = newton_schulz5(u, g["ns_steps"])
                    _sc = lr * 0.2 * max(rows, cols) ** 0.5
                    p.add_(u, alpha=-_sc)
                else:
                    b1, b2 = g["betas"]
                    if "exp_avg" not in st:
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                        st["step"] = 0
                    st["step"] += 1
                    st["exp_avg"].lerp_(p.grad, 1.0 - b1)
                    st["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                    mh = st["exp_avg"] / (1.0 - b1 ** st["step"])
                    vh = st["exp_avg_sq"] / (1.0 - b2 ** st["step"])
                    p.addcdiv_(mh, vh.sqrt().add_(g["eps"]), value=-lr)
        return loss
