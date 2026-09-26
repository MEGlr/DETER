"""Forget losses L_F of the suppression step, and the KL divergences it uses.

Each function returns one value per selected position of the forget batch; the caller averages.
`logp` holds the model's log-probabilities over the vocabulary (or over a top-k support), `logits`
its raw logits, `targets` the observed next tokens.
"""
import math

import torch


def reverse_kl(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """KL(p || ref), p = exp(logp)."""
    p = logp.exp()
    return (p * (logp - ref_logp)).sum(-1)


def forward_kl(ref_logp: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """KL(ref || p), p = exp(logp)."""
    ref = ref_logp.exp()
    return (ref * (ref_logp - logp)).sum(-1)


def gradient_ascent(logp: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """log p(target): minimizing it maximizes the language-modeling loss."""
    return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def truncated_gradient_ascent(logp: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """max(log p(target), log 1/|V|): gradient ascent that stops once the target token is below its
    probability under the uniform distribution."""
    return gradient_ascent(logp, targets).clamp(min=math.log(1.0 / logp.size(-1)))


def max_entropy(logp: torch.Tensor) -> torch.Tensor:
    """log |V| - H(p), zero only at the uniform distribution."""
    entropy = -(logp.exp() * logp).sum(dim=-1)
    return math.log(logp.size(-1)) - entropy


def unilogit(logp: torch.Tensor, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Unilogit (Vasilev et al., 2025): reverse KL to the model's own distribution with the target
    token's logit replaced so that its probability is 1/|V|; the target distribution is held fixed."""
    z = logits.detach().float()
    replacement = (torch.logsumexp(z.scatter(-1, targets.unsqueeze(-1), float("-inf")), dim=-1)
                   - math.log(z.size(-1) - 1))
    target_logp = torch.log_softmax(z.scatter(-1, targets.unsqueeze(-1), replacement.unsqueeze(-1)), dim=-1)
    return reverse_kl(logp, target_logp)


def palu(logits: torch.Tensor, k: int) -> torch.Tensor:
    """PALU's local loss (Zhai et al., 2026): mean squared distance from the k largest logits
    (selected without gradient) to the mean logit."""
    top = logits.detach().topk(k, dim=-1).indices
    mean_logit = logits.float().mean(dim=-1, keepdim=True)
    return (logits.gather(-1, top).float() - mean_logit).pow(2).mean(dim=-1)
