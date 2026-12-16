"""Projection using only relative head scores. Last dimension is vocabulary."""
import torch


@torch.no_grad()
def project(student, indices, head, tol=1e-6, *, with_active=False):
    """Return log probabilities, per-row certified KL gain and iteration count.

    Preconditions: finite logits, distinct indices, head sorted descending.
    No tail logit or full normalizer of the teacher is used.
    """
    if student.dtype not in (torch.float32, torch.float64):
        raise ValueError("Use float32 or float64")
    log_a = head.log_softmax(-1)
    log_b = log_a[..., -1:]
    b = log_b.exp()
    h = (log_a.exp() * (student.gather(-1, indices) - log_a)).sum(-1, keepdim=True)
    v = (student - log_b).scatter_(-1, indices, -torch.inf)
    level = h
    for step in range(1, min(student.size(-1), 128) + 2):
        excess = (v - level).relu()
        residual = h - level + b * excess.sum(-1, keepdim=True)
        if (residual.abs() <= tol + 4 * torch.finfo(student.dtype).eps * level.abs()).all().item():
            break
        new = level + residual / (1 + b * (v > level).sum(-1, keepdim=True))
        if torch.equal(new, level):
            break
        level = new
    else:
        raise ArithmeticError("active set failed to converge")
    out = (student - excess).scatter_(-1, indices, log_a + level)
    # Recompute the guaranteed lower bound with the actual rounded offsets.
    delta = out - student
    raw_head = (log_a.exp() * delta.gather(-1, indices)).sum(-1)
    cost = delta.scatter(-1, indices, 0.).clamp_max(0).sum(-1)
    slack = raw_head + b.squeeze(-1) * cost
    gain = (student.logsumexp(-1) - out.logsumexp(-1)
            + slack.clamp_max(0))
    result = out.log_softmax(-1), gain, step
    if with_active:
        return (*result, (excess > 0).scatter_(-1, indices, True))
    return result
