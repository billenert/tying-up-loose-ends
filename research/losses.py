"""Pairwise affinity and the independent fixed-budget centroid placement study."""

import torch
from torch.nn import functional as F

if __package__:
    from .models import sample
else:
    from models import sample


def affinity_loss(features):
    # Rows 0..5 and 6..11 come from distinct identities at the same six path positions.
    x = F.normalize(features - features.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
    similarity = x @ x.transpose(1, 2)
    ids = torch.arange(12, device=x.device)
    label = (ids[:, None] // 6 == ids[None, :] // 6).to(x.dtype)
    weight = (ids[:, None] % 6 != ids[None, :] % 6).to(x.dtype)
    loss = F.binary_cross_entropy_with_logits(
        8 * (similarity - 0.5), label.expand_as(similarity), reduction="none"
    )
    return (loss * weight).sum() / (len(x) * weight.sum())


def norm(f):
    return F.normalize(f - f.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)


def terms(f):
    assert f.shape[1:] == (12, 64)
    z = norm(f).reshape(len(f), 2, 6, 64)
    mu = z.mean(2)
    compact = (z - mu[:, :, None]).square().sum(-1).mean((1, 2))
    dist = (mu[:, 0] - mu[:, 1]).norm(dim=-1)
    return compact, (1 - dist).relu().square(), dist


def centroid_forward(net, x, q, e, arm):
    if arm == "binary":
        return net(x, q)[0], None
    if arm == "readout":
        return net(x, q, e)
    assert arm == "block3" and not net.body.tied
    captured = []

    def record(module, inputs):
        captured.append(inputs[0])

    hook = net.body.blocks[3].norm1.register_forward_pre_hook(record)
    try:
        pred = net(x, q)[0]
    finally:
        hook.remove()
    assert len(captured) == 1
    z = captured[0]
    return pred, sample(z.transpose(1, 2).reshape(-1, 64, 16, 16), e - 3.5, 8)
