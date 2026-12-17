"""Original pose, query and auxiliary point sampling for the multi-strand task."""

import numpy as np
import torch
from torch.nn import functional as F


def transform(image, coords, matrix, shift, nearest=False):
    p = coords.reshape(len(image), -1, 2)
    q = (p - 63.5) @ matrix.transpose(1, 2) + 63.5 + shift[:, None]
    inverse = matrix.transpose(1, 2) / matrix.square().sum(1, keepdim=True)
    theta = torch.cat([inverse, -(inverse @ shift[:, :, None]) / 63.5], 2)
    grid = F.affine_grid(theta, image.shape, align_corners=True)
    return F.grid_sample(
        image, grid, mode="nearest" if nearest else "bilinear", align_corners=True
    ), q.reshape_as(coords)


def tensors(z, device, training=False):
    """Turn a split dictionary into PyTorch tensors."""

    def t(a):
        return torch.tensor(a, device=device, dtype=torch.float32)

    x = t(z["image"])[:, None] / 255.0
    q = t(z["xy"])
    y = t(z["label"])
    d = dict(x=x, q=q, y=y)
    if training:

        def integer(a):
            return torch.tensor(a, device=device, dtype=torch.long)

        g = integer(z["family"])
        n = int(max(z["family"])) + 1
        # Bound each family by its maximum foreground radius to avoid clipping.
        rad = np.zeros(n)
        for f, im in zip(z["family"], z["image"]):
            points = np.argwhere(im > 16) - 63.5
            rad[f] = max(rad[f], np.linalg.norm(points, axis=1).max())
        d.update(
            group=g,
            families=n,
            rad=t(rad),
            aux=t(z["aux"]),
            varied=t(z["varied"]),
            lanes=integer(np.maximum(2, z["lanes"])),
        )
    return d


def epoch(d, seed, ep, batch_size=64, task="multi"):
    """Share the affine transform across paired drawings and all their queries."""
    device = d["x"].device
    x = d["x"]
    n = len(x)
    g = d["group"]
    m = d["families"]
    r = torch.Generator(device=device).manual_seed(seed * 1170000 + ep)

    def rand(*size):
        return torch.rand(*size, device=device, generator=r)

    a = rand(m) * 6.2831853
    c = a.cos()
    s = a.sin()
    matrix = torch.stack([c, -s, s, c], 1).reshape(m, 2, 2)
    matrix[:, :, 0] *= torch.sign(rand(m, 1) - 0.5)
    shift = (rand(m, 2) * 2 - 1) * 6
    scale = torch.minimum(0.90 + rand(m) * 0.20, (61 - shift.abs().amax(1)) / d["rad"])
    matrix = matrix * scale[:, None, None]
    idx = torch.arange(n, device=device)
    varied = d["varied"][idx, (rand(m)[g] * 24).long()]
    order = torch.randperm(n, device=device, generator=r)
    lanes = d["lanes"]
    ix = (rand(n) * lanes).long()
    jx = (ix + 1 + (rand(n) * (lanes - 1)).long()) % lanes
    li = torch.stack([ix, jx], 1)
    loc = (rand(n, 1, 6) * 96).long().expand(n, 2, 6).clone()
    if task != "gap":
        loc[:, :, 0] = 0
        loc[:, :, -1] = 95
    extra = d["aux"][idx[:, None, None], li[:, :, None], loc].reshape(n, 12, 2)
    coords = torch.cat([d["q"], varied], 1)
    coords = torch.where((rand(m)[g] > 0.5)[:, None, None, None], coords, coords.flip(2))
    coords = torch.cat([coords.reshape(n, -1, 2), extra], 1)
    y = torch.cat([d["y"], x.new_tensor([1.0, 0.0]).expand(n, 2)], 1)
    for ids in order.split(batch_size):
        u, v = transform(x[ids], coords[ids], matrix[g[ids]], shift[g[ids]])
        yield u, v[:, :12], y[ids], v[:, 12:]
