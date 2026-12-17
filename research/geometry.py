"""Layer-wise strand grouping from the frozen models."""

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist
import torch
from torch.nn import functional as F

if __package__:
    from .models import BASE, sample, rotate
else:
    from models import BASE, sample, rotate


def cluster(batch, k, truth, check=False):
    """Average-linkage, cut after n-k merges. Zero-norm rows have zero cosine with other rows."""
    batch = batch.astype("float64")
    b, n, _ = batch.shape
    tri = np.triu_indices(n, 1)
    if truth == "space":
        dist = np.array([pdist(x) for x in batch])
    else:
        norm = batch / np.maximum(np.linalg.norm(batch, axis=-1, keepdims=True), 1e-12)
        dist = np.clip(1 - (norm @ norm.transpose(0, 2, 1))[:, tri[0], tri[1]], 0, 2)
    merges = np.array([linkage(row, method="average")[: n - k, :2] for row in dist], dtype=int)
    labels = np.tile(np.arange(n), (b, 1))
    for j in range(n - k):
        change = (labels == merges[:, j, 0, None]) | (labels == merges[:, j, 1, None])
        labels[change] = n + j
    same = labels[:, tri[0]] == labels[:, tri[1]]
    expected = tri[0] // 16 == tri[1] // 16
    total = same.shape[1]
    obs = (same & expected).sum(1)
    rand = same.sum(1) * expected.sum() / total
    ari = (obs - rand) / (0.5 * (same.sum(1) + expected.sum()) - rand)
    if check:
        assert all(len(np.unique(row)) == k for row in labels)
    return ari


def matching(z):
    matches = []
    counts = []
    for i, (k, xy) in enumerate(zip(z["lanes"], z["xy"])):
        n = k * 16
        xy = xy[:n].astype(float)
        lab = np.arange(n) // 16
        dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
        rr = []
        for a in range(n):
            pos = np.where((lab == lab[a]) & (dist[a] >= 12))[0]
            neg = np.where((lab != lab[a]) & (dist[a] >= 12))[0]
            if not len(neg):
                continue
            for u in pos:
                v = neg[np.argmin(abs(dist[a, neg] - dist[a, u]))]
                if abs(dist[a, u] - dist[a, v]) <= 1:
                    rr.append((i, a, u, v, dist[a, u], dist[a, v]))
        matches.extend(rr)
        counts.append(len(rr))
    m = np.array(matches)
    assert len(m) > 0
    spec = {}
    for key, mask in [
        ("all", np.ones(len(m), bool)),
        ("tight", abs(m[:, 4] - m[:, 5]) <= 0.5),
        ("far", m[:, 4:].min(1) >= 32),
    ]:
        a = m[mask]
        idx = a[:, 0].astype(int)
        anchor = (idx * 64 + a[:, 1]).astype(int)
        unique, c = np.unique(anchor, return_counts=True)
        byimg = np.bincount(unique // 64, minlength=len(counts))
        w = 1 / np.bincount(anchor)[anchor] / byimg[idx]
        assert np.allclose(np.bincount(idx, weights=w, minlength=len(counts))[byimg > 0], 1)
        rows = a[:, :4].astype(int).T
        spec[key] = (rows, w, byimg)
    return m, spec


def stages(net, x, xy):
    n = net.body
    res = []

    def take(name, f):
        res.append((name, f))

    if net.name in BASE:
        a = n.stem4(x)
        b = n.stem8(a)
        take("stem4", sample(a, xy, 4))
        take("stem8", sample(b, xy, 8))
        if net.name == "cnn":
            for i, block in enumerate(n.mix):
                b = block(b)
                take("conv" + str(i + 1), sample(b, xy, 8))
            last = sample(n.stem16(b), xy, 16)
            take("preprojection", last)
        elif net.name == "unet":
            c = n.stem16(b)
            take("stem16", sample(c, xy, 16))
            v = n.down(c)
            take("bottleneck", sample(v, xy, 32))
            for i, (skip, up, stride) in enumerate(zip([c, b, a], n.up, [16, 8, 4])):
                v = up(torch.cat([skip, F.interpolate(v, scale_factor=2, mode="nearest")], 1))
                last = sample(v, xy, stride)
                take("up" + str(i + 1), last)
        else:
            v = n.drive(b)
            drive = n.cell.prepare(v)
            h = torch.zeros_like(v)
            take("drive", sample(v, xy, 8))
            for t in range(1, 9):
                h, _ = n.cell.update(drive, h, None, t)
                take("state" + str(t), sample(h, xy, 8))
            last = sample(
                n.decode(torch.cat([a, F.interpolate(h, scale_factor=2, mode="nearest")], 1)), xy, 4
            )
            take("preprojection", last)
        take("readout", n.proj(last))
    else:

        def token(z):
            return sample(z.transpose(1, 2).reshape(-1, 64, 16, 16), xy - 3.5, 8)

        z = n.patch(x).flatten(2).transpose(1, 2)
        if hasattr(n, "position"):
            z = z + n.position
        take("tokens", token(z))
        for t in range(4):
            block = n.blocks[0 if n.tied else t]
            att = block.self_attn
            if net.bias is None and hasattr(n, "position"):
                z = block(z)
            else:
                qkv = F.linear(block.norm1(z), att.in_proj_weight, att.in_proj_bias)
                q, k, v = qkv.reshape(len(z), 256, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
                if hasattr(net, "cos"):
                    q = rotate(q, net.cos, net.sin)
                    k = rotate(k, net.cos, net.sin)
                z = z + att.out_proj(
                    F.scaled_dot_product_attention(q, k, v, attn_mask=net.bias)
                    .transpose(1, 2)
                    .reshape(len(z), 256, 64)
                )
                z = z + block.linear2(block.activation(block.linear1(block.norm2(z))))
            take("block" + str(t + 1), token(z))
        take("readout", token(n.out_norm(z)))
    return res


def layer_metrics(features, z, spec, check):
    n = len(z["lanes"])
    f = features
    norm = F.normalize(f, dim=-1)
    cent = F.normalize(f - f.mean(-1, keepdim=True), dim=-1)
    sim = norm @ norm.transpose(1, 2)
    csim = cent @ cent.transpose(1, 2)
    out = {}
    for key, (rows, w, coverage) in spec.items():
        i, a, u, v = rows

        def reduce(vals):
            tmp = torch.zeros(n, device=f.device).scatter_add_(0, i, w * vals)
            tmp[coverage == 0] = float("nan")
            return tmp

        same = reduce(sim[i, a, u])
        diff = reduce(sim[i, a, v])
        out[key] = same - diff
        if key == "all":
            out["within"] = same
            out["between"] = diff
            out["centered"] = reduce(csim[i, a, u] - csim[i, a, v])
    out = {k: v.cpu().numpy() for k, v in out.items()}
    raw = f.cpu().numpy()
    assert np.isfinite(raw).all()
    out["ari"] = np.zeros(n)
    for k in np.unique(z["lanes"]):
        m = z["lanes"] == k
        out["ari"][m] = cluster(raw[m, : k * 16], k, "object", check)
    return out


def choose(z):
    """Select the same 108 test scenes and 16 visible locations per strand."""
    rng = np.random.default_rng(490034)
    group = z["family"]
    fam = np.unique(group)
    families = np.concatenate([rng.choice(fam[fam % 9 == k], 12, False) for k in range(9)])
    rng.shuffle(families)
    variant = np.arange(108) % 2
    for k in range(9):
        variant[families % 9 == k] = rng.permutation([0, 1] * 6)
    indices = 2 * families + variant
    assert np.array_equal(group[indices], families)
    lanes = z["lanes"][indices]
    x = z["image"][indices, ..., None]
    aux = z["aux"][indices]
    coords = np.zeros((len(indices), 64, 2), np.float32)
    labels = np.full((len(indices), 64), -1, int)
    for j, k in enumerate(lanes):
        for h in range(k):
            pts = np.unique(aux[j, h], axis=0)
            pix = np.rint(pts).astype(int)
            pts = pts[x[j, pix[:, 1], pix[:, 0], 0] >= 110]
            chosen = pts[rng.choice(len(pts), 16, False)]
            sl = slice(h * 16, (h + 1) * 16)
            coords[j, sl] = chosen
            labels[j, sl] = h
    return dict(
        indices=indices,
        families=families,
        lanes=lanes,
        xy=coords,
        labels=labels,
        image=x,
        other=np.flatnonzero(~np.isin(group, families)),
        source=z["seed"][indices],
    )


@torch.inference_mode()
def measure(net, z, all_stages=False):
    """Return one ARI and distance-matched similarity gap per image and stage."""
    net.eval()
    device = next(net.parameters()).device
    _, spec = matching(z)
    tensors = {
        k: tuple(
            torch.as_tensor(a, device=device, dtype=dtype)
            for a, dtype in zip(vals, (torch.long, torch.float32, torch.long))
        )
        for k, vals in spec.items()
    }
    x = (
        torch.as_tensor(z["image"], device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
        .contiguous()
        / 255
    )
    xy = torch.as_tensor(z["xy"], device=device, dtype=torch.float32)
    features = stages(net, x, xy) if all_stages else [("readout", net.features(x, xy))]
    if all_stages:
        assert torch.allclose(features[-1][1], net.features(x, xy), atol=0.00005, rtol=0.00005)
    return {stage: layer_metrics(f, z, tensors, False) for stage, f in features}


def pca(points):
    """Project one scene's valid point vectors without using strand identities."""
    unit = points / np.maximum(np.linalg.norm(points, axis=-1, keepdims=True), 1e-10)
    u, s, _ = np.linalg.svd(unit - unit.mean(axis=0), full_matrices=False)
    return u[:, :2] * s[:2]
