"""Paired strand drawings from the procedural generator used for training and testing."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

X = np.linspace(-1, 1, 641)
SIZE, SCALE, INK = 128, 4, 42
SPLITS = {
    "train": (864, 34000000),
    "validation": (144, 34100000),
    "test": (432, 34200000),
    "extra": (384, 34400000),
}


def paint(curves, crossings, width):
    image = Image.new("L", (SIZE * SCALE, SIZE * SCALE), 255)
    draw = ImageDraw.Draw(image)

    def stroke(c, color, w):
        pts = [tuple(p) for p in np.rint(c * SCALE).astype(int)]
        draw.line(pts, fill=color, width=round(w * SCALE), joint="curve")

    for c in curves:
        stroke(c, INK, width)
    for _, _, upper, pos in crossings:
        c = curves[upper][pos - 18 : pos + 19]
        stroke(c, 255, width + 3)
        stroke(c, INK, width)
    return image


def construct(seed, lanes, base_count):
    rng = np.random.default_rng(seed)
    span = rng.uniform(37, 46)
    x = X * span
    gap = rng.uniform(11.5, 15)
    windows = np.array([-25.0, -8.5, 8.5, 25.0]) + rng.uniform(-1.1, 1.1, 4)
    half = rng.uniform(4.2, 5.1, 4)
    switch = int(rng.integers(4))
    choices = rng.choice([j for j in range(4) if j != switch], size=base_count, replace=False)
    moves = {int(j): int(rng.integers(lanes - 1)) for j in choices}
    changed = int(rng.integers(lanes - 1))
    wave = (
        rng.uniform(1, 5) * np.sin(x / span * np.pi + rng.uniform(0, 2 * np.pi))
        + rng.uniform(-0.07, 0.07) * x
    )
    angle = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, s], [-s, c]]) @ np.diag([1, rng.choice([-1, 1])])
    center = 63.5 + rng.uniform(-3, 3, 2)
    width = rng.uniform(2, 3)
    overs = rng.integers(2, size=4)
    variants = []
    anchors = None
    for v in [0, 1]:
        ranks = np.broadcast_to(np.arange(lanes)[:, None], (lanes, len(x))).astype(float).copy()
        order = np.arange(lanes)
        cross = []
        for j in range(4):
            if j == switch:
                anchors = order[changed : changed + 2].copy()
            k = changed if j == switch and v == 1 else moves.get(j)
            if k is None:
                continue
            a, b = order[k : k + 2]
            u = np.clip((x - windows[j] + half[j]) / (2 * half[j]), 0, 1)
            t = u * u * (3 - 2 * u)
            ranks[a] += t
            ranks[b] -= t
            pos = int(np.argmin(abs(x - windows[j])))
            cross.append((int(a), int(b), int([a, b][overs[j]]), pos))
            order[k : k + 2] = [b, a]
        curves = [
            np.column_stack([x, wave + (r - (lanes - 1) / 2) * gap]) @ rot + center for r in ranks
        ]
        if min(c.min() for c in curves) < 5 or max(c.max() for c in curves) > 122:
            return None
        variants.append((curves, cross))
    anchors = list(map(int, anchors))
    safe = np.array([j for j in range(12, len(x) - 12) if min(abs(x[j] - windows) - half) > 3])
    if len(safe) < 20:
        return None
    return variants, anchors, safe, width


def raster(cs, events, w):
    return 255 - np.asarray(paint(cs, events, w).resize((128, 128), Image.Resampling.LANCZOS))


def synthetic(seed, lanes, base):
    """Return two records with the same four questions and opposite answers.

    Fields: image, query positions, targets, strand points, interior questions,
    crossing count, lane count, base crossing count and final permutation.
    A rejected pose returns None.
    """
    rng = np.random.default_rng(seed + 37)
    z = construct(seed, lanes, base)
    if z is None:
        return
    variants, anchors, _, width = z
    variants = [(np.stack(cs), events, raster(cs, events, width)) for cs, events in variants]
    return endpoint_records(rng, variants, anchors, lanes, base)


def endpoint_records(rng, variants, anchors, lanes, base):
    """Sample endpoint combinations, interior queries and auxiliary locations."""
    initial = variants[0][0]
    a = initial[anchors, 0]
    b = initial[anchors, -1]
    q = np.array([[u, v] for u in a for v in b])
    items = []
    for cs, events, im in variants:
        trans = cs[1, 0] - cs[0, 0]
        perm = np.argsort(np.argsort(cs[:, -1] @ trans))
        order = list(range(len(cs)))
        for left, right, _, _ in events:
            i, j = order.index(left), order.index(right)
            assert abs(i - j) == 1
            order[i], order[j] = order[j], order[i]
        assert np.array_equal(perm, np.argsort(order))
        ends = np.linalg.norm(b[:, None] - cs[None, :, -1], axis=-1)
        assert np.max(ends.min(1)) < 1e-4
        truth = [int(i == j) for i in anchors for j in ends.argmin(1)]
        assert sum(truth) == 2
        valid = np.ones(len(cs[0]), bool)
        for _, _, _, k in events:
            valid[abs(np.arange(len(valid)) - k) < 25] = False
        ix = np.flatnonzero(valid)
        pp = cs[:, ix[np.linspace(0, len(ix) - 1, 96).round().astype(int)]]
        # Store auxiliary points for all identities in the multi-strand case.
        aux = np.zeros((5, 96, 2))
        aux[:lanes] = pp
        varied = []
        for t in range(24):
            i, j = rng.choice(lanes, 2, replace=False)
            for tries in range(80):
                u, v = sorted(rng.choice(96, 2, replace=False))
                if min(np.linalg.norm(pp[i, u] - pp[h, v]) for h in [i, j]) >= 12:
                    break
            else:
                return
            varied.append([[pp[i, u], pp[i, v]], [pp[i, u], pp[j, v]]])
        items.append(
            (im, q, truth, aux, varied, len(events), lanes, base, "".join(str(i + 1) for i in perm))
        )
    return items


def build(split, count=None):
    """Generate a full split, or its first count families for a smoke test."""
    size, seed = SPLITS[split]
    if count is None:
        count = size
    if not 1 <= count <= size:
        raise ValueError(f"Expected between 1 and {size} families")
    rows = []
    ids = []
    seeds = []
    for f in range(count):
        lanes = [2, 3, 4][f % 3] if split != "extra" else [3, 4, 5, 5][f % 4]
        base = f // 3 % 3 if split != "extra" else [3, 3, f // 4 % 3, 3][f % 4]
        while True:
            key = seed
            seed += 1
            if seed >= SPLITS[split][1] + 99000:
                raise RuntimeError("seed range exhausted")
            pair = synthetic(key, lanes, base)
            if pair is not None:
                break
        assert np.array_equal(pair[0][1], pair[1][1])
        assert np.all(np.array(pair[0][2]) != np.array(pair[1][2]))
        rows += pair
        ids += [f] * 2
        seeds += [key] * 2
    names = ["image", "xy", "label", "aux", "varied", "cross", "lanes", "stratum", "perm"]
    data = {k: np.array(v) for k, v in zip(names, zip(*rows))}
    for name in ["xy", "aux", "varied"]:
        data[name] = data[name].astype(np.float32)
    assert data["xy"].shape == (len(rows), 4, 2, 2) and np.all(data["label"].sum(1) == 2)
    assert data["varied"].shape == (len(rows), 24, 2, 2, 2)
    return dict(**data, family=np.array(ids), seed=np.array(seeds))


def load_split(split, cache):
    """Create deterministic local data on first use. No external downloads."""
    cache = Path(cache)
    path = cache / f"multi-{split}.npz"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        data = build(split)
        np.savez(path, **data)
        return data
    with np.load(path, allow_pickle=False) as file:
        return dict(file)
