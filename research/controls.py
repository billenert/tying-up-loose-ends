"""Control tasks: gap detection, separated strands and all four two-strand layouts."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label, maximum_filter

if __package__:
    from .strands import SIZE, SCALE, raster, endpoint_records
else:
    from strands import SIZE, SCALE, raster, endpoint_records

POINTS = 401
COUNTS = {"gap": (800, 128, 256, 128), "separated": (1024, 192, 384), "crossing": (400, 96, 256)}


def render(curve, width, pieces):
    canvas = Image.new("L", (SIZE * SCALE, SIZE * SCALE), 0)
    draw = ImageDraw.Draw(canvas)
    pts = np.rint((curve + 0.5) * SCALE - 0.5).astype(int)
    for piece in pieces:
        draw.line(list(map(tuple, pts[piece])), fill=255, width=round(SCALE * width), joint="curve")
    return np.asarray(canvas.resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def centerline(rng, folded):
    sweep = rng.uniform(3.9, 5.55) if folded else rng.uniform(0.5, 1.55)
    t = np.linspace(-0.5, 0.5, POINTS)
    theta = t * sweep
    c = np.column_stack([np.sin(theta), rng.uniform(0.72, 1.18) * (np.cos(theta) - 1)])
    c[:, 1] += (
        rng.uniform(-0.095, 0.095)
        * np.sin(2 * np.pi * t + rng.uniform(0, 2 * np.pi))
        * min(1, sweep)
    )
    c -= np.mean([c.max(0), c.min(0)], axis=0)
    angle = rng.uniform(0, 2 * np.pi)
    rotate = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    c[:, 1] *= rng.choice([-1, 1])
    c = c @ rotate
    c *= rng.uniform(68, 95) / np.ptp(c, axis=0).max()
    c += 63.5 + rng.uniform(-6, 6, 2)
    return c


def standard_family(seed, folded):
    rng = np.random.default_rng(seed)
    c = centerline(rng, folded)
    width = rng.uniform(2.6, 4.2)
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    cuts = [rng.uniform(0.08, 0.25), rng.uniform(0.40, 0.60), rng.uniform(0.75, 0.92)]
    ix = np.searchsorted(lengths, lengths[-1] * np.array(cuts))
    questions = [(c[ix[0]], c[ix[1]]), (c[ix[1]], c[ix[2]])]
    images = []
    extent = rng.uniform(6.5, 10.5)
    for j in range(2):
        gc = rng.uniform(0.32, 0.68) * (lengths[ix[j + 1]] - lengths[ix[j]]) + lengths[ix[j]]
        left = np.searchsorted(lengths, gc - extent / 2)
        right = np.searchsorted(lengths, gc + extent / 2)
        images.append(render(c, width, [slice(None, left), slice(right, None)]))
    if c.min() < 5 or c.max() > 122:
        return None
    ordered = []
    for a, b in questions:
        if rng.random() < 0.5:
            a, b = b, a
        a, b = np.rint([a, b]).astype(int)
        if np.linalg.norm(b - a) < 12:
            return None
        ordered.append((a, b))
    for v, img in enumerate(images):
        ids, n = label(img >= 128, structure=np.ones((3, 3)))
        if n != 2:
            return None
        for k, (a, b) in enumerate(ordered):
            ya, yb = ids[a[1], a[0]], ids[b[1], b[0]]
            if not ya or not yb or int(ya == yb) != int(k != v):
                return None
            for x0, y0 in [a, b]:
                if not np.array_equal(
                    images[0][y0 - 4 : y0 + 5, x0 - 4 : x0 + 5],
                    images[1][y0 - 4 : y0 + 5, x0 - 4 : x0 + 5],
                ):
                    return None
    return images, ordered


def footprint(point):
    lo = np.floor(point / 16).astype(int).clip(0, 7) * 16 - 16
    hi = np.ceil(point / 16).astype(int).clip(0, 7) * 16 + 16
    low, high = lo.clip(0, 127), hi.clip(0, 127)
    m = np.zeros((128, 128), bool)
    m[low[1] : high[1] + 1, low[0] : high[0] + 1] = True
    return m


def hairpin(seed):
    rng = np.random.default_rng(seed)
    extent, radius = rng.uniform(39, 49), rng.uniform(7, 13)
    width, gap_len = rng.uniform(2.6, 4.2), rng.uniform(6.5, 10.5)
    gap = rng.uniform(-3, 3)
    angle = rng.uniform(0, 2 * np.pi)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotation = rotation @ np.diag([1, rng.choice([-1, 1])])
    center = 63.5 + rng.uniform(-4, 4, 2)
    amp, phase = rng.uniform(-5, 5), rng.uniform(0, 2 * np.pi)

    def transform(x, y):
        return (
            np.column_stack([x, y + amp * np.sin(phase + x * np.pi / (2 * extent))]) @ rotation
            + center
        )

    x = np.linspace(-extent, extent, 401)
    top = transform(x, np.full_like(x, -radius))
    bottom = transform(x, np.full_like(x, radius))
    left = top[x < gap - gap_len / 2]
    right = top[x > gap + gap_len / 2]
    images = []
    components = []
    theta = np.linspace(0, np.pi, 129)
    for side in [-1, 1]:
        cap = transform(side * (extent + radius * np.sin(theta)), -radius * np.cos(theta))
        long = (
            np.vstack([left[::-1], cap, bottom])
            if side == -1
            else np.vstack([right, cap, bottom[::-1]])
        )
        short = right if side == -1 else left
        curve = np.vstack([long, short])
        if curve.min() < 2 or curve.max() > 125:
            return None
        im = render(curve, width, [slice(0, len(long)), slice(len(long), None)])
        cc, n = label(im >= 128, structure=np.ones((3, 3), int))
        if n != 2:
            return None
        images.append(im)
        components.append(cc)
    diff = images[0] != images[1]
    rows = []

    def point(pos, y):
        return np.rint(transform(np.array([pos]), np.array([y]))[0]).astype(int)

    anchors = [point(gap - rng.uniform(9, 14), -radius), point(gap + rng.uniform(9, 14), -radius)]
    bs = [
        point(rng.uniform(-6, 6), radius),
        point(rng.choice([-1, 1]) * (extent - rng.uniform(5, 12)), radius),
    ]
    for j, b0 in enumerate(bs):
        for k, a0 in enumerate(anchors):
            a, b = (a0, b0) if rng.random() < 0.5 else (b0, a0)
            seen = int((diff & (footprint(a) | footprint(b))).sum())
            if (j == 0 and seen) or (j == 1 and seen < 0.25 * diff.sum()):
                return None
            for v, cc in enumerate(components):
                u, w = cc[a[1], a[0]], cc[b[1], b[0]]
                if not (u and w) or bool(u == w) != (k == v):
                    return None
                rows.append(
                    dict(
                        query=2 * j + k,
                        variant=v,
                        ax=a[0],
                        ay=a[1],
                        bx=b[0],
                        by=b[1],
                        label=int(u == w),
                        condition="remote" if j == 0 else "near",
                        visible=seen,
                        changed=int(diff.sum()),
                    )
                )
    return images, rows


def point_pairs(seed, images):
    rng = np.random.default_rng(seed + 1_000_000)
    comps = [label(im >= 128, structure=np.ones((3, 3), int))[0] for im in images]
    same_crop = maximum_filter((images[0] != images[1]).astype("uint8"), size=9) == 0
    coords = np.argwhere((comps[0] > 0) & (comps[1] > 0) & same_crop)
    # One fixed candidate pool and a deterministic retry with a new geometry if infeasible.
    a, b = (coords[rng.integers(len(coords), size=8000)] for _ in range(2))
    long = np.sum((a - b) ** 2, axis=1) >= 144
    classes = [c[a[:, 0], a[:, 1]] == c[b[:, 0], b[:, 1]] for c in comps]
    pairs = []
    for k in range(4):
        ok = np.flatnonzero(long & ((classes[0].astype(int) * 2 + classes[1]) == k))
        used = set()
        for ix in rng.permutation(ok):
            aa, bb = a[ix, ::-1], b[ix, ::-1]
            if rng.random() < 0.5:
                aa, bb = bb, aa
            key = tuple(sorted([tuple(aa), tuple(bb)]))
            if key in used:
                continue
            used.add(key)
            pairs.append((aa, bb, [int(t[ix]) for t in classes]))
            if len(used) == 2:
                break
        if len(used) != 2:
            return None
    return pairs


def curve(seed):
    rng = np.random.default_rng(seed)
    length = rng.uniform(25, 39)
    r = rng.uniform(7.5, 10)
    width = rng.uniform(2.6, 4.2)
    x = np.linspace(-length, length, 201)
    theta = np.linspace(0, np.pi, 81)
    parts = [
        np.column_stack([x, np.full_like(x, -2 * r)]),
        np.column_stack([length + r * np.sin(theta), -r - r * np.cos(theta)])[1:],
        np.column_stack([x[::-1], np.zeros_like(x)])[1:],
        np.column_stack([-length - r * np.sin(theta), r - r * np.cos(theta)])[1:],
        np.column_stack([x, np.full_like(x, 2 * r)])[1:],
    ]
    v = np.vstack(parts)
    v[:, 1] += rng.uniform(-4, 4) * np.sin(
        np.pi * v[:, 0] / (2 * length) + rng.uniform(0, 2 * np.pi)
    )
    t = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(t), np.sin(t)
    v = (
        v @ np.array([[c, s], [-s, c]]) @ np.diag([rng.choice([-1, 1]), 1])
        + 63.5
        + rng.uniform(-5, 5, 2)
    )
    if v.min() < 4 or v.max() > 123:
        return None
    widths = rng.uniform(6.5, 10.5)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    sections = rng.choice([0, 2, 4], size=2, replace=False)
    ims = []
    for section in sections:
        start = sum(len(p) for p in parts[:section])
        t = int(rng.integers(45, 155)) + start
        lo, hi = np.searchsorted(distance, [distance[t] - widths / 2, distance[t] + widths / 2])
        im = render(v, width, [slice(None, lo), slice(hi, None)])
        cc, n = label(im >= 128, structure=np.ones((3, 3), int))
        if n != 2:
            return None
        ims.append(im)
    return ims


def gap(seed, mode):
    if mode == 3:
        images = curve(seed)
        if images is None:
            return
        raw = point_pairs(seed, images)
        if raw is None:
            return
        queries = [(a, b) for a, b, y in raw if y[0] != y[1]]
    else:
        z = hairpin(seed) if mode == 2 else standard_family(seed, bool(mode))
        if z is None:
            return
        images, rows = z
        queries = (
            rows
            if mode != 2
            else [
                (np.array([q["ax"], q["ay"]]), np.array([q["bx"], q["by"]]))
                for q in rows
                if q["variant"] == 0
            ]
        )
    rng = np.random.default_rng(seed + 23)
    results = []
    for im in images:
        cc, count = label(im >= 128, np.ones((3, 3)))
        assert count == 2

        def flat(k):
            pts = np.argwhere(cc == k)[:, ::-1]
            return pts[rng.choice(len(pts), 96, replace=len(pts) < 96)]

        aux = np.stack([flat(1), flat(2)])
        y = []
        for a, b in queries:
            i, j = cc[tuple(a[::-1])], cc[tuple(b[::-1])]
            assert i * j
            y.append(int(i == j))
        if sum(y) * 2 != len(y):
            return
        if len(y) == 2:
            y = y * 2
            coords = list(queries) * 2
        else:
            coords = queries
        assert len(y) == 4
        # Extra interior questions avoid relying only on the fixed query pair.
        varied = []
        for t in range(24):
            i = rng.integers(2)
            a = aux[i, rng.integers(96)]
            q = []
            for j in [i, 1 - i]:
                valid = np.flatnonzero(np.linalg.norm(aux[j] - a, axis=1) >= 12)
                if not len(valid):
                    return
                q.append([a, aux[j, rng.choice(valid)]])
            varied.append(q)
        results.append((im, coords, y, aux, varied, 0, 1, mode, "gap"))
    return results


def two(seed, separated, stratum):
    rng = np.random.default_rng(seed)
    span = rng.uniform(42, 48)
    space = rng.uniform(14, 19)
    centers = [rng.uniform(-19, -13), rng.uniform(13, 19)]
    halves = rng.uniform(6.5, 9, size=2)
    x = np.linspace(-span, span, 513)
    y = (
        rng.uniform(2, 7) * np.sin(np.pi * x / span + rng.uniform(0, 2 * np.pi))
        + rng.uniform(-0.09, 0.09) * x
    )
    t = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(t), np.sin(t)
    rot = np.array([[c, s], [-s, c]]) @ np.diag([rng.choice([-1, 1]), 1])
    start = 63.5 + rng.uniform(-5, 5, 2)
    width = rng.uniform(2, 3)
    uppers = rng.integers(2, size=2)
    variants = []
    for stages in [[]] if separated else [[], [0], [1], [0, 1]]:
        rank = np.zeros_like(x)
        cur = 0
        cross = []
        for j in stages:
            u = np.clip((x - centers[j] + halves[j]) / (2 * halves[j]), 0, 1)
            rank += (1 - 2 * cur) * u * u * (3 - 2 * u)
            cur = 1 - cur
            cross.append((0, 1, int(uppers[j]), int(np.abs(x - centers[j]).argmin())))
        curves = [
            np.column_stack([x, y + (v - 0.5) * space]) @ rot + start for v in [rank, 1 - rank]
        ]
        assert min(c.min() for c in curves) > 3 and max(c.max() for c in curves) < 124
        variants.append((np.stack(curves), cross, raster(curves, cross, width)))
    return endpoint_records(np.random.default_rng(seed + 37), variants, [0, 1], 2, stratum)


def build(task, split, count=None):
    index = ["train", "validation", "test", "extra"].index(split)
    size = COUNTS[task][index]
    count = size if count is None else count
    if not 1 <= count <= size:
        raise ValueError("Invalid family count")
    base = [31000000, 32000000, 33000000][list(COUNTS).index(task)]
    seed = base + 100000 * [0, 1, 2, 4][index]
    rows = []
    ids = []
    seeds = []
    for family in range(count):
        while True:
            key = seed
            seed += 1
            if task == "gap":
                result = gap(key, 3 if split == "extra" else min(family % 4, 2))
            else:
                result = two(key, task == "separated", family // 3 % 3)
            if result is not None:
                break
        rows.extend(result)
        ids.extend([family] * len(result))
        seeds.extend([key] * len(result))
    names = ["image", "xy", "label", "aux", "varied", "cross", "lanes", "stratum", "perm"]
    data = {k: np.array(v) for k, v in zip(names, zip(*rows))}
    for k in ["xy", "aux", "varied"]:
        data[k] = data[k].astype(np.float32)
    return dict(**data, family=np.array(ids), seed=np.array(seeds))


def load_split(task, split, cache):
    path = Path(cache) / f"{task}-{split}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = build(task, split)
        np.savez(path, **data)
        return data
    with np.load(path, allow_pickle=False) as z:
        return dict(z)
