"""Rebuild the matched COCO 2017 person-pair cohorts from local COCO files."""

from pathlib import Path
import argparse
import collections
import gzip
import hashlib
import io
import json
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, label
import torch

if __package__:
    from .batches import transform
else:
    from batches import transform

Q = 32
RECORDS = Path(__file__).resolve().parent / "records"


def extract(f, out):
    buf = b""
    while b'"annotations": [' not in buf:
        x = f.read(1024 * 1024)
        if not x:
            raise ValueError("Missing header")
        buf += x
    header, buf = buf.split(b'"annotations": [', 1)
    images = {
        x["id"]: (x["height"], x["width"])
        for x in json.loads(header.rstrip(b", ") + b"}")["images"]
    }
    del header
    people = collections.defaultdict(list)
    crowded = set()
    n = 0
    while True:
        x = f.read(1024 * 1024)
        parts = (buf + x).split(b'},{"segmentation":')
        buf = parts.pop()
        for part in parts:
            n += 1
            if b'"category_id": 1,' not in part:
                continue
            a = json.loads(
                (part if part.startswith(b'{"segmentation":') else b'{"segmentation":' + part)
                + b"}"
            )
            if a["iscrowd"]:
                crowded.add(a["image_id"])
            else:
                people[a["image_id"]].append([a["id"], a["area"], a["bbox"], a["segmentation"]])
        if not x:
            break
    last = buf.split(b'}],"categories":')[0]
    a = json.loads(
        (last if last.startswith(b'{"segmentation":') else b'{"segmentation":' + last) + b"}"
    )
    if a["category_id"] == 1:
        if a["iscrowd"]:
            crowded.add(a["image_id"])
        else:
            people[a["image_id"]].append([a["id"], a["area"], a["bbox"], a["segmentation"]])
    print(out.name, len(images), n + 1, len(people), len(crowded), flush=True)
    assert (len(images), n + 1) in [(118287, 860001), (5000, 36781)]
    chosen = [i for i, v in people.items() if len(v) >= 2 and i not in crowded]
    chosen.sort(key=lambda i: hashlib.sha256(f"experiment-A-v1/{i}".encode()).digest())
    with gzip.open(out, "wt", compresslevel=1) as file:
        for i in chosen[:16500]:
            file.write(json.dumps([i, *images[i], people[i]], separators=(",", ":")) + "\n")
    print("available", len(chosen), "retained", min(len(chosen), 16500), flush=True)


def candidates(people):
    v = sorted(people, key=lambda a: (-a[1], a[0]))[:10]
    good = []
    for i, (_, area, (x, y, w, h), _) in enumerate(v):
        for j, (_, b, (xx, yy, ww, hh), _) in enumerate(v[:i]):
            a0 = min(x, xx)
            a1 = min(y, yy)
            width = max(x + w, xx + ww) - a0
            height = max(y + h, yy + hh) - a1
            d = max(width, height)
            if area < 400 or area * 108**2 < 160 * d * d:
                continue
            # Large visible bodies, including touching and separated people.
            good.append((area**0.5 / d, i, j, (a0 + width / 2, a1 + height / 2, d)))
    if not good:
        return None
    _, i, j, box = max(good)
    return [v[i], v[j]], box


def raster(pair, box):
    cx, cy, d = box

    def draw(polys):
        im = Image.new("L", (512, 512))
        painter = ImageDraw.Draw(im)
        for poly in polys:
            xy = (np.reshape(poly, (-1, 2)) - [cx, cy]) * (432 / d) + 256
            painter.polygon([tuple(x) for x in xy], fill=1)
        return np.asarray(im.resize((128, 128), Image.Resampling.NEAREST)) > 0

    return np.stack([draw(p[-1]) for p in pair])


def make(data):
    uid, h, w, people = data
    c = candidates(people)
    if c is None:
        return "small"
    pair, box = c
    masks = raster(pair, box)
    union = masks.any(0)
    inner = np.stack(
        [binary_erosion(m & ~masks[1 - i], structure=np.ones((3, 3))) for i, m in enumerate(masks)]
    )
    pts = [np.argwhere(m)[:, ::-1] for m in inner]
    if min(map(len, pts)) < 32:
        return "interior"
    rng = np.random.default_rng(29900000 + uid)
    # Draw both types of pair independently, intersect their signed offset sets.
    n = 6144

    def draws(i):
        return pts[i][rng.integers(len(pts[i]), size=n)]

    a, b, c, d = draws(0), draws(0), draws(1), draws(1)
    pos = np.concatenate([np.stack([a, b], 1), np.stack([c, d], 1)])
    neg = np.concatenate([np.stack([draws(0), draws(1)], 1), np.stack([draws(1), draws(0)], 1)])

    def lookup(q):
        diff = q[:, 1] - q[:, 0]
        keep = np.flatnonzero(((diff**2).sum(1) >= 12**2) & ((diff**2).sum(1) <= 84**2))
        ids = rng.permutation(keep)
        lut = np.full(65536, -1, np.int32)
        lut[(diff[ids, 0] + 128) * 256 + diff[ids, 1] + 128] = ids
        return lut

    pp, nn = lookup(pos), lookup(neg)
    joint = np.flatnonzero((pp >= 0) & (nn >= 0))
    if len(joint) < Q:
        return "offsets"
    k = rng.choice(joint, Q, replace=False)
    xy = np.stack([pos[pp[k]], neg[nn[k]]], 1)
    aux = np.stack([p[rng.choice(len(p), size=192, replace=len(p) < 192)] for p in pts])
    instances = inner[0].astype(np.uint8) + 2 * inner[1]
    z = instances[xy[..., 1], xy[..., 0]]
    assert (z > 0).all() and ((z[..., 0] == z[..., 1]) == [True, False]).all()
    assert np.all(np.diff(xy, axis=2)[:, 0] == np.diff(xy, axis=2)[:, 1])
    groups = label(union, structure=np.ones((3, 3)))[0]
    comp = groups[xy[..., 1], xy[..., 0]]
    cc = comp[..., 0] == comp[..., 1]
    hard = (comp == comp[:, 0, 0, None, None]).all(axis=(1, 2))
    # A non-learned rule can check whether the straight segment stays on the silhouette.
    seg = np.rint(
        xy[:, :, 0, None]
        + np.linspace(0, 1, 101)[None, None, :, None] * (xy[:, :, 1, None] - xy[:, :, 0, None])
    ).astype(int)
    line = union[seg[..., 1], seg[..., 0]].all(-1)
    return dict(
        image=union.astype("uint8"),
        inner=instances,
        xy=xy.astype("uint8"),
        aux=aux.astype("uint8"),
        uid=uid,
        person_ids=np.array([p[0] for p in pair]),
        cc=cc,
        hard=hard,
        line=line,
        box=np.array(box),
    )


def crop(raw, dimensions, box):
    with Image.open(io.BytesIO(raw)) as im:
        assert list(im.size) == dimensions, (im.size, dimensions)
        im = im.convert("RGB")
        cx, cy, d = box
        s = d / 108
        # Pixel boundaries at 0 and 128, matching the high-resolution polygon canvas.
        region = (cx - 64 * s, cy - 64 * s, cx + 64 * s, cy + 64 * s)
        return np.asarray(
            im.transform(
                (128, 128),
                Image.Transform.EXTENT,
                region,
                Image.Resampling.BICUBIC,
                fillcolor=(0, 0, 0),
            )
        )


def paired(z):
    rng = np.random.default_rng(510983)
    pairs = rng.permutation(len(z["uid"])).reshape(-1, 2)
    keys = []
    questions = []
    labels = []
    groups = []
    inner = z["inner"]
    for i, j in pairs:
        both = (inner[i] > 0) & (inner[j] > 0)
        xy = np.argwhere(both)[:, ::-1]
        if len(xy) < 2:
            continue
        a, b = inner[i][both], inner[j][both]
        cells = [np.where((a == u) & (b == v))[0] for u in (1, 2) for v in (1, 2)]
        edges = [(0, 1), (2, 3), (0, 2), (1, 3)]
        pool = []
        for u, v in edges:
            if not len(cells[u]) or not len(cells[v]):
                continue
            # Exhaust all candidates in small strata. Use a bounded sample in large ones.
            n = len(cells[u]) * len(cells[v])
            t = np.arange(n) if n <= 4096 else rng.choice(n, 4096, replace=False)
            left = cells[u][t // len(cells[v])]
            right = cells[v][t % len(cells[v])]
            ds = ((xy[left] - xy[right]) ** 2).sum(1)
            pool.extend(zip(left[(ds >= 144) & (ds <= 84**2)], right[(ds >= 144) & (ds <= 84**2)]))
        if not pool:
            continue
        k = len(keys)
        keys.append([i, j])
        for t in rng.permutation(len(pool))[:16]:
            p, q = pool[t]
            if rng.random() < 0.5:
                p, q = q, p
            assert (a[p] == a[q]) != (b[p] == b[q])
            labels.append([a[p] == a[q], b[p] == b[q]])
            questions.append(xy[[p, q]])
            groups.append(k)
    out = dict(
        scenes=np.array(keys),
        xy=np.array(questions),
        label=np.array(labels),
        group=np.array(groups),
    )
    assert len(set(out["scenes"].flat)) == 2 * len(keys) and np.all(out["label"].sum(1) == 1)
    return out


def prepare(annotations, images, cache):
    """Stream the official archive once per split. Keep the original ID ordering."""
    cache.mkdir(parents=True, exist_ok=True)
    ids = json.loads((RECORDS / "coco_ids.json").read_text())
    for source in ("train", "val"):
        people_path = cache / f"{source}.jsonl.gz"
        if not people_path.exists():
            with zipfile.ZipFile(annotations) as z:
                with z.open(f"annotations/instances_{source}2017.json") as f:
                    extract(f, people_path)
        with gzip.open(people_path, "rt") as f:
            stream = (json.loads(line) for line in f)
            for name in ("train", "validation") if source == "train" else ("test",):
                order = ids[name]
                rows = []
                for data in stream:
                    uid, h, w, _ = data
                    if uid != order[len(rows)]:
                        continue
                    row = make(data)
                    if isinstance(row, str):
                        raise ValueError(f"Failed to reconstruct image {uid}: {row}")
                    if images is not None:
                        path = images / f"{source}2017" / f"{uid:012d}.jpg"
                        row["rgb"] = crop(path.read_bytes(), [w, h], row["box"])
                    rows.append(row)
                    if len(rows) == len(order):
                        break
                if len(rows) != len(order):
                    raise ValueError(f"Incomplete {name} split. Check archive and ordering.")
                arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
                np.savez(cache / f"{name}.npz", **arrays)
                print(name, len(rows), flush=True)
                if name == "test":
                    pairs = paired(arrays)
                    with np.load(RECORDS / "decisions.npz") as d:
                        assert np.array_equal(pairs["label"], d["fixed_label"])
                        assert np.array_equal(pairs["group"], d["fixed_group"])
                    np.savez(cache / "paired.npz", **pairs)
                    print(len(pairs["scenes"]), "matched photo pairs")


def load(split, domain, cache, device):
    with np.load(cache / f"{split}.npz") as z:
        image = torch.as_tensor(z["image"], device=device, dtype=torch.float32)[:, None]
        if domain != "silhouette":
            if "rgb" not in z.files:
                raise ValueError("Prepare COCO again with --images for RGB inputs.")
            rgb = (
                torch.as_tensor(z["rgb"], device=device).permute(0, 3, 1, 2).contiguous().float()
                / 255.0
            )
            image = rgb * image if domain == "masked" else rgb
        return dict(
            x=image,
            xy=torch.as_tensor(z["xy"], device=device, dtype=torch.float32),
            aux=torch.as_tensor(z["aux"], device=device, dtype=torch.float32),
        )


def view(r, seed):
    x = r["x"]
    device = x.device
    gen = torch.Generator(device=device).manual_seed(seed)
    m = torch.eye(2, device=device).repeat(len(x), 1, 1)
    m[:, 0, 0] = torch.randint(2, (len(x),), generator=gen, device=device) * 2 - 1
    t = torch.randint(-6, 7, (len(x), 2), generator=gen, device=device).float()
    image, xy = transform(x, r["xy"], m, t, True)
    assert (xy == xy.round()).all() and xy.min() >= 0 and xy.max() < 128
    return dict(
        x=image, q=xy.reshape(len(x), 64, 2, 2), y=image.new_tensor([1.0, 0.0]).repeat(len(x), 32)
    )


def epoch_data(data, seed, ep):
    x = data["x"]
    n = len(x)
    device = x.device
    g = torch.Generator(device=device).manual_seed(1170000 * seed + ep)

    def rand(*size):
        return torch.rand(*size, device=device, generator=g)

    idx = torch.arange(n, device=device)
    order = torch.randperm(n, device=device, generator=g)
    offsets = torch.randint(32, (n,), device=device, generator=g)
    xy = data["xy"][idx, offsets]
    xy = torch.where((rand(n, 1, 1, 1) > 0.5), xy, xy.flip(2))
    aux = data["aux"][
        idx[:, None, None],
        torch.arange(2, device=device)[None, :, None],
        torch.randint(192, (n, 2, 6), device=device, generator=g),
    ]
    coords = torch.cat([xy.reshape(n, 4, 2), aux.reshape(n, 12, 2)], 1)
    a = (rand(n) - 0.5) * 0.22
    c, s = a.cos(), a.sin()
    m = torch.stack([c, -s, s, c], 1).reshape(n, 2, 2)
    m[:, :, 0] *= torch.sign(rand(n, 1) - 0.5)
    m *= 0.88 + 0.12 * rand(n, 1, 1)
    shift = 6 * rand(n, 2) - 3
    for ids in order.split(64):
        img, q = transform(x[ids], coords[ids], m[ids], shift[ids])
        yield img, q[:, :4], img.new_tensor([1.0, 0.0]).expand(len(img), 2), q[:, 4:]


@torch.no_grad()
def fixed(net, d, cache):
    """Use the same coordinates in paired photographs with opposite labels."""
    net.eval()
    device = d["x"].device
    with np.load(cache / "paired.npz") as archive:
        assert len(archive["scenes"]) == 249 and len(archive["xy"]) == 3984
        q = torch.as_tensor(archive["xy"], device=device, dtype=torch.float32).reshape(
            249, 16, 2, 2
        )
        ids = torch.as_tensor(archive["scenes"], device=device)
        logits = []
        for side in (0, 1):
            x = d["x"][ids[:, side]]
            outputs = [net(xs, qs)[0] for xs, qs in zip(x.split(32), q.split(32))]
            logits.append(torch.cat(outputs).flatten())
        hit = (torch.stack(logits, dim=1).cpu().numpy() >= 0) == archive["label"]
        return hit.reshape(249, 16, 2).mean(axis=(1, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations", required=True, type=Path, help="Official annotations_trainval2017.zip"
    )
    parser.add_argument(
        "--images", type=Path, help="Optional directory containing train2017/ and val2017/ JPEGs"
    )
    parser.add_argument("--cache", type=Path, default=Path("research_runs/data/coco"))
    args = parser.parse_args()
    prepare(args.annotations, args.images, args.cache)
