"""Question accuracy. Independent source geometries receive equal weight."""

from pathlib import Path
import csv
import numpy as np

RECORDS = Path(__file__).resolve().parent / "records"


def records(name):
    with (RECORDS / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def arrays(name):
    with np.load(RECORDS / f"{name}.npz", allow_pickle=False) as z:
        return dict(z)


def grouped(values, family):
    _, idx = np.unique(family, return_inverse=True)
    return np.bincount(idx, weights=values.reshape(len(values), -1).mean(1)) / np.bincount(idx)


def per_family(logits, test, extra):
    """Return vectors. Extra contains both the harder drawings and their controls."""
    n = len(test["label"])
    if logits.shape != (n + len(extra["label"]), 4) or not np.isfinite(logits).all():
        raise ValueError("Expected four finite logits per drawing, test first, extra second.")
    familiar = (logits[:n] >= 0) == test["label"]
    shifted = (logits[n:] >= 0) == extra["label"]
    lanes, cross = extra["lanes"], extra["cross"]
    masks = {
        "cross4": (lanes < 5) & (cross == 4),
        "strand5": (lanes == 5) & (cross <= 3),
        "joint": (lanes == 5) & (cross == 4),
    }
    result = {"familiar": grouped(familiar, test["family"])}
    for k, mask in masks.items():
        result[k] = grouped(shifted[mask], extra["family"][mask])
    mask = (lanes < 5) & (extra["stratum"] == 3)
    assert np.array_equal(extra["family"][mask][::2], extra["family"][mask][1::2])
    result["cross4_both"] = shifted[mask].reshape(-1, 2, 4).all(1).mean(1)
    return result


def paired_interval(difference, draws=5000):
    """Resample independent families conditional on the fitted seeds."""
    effects = difference.mean(axis=0)
    n = len(effects)
    rng = np.random.default_rng(3631 + n)
    weights = rng.multinomial(n, np.ones(n) / n, size=draws) / n
    return np.quantile(weights @ effects, [0.025, 0.975])
