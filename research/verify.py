"""Recompute multi-strand tables and geometry diagnostics offline, without PyTorch."""

from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr, rankdata

if __package__:
    from .metrics import records, arrays, per_family, paired_interval, grouped
else:
    from metrics import records, arrays, per_family, paired_interval, grouped


def check(a, b):
    np.testing.assert_allclose(a, float(b), atol=1e-7, rtol=0)


def other_tasks():
    """Re-score packed decisions on all six secondary tasks without distributing photos."""
    d = arrays("decisions")

    def predictions(key, shape):
        return np.unpackbits(d[key], count=int(np.prod(shape))).reshape(shape).astype(bool)

    assert np.all(d["fixed_label"].sum(axis=1) == 1)
    count = 0
    for r in records("benchmark"):
        task = r["task"]
        if task == "multi" or r["metric"] not in ("accuracy", "fixed"):
            continue
        outcomes = []
        for seed in [2115, 2116, 2117]:
            key = f"{seed}-{task}-{r['model']}-{r['loss']}"
            if r["metric"] == "fixed":
                y = d["fixed_label"]
                hit = predictions(key + "-fixed", y.shape) == y
                result = grouped(hit, d["fixed_group"])
            elif task in ("full", "masked", "silhouette"):
                y = np.tile([1, 0], (640, 32))
                result = (predictions(key, y.shape) == y).mean(1)
            else:
                y = d[task + "_label"]
                result = grouped(predictions(key, y.shape) == y, d[task + "_family"])
            assert len(result) == int(r["n"])
            check(result.mean(), r["seed" + str(seed)])
            outcomes.append(result.mean())
            count += int(r["metric"] == "accuracy")
        check(np.mean(outcomes), r["mean"])
    assert count == 432
    print("Verified 432 additional test runs, including the fixed-coordinate photo comparisons.")


def timing_scores(test, extra):
    timing = arrays("timing_logits")
    assert len(timing) == 15
    agg = defaultdict(list)
    for row in records("timing"):
        key = f"{row['schedule']}-{row['seed']}-100"
        metrics = per_family(timing[key], test, extra)
        for name, values in metrics.items():
            check(values.mean(), row[name])
        agg[row["schedule"]].append(metrics["cross4"].mean())
    print("Epoch 100 timing study, four crossings")
    for name, values in agg.items():
        assert len(values) == 3
        print(f"{name:9}  {np.mean(values):.2%}")


def main():
    test, extra, geo = [arrays(s) for s in ("test", "extra", "geometry")]
    logits, geometry = arrays("logits"), arrays("scene_metrics")
    assert len(logits) == len(geometry) == 81
    assert not np.intersect1d(test["seed"], extra["seed"]).size
    for split in (test, extra):
        assert np.all(split["label"].sum(axis=1) == 2)
        assert np.array_equal(split["xy"][::2], split["xy"][1::2])
        assert np.all(split["label"][::2] != split["label"][1::2])
    assert np.array_equal(test["image"][geo["indices"]], geo["image"][..., 0])
    assert len(np.unique(geo["families"])) == 108 and len(geo["other"]) == 648
    scores = {k: per_family(v, test, extra) for k, v in logits.items()}
    for value in scores.values():
        assert [len(value[k]) for k in ("familiar", "cross4", "strand5", "joint")] == [
            432,
            192,
            192,
            96,
        ]
    checkpoints = records("checkpoints")
    ref = [r for r in records("configurations") if r["task"] == "multi"]
    assert len(checkpoints) == 72 and len(ref) == 24
    groups = defaultdict(list)
    for r in checkpoints:
        key = r["id"]
        results = scores[key]
        gap, ari = geometry[key].mean(1)
        for k, col in [
            ("familiar", "id_all"),
            ("cross4", "shift_acc"),
            ("strand5", "extra_more_strands"),
            ("joint", "extra_both_unseen"),
        ]:
            check(results[k].mean(), r[col])
        check(ari, r["ari"])
        check(gap, r["gap"])
        held = geo["other"]
        accuracy = ((logits[key][held] >= 0) == test["label"][held]).mean()
        check(accuracy, r["id_acc"])
        groups[r["model"], r["loss"]].append(
            [
                results["familiar"].mean(),
                results["cross4"].mean(),
                results["strand5"].mean(),
                ari,
                gap,
                accuracy,
            ]
        )
    print("Validation-selected checkpoints. Mean of three seeds per condition.")
    print(
        f"{'Architecture':20}  {'Loss':7}  {'Familiar':>9}  {'Cross 4':>9}  {'Strand 5':>9}  {'ARI':>7}  {'Gap':>7}"
    )
    rows = []
    for r in ref:
        k = r["model"], r["loss"]
        assert len(groups[k]) == 3
        v = np.mean(groups[k], axis=0)
        for x, name in zip(
            v, ["id_all", "shift_acc", "extra_more_strands", "ari", "gap", "id_acc"]
        ):
            check(x, r[name])
        print(
            f"{k[0]:20}  {k[1]:7}  {v[0]:9.1%}  {v[1]:9.1%}  {v[2]:9.1%}  {v[3]:7.3f}  {v[4]:7.3f}"
        )
        rows.append([*v, float(k[1] == "pairs")])
    _, target, _, ari, gap, held, aux = np.asarray(rows).T
    controls = np.column_stack([np.ones(len(ref)), rankdata(held), aux])

    def residual(v):
        y = rankdata(v)
        return y - controls @ np.linalg.lstsq(controls, y, rcond=None)[0]

    for key, features in [("ari", ari), ("gap", gap)]:
        rho = spearmanr(features, target).statistic
        partial = np.corrcoef(residual(features), residual(target))[0, 1]
        archived = next(
            r
            for r in records("correlations")
            if (r["task"], r["outcome"], r["loss"], r["metric"])
            == ("multi", "shift_acc", "all", key)
        )
        check(rho, archived["rho"])
        check(partial, archived["partial"])
        print(f"Four crossings vs. {key}: Spearman rho {rho:.3f}, adjusted {partial:.3f}")
    labels = np.array([r["model"] for r in ref])
    for name, columns in [("baseline", []), ("gap+ari", [gap, ari])]:
        x = np.column_stack([np.ones(len(ref)), aux, held, *columns])
        pred = np.empty_like(target)
        for model in np.unique(labels):
            mask = labels == model
            w = np.linalg.lstsq(x[~mask], target[~mask], rcond=1e-9)[0]
            pred[mask] = np.clip(x[mask] @ w, 0, 1)
        mae = np.abs(pred - target).mean()
        archived = next(
            r
            for r in records("cross_validation")
            if (r["task"], r["blocking"], r["id_set"], r["features"])
            == ("multi", "model", "id_acc", name)
        )
        check(mae, archived["mae"])
        print(f"Leave-one-architecture-out MAE ({name}): {mae * 100:.2f} points")
    print("\nSeparate Local ViT centroid experiment at epoch 100.")
    depth = records("depth")
    assert len(depth) == 9
    for row in depth:
        key = f"{row['seed']}-{row['arm']}-100"
        for k, v in scores[key].items():
            check(v.mean(), row[k])
        for k, v in zip(["cosine_gap", "ari", "block3_ari", "block4_ari"], geometry[key]):
            check(v.mean(), row[k])
    cross = {}
    for arm in ("binary", "block3", "readout"):
        keys = [f"{s}-{arm}-100" for s in [2115, 2116, 2117]]
        cross[arm] = np.stack([scores[k]["cross4"] for k in keys])
        print(
            f"{arm:9}  4 crossings {cross[arm].mean():.2%}  5 strands {np.mean([scores[k]['strand5'] for k in keys]):.2%}"
        )
    for arm in ("block3", "readout"):
        diff = cross[arm] - cross["binary"]
        lo, hi = 100 * paired_interval(diff)
        archived = next(
            r
            for r in records("depth_differences")
            if r["metric"] == "cross4" and r["comparison"] == arm + " - binary"
        )
        check(lo / 100, archived["lo"])
        check(hi / 100, archived["hi"])
        print(
            f"{arm:9}  Four-crossing gain {diff.mean() * 100:+.1f} points, family bootstrap 95% interval [{lo:.1f}, {hi:.1f}]"
        )
    print("Verified all 72 multi-strand benchmark runs and all 9 placement runs.")
    timing_scores(test, extra)
    other_tasks()


if __name__ == "__main__":
    main()
