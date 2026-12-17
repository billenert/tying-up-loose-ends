"""Run a saved checkpoint on every benchmark drawing and measure clustering."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch

if __package__:
    from .batches import tensors
    from .models import Reader, ARCH, TASKS, PHOTOS
    from . import controls, people
    from .geometry import measure
    from .metrics import arrays, records, per_family
else:
    from batches import tensors
    from models import Reader, ARCH, TASKS, PHOTOS
    import controls
    import people
    from geometry import measure
    from metrics import arrays, records, per_family

DEFAULT = Path(__file__).resolve().parents[1] / "weights/local_vit_pairs.pt"


@torch.inference_mode()
def predict(net, d, batch_size=32):
    net.eval()
    return torch.cat(
        [net(x, q)[0] for x, q in zip(d["x"].split(batch_size), d["q"].split(batch_size))]
    )


def run(net, device, all_stages=False, reference=None):
    test, extra = arrays("test"), arrays("extra")
    pred = np.concatenate([predict(net, tensors(z, device)).cpu().numpy() for z in (test, extra)])
    scores = per_family(pred, test, extra)
    print(" ".join(f"{k}={v.mean():.2%}" for k, v in scores.items()))
    stages = measure(net, arrays("geometry"), all_stages)
    for k, v in stages.items():
        print(f"{k:16} ARI {v['ari'].mean():.4f}    cosine gap {v['all'].mean():.4f}")
    if reference:
        ref = arrays("logits")[reference]
        print(
            f"Agreement with the archived model on {ref.size} decisions: {np.mean((pred >= 0) == (ref >= 0)):.3%}"
        )
        if not np.allclose(ref, pred, atol=5e-4, rtol=1e-4):
            raise ValueError("Logits disagree with the archived GPU output beyond tolerance.")
    return scores, stages


def secondary(net, task, cache, device):
    if task in PHOTOS:
        data = people.load("test", task, cache / "coco", device)
        test = people.view(data, 530002)
        fixed = people.fixed(net, data, cache / "coco")
        print(f"Fixed-coordinate accuracy {fixed.mean():.2%}")
    else:
        test = tensors(controls.load_split(task, "test", cache), device)
    hit = (predict(net, test) >= 0) == test["y"]
    print(f"{task} accuracy {hit.float().mean().item():.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="multi")
    parser.add_argument("--cache", type=Path, default=Path("research_runs/data"))
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    parser.add_argument("--model", choices=ARCH, default="vit_abs_local")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--all-stages", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    if args.task != "multi" and args.weights.resolve() == DEFAULT.resolve():
        parser.error(
            "The bundled weight is a multi-strand model. Supply a matching --weights file."
        )
    if args.task != "multi" and args.all_stages:
        parser.error("--all-stages is for the multi-strand analysis.")
    net = Reader(args.model, 2115, 3 if args.task in ("full", "masked") else 1, args.device).eval()
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    ref = next((r["id"] for r in records("checkpoints") if r["sha256"] == digest), None)
    if args.weights.resolve() == DEFAULT.resolve() and ref != "2115-multi-vit_abs_local-pairs":
        raise ValueError(
            "Unexpected bundled checkpoint. See records/checkpoints.csv for its SHA-256."
        )
    net.load_state_dict(torch.load(args.weights, map_location=args.device, weights_only=True))
    if args.task == "multi":
        run(net, args.device, args.all_stages, ref)
    else:
        secondary(net, args.task, args.cache, args.device)


if __name__ == "__main__":
    main()
