"""Fit one benchmark model or one matched centroid control."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

if __package__:
    from .models import ARCH, Reader, PHOTOS, TASKS
    from . import people, controls
    from .strands import load_split
    from .batches import epoch, tensors
    from .losses import affinity_loss, centroid_forward, terms
    from .evaluate import predict
else:
    from models import ARCH, Reader, PHOTOS, TASKS
    import people
    import controls
    from strands import load_split
    from batches import epoch, tensors
    from losses import affinity_loss, centroid_forward, terms
    from evaluate import predict

OPTIONS = {
    "benchmark": ("binary", "pairs"),
    "depth": ("binary", "block3", "readout"),
    "timing": ("constant", "early", "late"),
}


def objective(net, batch, study, loss, ep):
    x, q, y, extra = batch
    if study == "benchmark":
        logits, features = net(x, q, extra if loss == "pairs" else None)
        penalty = affinity_loss(features) if loss == "pairs" else logits.new_zeros(())
    else:
        if study == "depth":
            arm = loss
            coefficient = 0.25 if arm != "binary" else 0.0
        else:
            coefficient = {"constant": 1.0, "early": 2.0 * (ep <= 50), "late": 2.0 * (ep > 50)}[
                loss
            ]
            arm = "readout" if coefficient else "binary"
        logits, features = centroid_forward(net, x, q, extra, arm)
        penalty = logits.new_zeros(())
        if coefficient:
            compact, separate, _ = terms(features)
            penalty = coefficient * (compact + separate).mean()
    return F.binary_cross_entropy_with_logits(logits, y), penalty


def fit(model, seed, study, loss, training, validation, folder, epochs, task="multi"):
    """Apply the same shuffle and augmentation seed at each epoch in each arm."""
    device = training["x"].device
    real = task in PHOTOS
    net = Reader(model, seed, training["x"].size(1), device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0005, weight_decay=0.01, fused=device.type == "cuda"
    )
    history = []
    stale = 0
    best = reference = float("inf")
    for ep in range(1, epochs + 1):
        net.train()
        if real:
            opt.param_groups[0]["lr"] = 0.0005 if ep <= 60 else 0.00015
        batches = (
            people.epoch_data(training, seed, ep) if real else epoch(training, seed, ep, task=task)
        )
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            binary, auxiliary = objective(net, batch, study, loss, ep)
            (binary + auxiliary).backward()
            opt.step()
        if ep % (2 if real else 5) and ep != epochs:
            continue
        pred = predict(net, validation, batch_size=128)
        val = F.binary_cross_entropy_with_logits(pred, validation["y"]).item()
        acc = ((pred >= 0) == validation["y"]).float().mean().item()
        history.append(dict(epoch=ep, val_loss=val, val_acc=acc, lr=opt.param_groups[0]["lr"]))
        print(
            f"{model} {study}/{loss}, seed {seed}, epoch {ep}: validation BCE {val:.4f}, accuracy {acc:.2%}",
            flush=True,
        )
        (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if study == "benchmark" and val < best:
            best = val
            torch.save(net.state_dict(), folder / "best.pt")
        if (study != "benchmark" and (ep % 10 == 0 or ep == epochs)) or (
            study == "benchmark" and ep in (20, 80 if real else 100)
        ):
            torch.save(net.state_dict(), folder / f"epoch-{ep:03}.pt")
        if study == "benchmark" and ep >= 100:
            if ep == 100 or val < reference - 0.001:
                reference = best
                stale = 0
            else:
                stale += 5
                if stale % 10 == 0:
                    opt.param_groups[0]["lr"] *= 0.5
            if stale >= 30:
                break
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="multi")
    parser.add_argument("--study", choices=OPTIONS, default="benchmark")
    parser.add_argument(
        "--loss", choices=sorted({x for values in OPTIONS.values() for x in values}), required=True
    )
    parser.add_argument("--model", choices=ARCH, default="vit_abs_local")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--seed", type=int, default=2115)
    parser.add_argument("--output", type=Path, default=Path("research_runs"))
    parser.add_argument(
        "--epochs", type=int, help="Shorter debugging budget. Omit to use the reported schedule."
    )
    args = parser.parse_args()
    if args.loss not in OPTIONS[args.study]:
        parser.error(f"{args.study} supports {OPTIONS[args.study]}")
    if args.study != "benchmark" and (args.model != "vit_abs_local" or args.task != "multi"):
        parser.error("Depth and timing experiments use vit_abs_local.")
    limit = 80 if args.task in PHOTOS else 160 if args.study == "benchmark" else 100
    if args.epochs is None:
        args.epochs = limit
    if not 1 <= args.epochs <= limit:
        parser.error(f"Expected 1 to {limit} epochs.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable.")
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    task_prefix = "" if args.task == "multi" else args.task + "-"
    folder = args.output / f"{task_prefix}{args.study}-{args.model}-{args.loss}-{args.seed}"
    cache = args.output / "data"
    if args.task in PHOTOS and not (cache / "coco" / "train.npz").exists():
        parser.error("Run people.py to prepare COCO first.")
    if folder.exists():
        parser.error(f"{folder} exists. Use another --output directory.")
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    print("Generating or loading split data...", flush=True)
    if args.task in PHOTOS:
        training = people.load("train", args.task, cache / "coco", args.device)
        validation = people.view(
            people.load("validation", args.task, cache / "coco", args.device), 530001
        )
    else:

        def get_split(name):
            return (
                load_split(name, cache)
                if args.task == "multi"
                else controls.load_split(args.task, name, cache)
            )

        training = tensors(get_split("train"), args.device, training=True)
        validation = tensors(get_split("validation"), args.device)
    fit(
        args.model,
        args.seed,
        args.study,
        args.loss,
        training,
        validation,
        folder,
        args.epochs,
        args.task,
    )


if __name__ == "__main__":
    main()
