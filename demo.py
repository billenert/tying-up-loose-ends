"""Run the trained Local ViT on two drawings that differ by one crossing."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from research.models import Reader
from research.strands import construct, synthetic

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "weights" / "local_vit_pairs.pt"
DIGEST = "8250ede2231fda847a6029e507d04a5c43e9ef2b4bce4463476e088e60353f7c"
INK = "#122E40"
TEAL = "#00786C"
ROSE = "#D33855"


def load_model():
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("The checkpoint is missing or has changed. Restore weights/local_vit_pairs.pt.")
    net = Reader("vit_abs_local", 2115, 1, device="cpu")
    net.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    return net.eval()


def generate(seed, strands, crossings, query):
    pair = synthetic(seed, strands, crossings)
    if pair is None:
        raise ValueError("These curves fall outside the image. Try a different seed.")
    images = np.stack([item[0] for item in pair])
    xy = np.stack([item[1][query] for item in pair]).astype(np.float32)
    labels = np.array([item[2][query] for item in pair])
    assert np.array_equal(xy[0], xy[1]) and labels[0] != labels[1]
    return images, xy, labels


@torch.inference_mode()
def predict(net, images, xy):
    x = torch.from_numpy(images).float().unsqueeze(1) / 255
    coords = torch.from_numpy(xy).unsqueeze(1)
    logits, _ = net(x, coords)
    return logits[:, 0].sigmoid().cpu().numpy()


def answer(same):
    return "Same strand" if same else "Different strands"


def draw_scene(ax, variant, width, points, reveal):
    """Draw the generator's paths at display resolution. The model receives the 128 px raster and unmarked query coordinates."""
    curves, events = variant
    curves = np.stack(curves)
    first = np.linalg.norm(curves[:, 0] - points[0], axis=1).argmin()
    colors = [INK] * len(curves)
    if reveal:
        colors[first] = TEAL
    center = (curves.max((0, 1)) + curves.min((0, 1))) / 2
    box = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    span = float(max(np.ptp(curves, axis=(0, 1)) / [box.width*fw, box.height*fh])) * 1.17
    half = span * np.array([box.width*fw, box.height*fh]) / 2
    ax.set(xlim=(center[0]-half[0], center[0]+half[0]), ylim=(center[1]+half[1], center[1]-half[1]))
    ax.set_axis_off()

    def stroke(path, color, line_width):
        ax.plot(*path.T, lw=line_width*72/span, color=color, solid_capstyle="round", solid_joinstyle="round")

    for k, path in enumerate(curves):
        stroke(path, colors[k], width)
    for _, _, upper, pos in events:
        path = curves[upper, pos-18:pos+19]
        stroke(path, "white", width+3)
        stroke(path, colors[upper], width)
    ax.scatter(*points.T, s=420, c=ROSE, edgecolors="white", linewidths=2, zorder=5)


def render_pair(fig, variants, width, xy, probabilities):
    """Show the predicted answers below the generator's two highlighted paths."""
    for i, variant in enumerate(variants):
        cx = .25 + .5 * i
        ax = fig.add_axes([cx - .246, .195, .492, .81])
        draw_scene(ax, variant, width, xy[i], reveal=True)
        fig.text(cx, .113, answer(probabilities[i] >= .5), ha="center", va="center",
                 fontsize=23, weight="bold", color=INK)


def render(fig, variants, width, xy, labels, probabilities, phase):
    """Progressively show the input, each prediction, then the ground truth."""
    fig.clear()
    fig.patch.set_facecolor("white")
    def text(x, y, words, size, color=INK, weight="normal"):
        fig.text(x, y, words, fontsize=size, ha="center", va="center", color=color, weight=weight)
    text(.5, .908, "Are the two points on the same strand?", 33, weight="bold")
    text(.5, .826, "Local ViT   /   Same coordinates in both drawings", 18, "#465F6F")
    for i in range(2):
        cx = .257 + .486*i
        if i == 1 and phase < 2:
            continue
        n = len(variants[i][1])
        text(cx, .716, f"{n} crossing" + ("" if n == 1 else "s"), 23, weight="bold")
        ax = fig.add_axes([cx-.225, .292, .45, .37])
        draw_scene(ax, variants[i], width, xy[i], phase == 4)
        if phase >= (1 if i == 0 else 3):
            p = probabilities[i]
            text(cx, .221, answer(p >= .5), 25, weight="bold")
            text(cx, .151, f"Model score for same strand   {p:.2%}", 16.5, "#465F6F")
        else:
            text(cx, .221, "Input image and query", 21, "#465F6F")
        if phase == 4:
            text(cx, .066, "True answer: " + answer(labels[i]), 17.5, TEAL)
    if phase < 4:
        text(.5, .062, "Red dots mark the query coordinates.", 16, "#465F6F")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=34400181, help="Drawing seed")
    parser.add_argument("--strands", type=int, default=4, choices=range(2, 6))
    parser.add_argument("--crossings", type=int, default=3, choices=range(4), help="Crossing count before the edit")
    parser.add_argument("--query", type=int, default=0, choices=range(4))
    parser.add_argument("--output", type=Path, default=Path("prediction.png"))
    parser.add_argument("--show", action="store_true", help="Advance the demonstration with the space bar")
    parser.add_argument("--frames", type=Path, help="Save the five demonstration views as PNGs")
    args = parser.parse_args()
    torch.set_num_threads(2)
    images, xy, labels = generate(args.seed, args.strands, args.crossings, args.query)
    print(f"Drawing seed {args.seed}. Generated {args.strands} strands. Query {args.query}: {xy[0].astype(float).round(2).tolist()}")
    net = load_model()
    p = predict(net, images, xy)
    for i in range(2):
        print(f"{args.crossings+i} crossings   P(same) = {p[i]:.5f}   predicted: {answer(p[i]>=.5)}   actual: {answer(labels[i])}")
    variants, _, _, width = construct(args.seed, args.strands, args.crossings)
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pair = plt.figure(figsize=(12.8, 4.65), facecolor="white")
    render_pair(pair, variants, width, xy, p)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pair.savefig(args.output, dpi=180)
    plt.close(pair)
    print("Saved", args.output)
    if not (args.show or args.frames):
        return

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)

    def paint(step):
        render(fig, variants, width, xy, labels, p, step)
        fig.canvas.draw_idle()

    if args.frames:
        args.frames.mkdir(parents=True, exist_ok=True)
        for i in range(5):
            paint(i)
            fig.savefig(args.frames / f"demo_{i}.png", dpi=150)
    if args.show:
        paint(0)
        step = 0
        def advance(event):
            nonlocal step
            if event.key in (" ", "right", "left"):
                step = (step + (-1 if event.key == "left" else 1)) % 5
                paint(step)
        fig.canvas.mpl_connect("key_press_event", advance)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
