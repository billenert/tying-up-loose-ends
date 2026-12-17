"""Exercise all twelve architectures and gradient paths on a few CPU examples."""

import numpy as np
import torch

if __package__:
    from .models import ARCH, Reader, macs
    from .strands import build
    from .batches import epoch, tensors
    from .geometry import stages
    from .train import objective
    from .metrics import arrays
else:
    from models import ARCH, Reader, macs
    from strands import build
    from batches import epoch, tensors
    from geometry import stages
    from train import objective
    from metrics import arrays


def main():
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    test = build("test", count=9)
    archived = arrays("test")
    for key in ("label", "lanes", "cross", "family", "seed", "xy"):
        assert np.array_equal(test[key], archived[key][:18]), key
    if not np.array_equal(test["image"], archived["image"][:18]):
        print("The renderer differs from the archived raster. Check Pillow version.")
    tr = tensors(build("train", count=3), "cpu", training=True)
    batch = next(epoch(tr, 2115, 1, batch_size=2))
    x, q, y, e = batch
    assert x.shape == (2, 1, 128, 128) and q.shape == (2, 12, 2) and e.shape == (2, 12, 2)
    assert torch.equal(y.sum(1), torch.tensor([3.0, 3.0]))
    for name in ARCH:
        net = Reader(name, 2115, 1).eval()
        with torch.no_grad():
            logits, features = net(x, q, e)
            assert logits.shape == y.shape and features.shape == (2, 12, 64)
            assert torch.isfinite(logits).all()
            assert torch.allclose(
                features, dict(stages(net, x, e))["readout"], atol=1e-5, rtol=1e-5
            )
            assert torch.allclose(logits, net(x, q)[0], atol=1e-5, rtol=1e-5)
        print(
            f"{name:20} {sum(p.numel() for p in net.parameters()):7,d} parameters  {2 * macs(name, 1) / 1e6:5.1f} MFLOPs"
        )
    net = Reader("vit_abs_local", 2115, 1)
    original = None
    for study, loss in [
        ("benchmark", "binary"),
        ("benchmark", "pairs"),
        ("depth", "block3"),
        ("depth", "readout"),
        ("timing", "early"),
        ("timing", "late"),
    ]:
        net.zero_grad(set_to_none=True)
        bce, aux = objective(net, batch, study, loss, 1)
        if original is None:
            original = bce.detach()
        assert torch.allclose(original, bce) and torch.isfinite(aux)
        if loss in ("binary", "late"):
            assert float(aux) == 0
            bce.backward()
        else:
            aux.backward()
            for name, p in net.named_parameters():
                active = p.grad is not None and torch.any(p.grad != 0)
                if name.startswith("body.head."):
                    assert not active
                if name in ("body.out_norm.weight", "body.blocks.3.linear1.weight"):
                    assert bool(active) == (loss != "block3")
            assert net.body.patch.weight.grad.abs().sum() > 0
    print("Generator, augmentation, inference, layer features and loss gradients passed.")


if __name__ == "__main__":
    main()
