"""Compute-matched spatial backbones, 64-D point features and a common pair classifier."""

import torch
from torch import nn
from torch.nn import functional as F

KERNEL = 5
TRAIN_STEPS = 8


class ChannelNorm(nn.Module):
    """Layer normalization on channels separately at each spatial location."""

    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvGRU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.x = nn.Conv2d(c, 3 * c, 1)
        self.hgate = nn.Conv2d(c, 2 * c, KERNEL, padding=KERNEL // 2)
        self.hcand = nn.Conv2d(c, c, KERNEL, padding=KERNEL // 2)
        self.norm = nn.ModuleList(ChannelNorm(c) for _ in range(3))

    def prepare(self, x):
        return self.x(x).chunk(3, 1)

    def update(self, drive, h, aux, t):
        rx, zx, nx = drive
        rh, zh = self.hgate(h).chunk(2, 1)
        r = self.norm[0](rx + rh).sigmoid()
        z = self.norm[1](zx + zh).sigmoid()
        n = self.norm[2](nx + self.hcand(h * r)).tanh()
        return h + z * (n - h), aux


class HGRU(nn.Module):
    """Linsley et al. (2018), Eqs. 3–9. Spatial offsets share symmetric channel pairs."""

    def __init__(self, c):
        super().__init__()
        self.gain = nn.Conv2d(c, c, 1)
        self.mix = nn.Conv2d(c, c, 1)
        full = torch.empty(c, c, KERNEL, KERNEL)
        nn.init.xavier_uniform_(full)
        i, j = torch.triu_indices(c, c)
        indices = torch.empty(c, c, dtype=torch.long)
        indices[i, j] = torch.arange(len(i))
        indices[j, i] = torch.arange(len(i))
        self.register_buffer("channel_pairs", indices)
        self.lateral = nn.Parameter(full[i, j].clone())
        self.alpha = nn.Parameter(torch.ones(1, c, 1, 1))
        self.mu = nn.Parameter(torch.ones(1, c, 1, 1))
        self.kappa = nn.Parameter(torch.ones(1, c, 1, 1))
        self.beta = nn.Parameter(torch.ones(1, c, 1, 1))
        self.omega = nn.Parameter(torch.full((1, c, 1, 1), 0.1))
        self.eta = nn.Parameter(torch.ones(TRAIN_STEPS))
        with torch.no_grad():
            bias = torch.log(torch.empty(c).uniform_(1, TRAIN_STEPS - 1))
            self.gain.bias.copy_(bias)
            self.mix.bias.copy_(-bias)

    def prepare(self, x):
        return x, self.lateral[self.channel_pairs]

    def update(self, drive, h, aux, t):
        x, w = drive
        inh = F.conv2d(h * self.gain(h).sigmoid(), w, padding=KERNEL // 2)
        h1 = torch.tanh(x - inh * (self.alpha * h + self.mu))
        exc = F.conv2d(h1, w, padding=KERNEL // 2)
        new = torch.tanh(self.kappa * h1 + self.beta * exc + self.omega * h1 * exc)
        mix = self.mix(h1).sigmoid()
        return self.eta[min(t - 1, TRAIN_STEPS - 1)] * (h + mix * (new - h)), aux


def sample(feature, xy, stride):
    loc = (xy / stride).clamp(0, feature.shape[-1] - 1)
    lo = loc.floor().long()
    hi = (lo + 1).clamp_max(feature.shape[-1] - 1)
    wx, wy = (loc - lo).unbind(-1)
    wx = wx[..., None]
    wy = wy[..., None]
    grid = feature.permute(0, 2, 3, 1)
    ix = torch.arange(feature.shape[0], device=feature.device)[:, None]
    low = (1 - wx) * grid[ix, lo[..., 1], lo[..., 0]] + wx * grid[ix, lo[..., 1], hi[..., 0]]
    high = (1 - wx) * grid[ix, hi[..., 1], lo[..., 0]] + wx * grid[ix, hi[..., 1], hi[..., 0]]
    return (1 - wy) * low + wy * high


def angles(x, y):
    # Eight channels per axis, or four complex rotation planes.
    inv = 10000.0 ** (-torch.arange(0, 8, 2, device=x.device, dtype=x.dtype) / 8)
    return torch.cat((x[..., None] * inv, y[..., None] * inv), dim=-1)


def rotate(tensor, cos, sin):
    even = tensor[..., 0::2]
    odd = tensor[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


def _common_head():
    """Preserve the original RNG sequence when initializing the endpoint head.

    The earlier implementation obtained its head by constructing a full
    U-Net and keeping only the head. Draw identical unused weights in the
    same order so that fresh initialization also matches every checkpoint.
    """
    for c_in, c_out, k in [(1, 16, 5), (16, 32, 3), (32, 48, 3), (48, 64, 3)]:
        nn.Conv2d(c_in, c_out, k, stride=2, padding=k // 2)
    nn.Linear(1024, 64)
    nn.Linear(64, 1)
    head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))
    for c_in, c_out in [(64, 40), (40, 40), (40, 40), (104, 32), (80, 24), (56, 24)]:
        nn.Conv2d(c_in, c_out, 3, padding=1)
    nn.Linear(24, 64)
    return head


class EndpointViT(nn.Module):
    def __init__(self, tied, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.head = _common_head()
        self.patch = nn.Conv2d(1, 64, 8, stride=8)
        self.position = nn.Parameter(torch.empty(1, 256, 64))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                64, 4, 128, dropout=0.0, activation="gelu", norm_first=True, batch_first=True
            )
            for _ in range(1 if tied else 4)
        )
        self.out_norm = nn.LayerNorm(64)
        self.tied = tied


class PairModel(nn.Module):
    def __init__(self, arm, seed, device, local=False):
        super().__init__()
        self.arm = arm
        self.body = EndpointViT(arm == "loopvit", seed).to(device)
        self.local = local
        if local:
            if arm not in ("vit", "loopvit"):
                raise ValueError("Local attention applies only to transformers.")
            # Relative spatial biases guide three heads from local to regional context.
            # The fourth head retains ordinary whole-image attention.
            axis = torch.arange(16, dtype=torch.float32)
            grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(256, 2)
            distance = (grid[:, None] - grid[None, :]).square().sum(-1)
            self.register_buffer(
                "bias",
                torch.stack([-distance / (2 * s * s) for s in (1.0, 2.0, 4.0)] + [distance * 0]).to(
                    device
                ),
            )


PHOTOS = ("silhouette", "masked", "full")
TASKS = ("multi", "gap", "separated", "crossing", *PHOTOS)
BASE = ["cnn", "unet", "convgru", "hgru"]
ARCH = BASE + [
    a + "_" + p + "_" + b
    for a in ("vit", "loop")
    for p in ("abs", "rope")
    for b in ("global", "local")
]


def convolution(a, b, k=3, s=1, d=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride=s, dilation=d, padding=d * (k // 2)), nn.BatchNorm2d(b), nn.ReLU()
    )


class Spatial(nn.Module):
    def __init__(self, arm, seed, ch):
        super().__init__()
        self.arm = arm
        self.head = PairModel("vit", seed, "cpu").body.head
        torch.manual_seed(seed)
        if arm in ("cnn", "unet"):
            self.stem4 = nn.Sequential(convolution(ch, 20, 5, 2), convolution(20, 40, 3, 2))
            self.stem8 = convolution(40, 72, 3, 2)
            self.stem16 = convolution(72, 96, 3, 2)
            if arm == "cnn":
                self.mix = nn.Sequential(*[convolution(72, 72, d=i) for i in [1, 2, 4, 8]])
                self.proj = nn.Linear(96, 64)
            else:
                self.down = nn.Sequential(
                    convolution(96, 64, s=2), convolution(64, 64), convolution(64, 64)
                )
                self.up = nn.ModuleList(
                    [convolution(160, 48), convolution(120, 40), convolution(80, 40)]
                )
                self.proj = nn.Linear(40, 64)
        else:
            width, dec = (16, 40) if arm == "convgru" else (20, 32)
            self.stem4 = nn.Sequential(convolution(ch, 16, 5, 2), convolution(16, 32, 3, 2))
            self.stem8 = convolution(32, 48, 3, 2)
            self.drive = nn.Sequential(nn.Conv2d(48, width, 1), nn.ReLU())
            self.cell = (ConvGRU if arm == "convgru" else HGRU)(width)
            self.decode = convolution(32 + width, dec)
            self.proj = nn.Linear(dec, 64)

    def features(self, x, xy, steps):
        a = self.stem4(x)
        b = self.stem8(a)
        if self.arm == "cnn":
            grid = self.stem16(self.mix(b))
            return self.proj(sample(grid, xy, 16))
        if self.arm == "unet":
            c = self.stem16(b)
            grid = self.down(c)
            for skip, up in zip([c, b, a], self.up):
                grid = up(torch.cat([skip, F.interpolate(grid, scale_factor=2, mode="nearest")], 1))
        else:
            x = self.drive(b)
            drive = self.cell.prepare(x)
            h = torch.zeros_like(x)
            for t in range(1, steps + 1):
                h, _ = self.cell.update(drive, h, None, t)
            grid = self.decode(torch.cat([a, F.interpolate(h, scale_factor=2, mode="nearest")], 1))
        return self.proj(sample(grid, xy, 4))


class Reader(nn.Module):
    def __init__(self, name, seed, ch, device="cpu"):
        if name not in ARCH:
            raise ValueError(name)
        super().__init__()
        self.name = name
        self.steps = 8 if name in BASE[2:] else 4 if name not in BASE else 1
        if name in BASE:
            self.body = Spatial(name, seed, ch)
        else:
            a, pos, bias = name.split("_")
            base = PairModel("vit" if a == "vit" else "loopvit", seed, "cpu", local=bias == "local")
            self.body = base.body
            if ch == 3:
                torch.manual_seed(seed + 70000)
                self.body.patch = nn.Conv2d(3, 64, 8, stride=8)
            self.register_buffer("bias", base.bias if bias == "local" else None, persistent=False)
            if pos == "rope":
                del self.body.position
                axis = torch.arange(16, dtype=torch.float32)
                y, x = torch.meshgrid(axis, axis, indexing="ij")
                phase = angles(x.flatten(), y.flatten())
                self.register_buffer("cos", phase.cos(), persistent=False)
                self.register_buffer("sin", phase.sin(), persistent=False)
        self.to(device)

    def features(self, x, xy, steps=None):
        steps = steps or self.steps
        n = self.body
        if self.name in BASE:
            return n.features(x, xy, steps)
        z = n.patch(x).flatten(2).transpose(1, 2)
        if hasattr(n, "position"):
            z = z + n.position
        for t in range(steps):
            block = n.blocks[0 if n.tied else t]
            if self.bias is None and hasattr(n, "position"):
                z = block(z)
                continue
            att = block.self_attn
            qkv = F.linear(block.norm1(z), att.in_proj_weight, att.in_proj_bias)
            q, k, v = qkv.reshape(len(z), 256, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
            if hasattr(self, "cos"):
                q = rotate(q, self.cos, self.sin)
                k = rotate(k, self.cos, self.sin)
            z = z + att.out_proj(
                F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias)
                .transpose(1, 2)
                .reshape(len(z), 256, 64)
            )
            z = z + block.linear2(block.activation(block.linear1(block.norm2(z))))
        return sample(n.out_norm(z).transpose(1, 2).reshape(-1, 64, 16, 16), xy - 3.5, 8)

    def forward(self, x, q, extra=None, steps=None):
        xy = q.reshape(len(x), -1, 2)
        f = self.features(x, xy if extra is None else torch.cat([xy, extra], 1), steps)
        a, b = f[:, : xy.shape[1]].reshape(len(x), -1, 2, 64).unbind(2)
        out = self.body.head(torch.cat([a, b, a * b, abs(a - b)], -1)).squeeze(-1)
        return out, f[:, xy.shape[1] :]


def macs(name, ch):
    head = 256 * 64 + 64
    if name not in BASE:
        return 256 * 64 * 64 * ch + 4 * (256 * 8 * 64**2 + 2 * 256**2 * 64) + head
    if name in BASE[:2]:
        stem = 4096 * 25 * 20 * ch + 1024 * 20 * 40 * 9 + 256 * 40 * 72 * 9 + 64 * 72 * 96 * 9
        if name == "cnn":
            return stem + 4 * 256 * 9 * 72 * 72 + 2 * 96 * 64 + head
        return (
            stem
            + 16 * (96 * 64 + 2 * 64 * 64) * 9
            + (64 * 160 * 48 + 256 * 120 * 40 + 1024 * 80 * 40) * 9
            + 2 * 40 * 64
            + head
        )
    w, r = (16, 40) if name == "convgru" else (20, 32)
    stem = 4096 * 25 * 16 * ch + 1024 * 16 * 32 * 9 + 256 * 32 * 48 * 9
    return (
        stem
        + 256 * (48 * w + (3 * w * w if name == "convgru" else 0))
        + 8 * 256 * (75 if name == "convgru" else 52) * w * w
        + 1024 * 9 * (32 + w) * r
        + 2 * r * 64
        + head
    )
