"""RealPLKSR (Partial Large Kernel SR) - bản tự cài đặt, thân thiện ONNX (PixelShuffle thay DySample)."""
import torch, torch.nn as nn, torch.nn.functional as F

SIZES = {
    "tiny":   dict(dim=32, depth=6,  kernel=11, split=0.25),
    "small":  dict(dim=48, depth=8,  kernel=13, split=0.25),
    "medium": dict(dim=64, depth=12, kernel=17, split=0.25),
    "large":  dict(dim=96, depth=16, kernel=17, split=0.25),
}


class PLKConv(nn.Module):
    """Conv kernel lớn chỉ trên một phần kênh, phần còn lại đi thẳng."""
    def __init__(self, dim, k, split):
        super().__init__()
        self.pd = max(4, int(dim * split))
        self.conv = nn.Conv2d(self.pd, self.pd, k, 1, k // 2)

    def forward(self, x):
        return torch.cat([self.conv(x[:, :self.pd]), x[:, self.pd:]], 1)


class SLKA(nn.Module):
    """Sparse large-kernel attention: dw5x5 -> dw7x7 dilation 3 -> 1x1, nhân lại với đầu vào."""
    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.dwd = nn.Conv2d(dim, dim, 7, 1, 9, groups=dim, dilation=3)
        self.pw = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        return x * self.pw(self.dwd(self.dw(x)))


class PLKBlock(nn.Module):
    def __init__(self, dim, k, split, expand=2):
        super().__init__()
        self.mix = nn.Sequential(nn.Conv2d(dim, dim * expand, 3, 1, 1), nn.GELU(),
                                 nn.Conv2d(dim * expand, dim, 1))
        self.plk = PLKConv(dim, k, split)
        self.attn = SLKA(dim)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        return x + self.proj(self.attn(self.plk(self.mix(x))))


class RealPLKSR(nn.Module):
    def __init__(self, dim=48, depth=8, kernel=13, split=0.25, scale=4):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(3, dim, 3, 1, 1)
        self.body = nn.Sequential(*[PLKBlock(dim, kernel, split) for _ in range(depth)])
        self.fuse = nn.Conv2d(dim, dim, 3, 1, 1)
        self.up = nn.Sequential(nn.Conv2d(dim, 3 * scale * scale, 3, 1, 1), nn.PixelShuffle(scale))

    def forward(self, x):
        f = self.head(x)
        f = self.fuse(self.body(f)) + f
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return self.up(f) + base


def build_model(size_cfg):
    return RealPLKSR(**size_cfg)
