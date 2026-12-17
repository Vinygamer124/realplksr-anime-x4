import torch, torch.nn as nn, torch.nn.functional as F, torchvision


def charbonnier(a, b, eps=1e-3):
    return torch.sqrt((a - b) ** 2 + eps ** 2).mean()


_SX = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])


def gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def grad_mag(x):
    g = gray(x)
    kx = _SX.to(x.device, x.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gx, gy = F.conv2d(g, kx, padding=1), F.conv2d(g, ky, padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)


def edge_loss(a, b):
    return F.l1_loss(grad_mag(a), grad_mag(b))


def fft_loss(a, b):
    fa = torch.log1p(torch.fft.rfft2(a.float(), norm="ortho").abs())
    fb = torch.log1p(torch.fft.rfft2(b.float(), norm="ortho").abs())
    return F.l1_loss(fa, fb)


class VGGLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
        self.net = vgg.features[:18].eval()  # tới relu3_4
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, a, b):
        return F.l1_loss(self.net((a - self.m) / self.s), self.net((b - self.m) / self.s))


class PatchDisc(nn.Module):
    def __init__(self, nf=48):
        super().__init__()
        sn = nn.utils.spectral_norm
        L = lambda: nn.LeakyReLU(0.2, True)
        self.net = nn.Sequential(
            nn.Conv2d(3, nf, 3, 1, 1), L(),
            sn(nn.Conv2d(nf, nf * 2, 4, 2, 1)), L(),
            sn(nn.Conv2d(nf * 2, nf * 4, 4, 2, 1)), L(),
            sn(nn.Conv2d(nf * 4, nf * 4, 3, 1, 1)), L(),
            nn.Conv2d(nf * 4, 1, 3, 1, 1))

    def forward(self, x):
        return self.net(x)
