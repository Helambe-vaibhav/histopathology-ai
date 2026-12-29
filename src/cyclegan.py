"""
cyclegan.py
-----------
Lightweight, 4GB-VRAM-safe CycleGAN for unpaired H&E histopathology stain
normalization and augmentation (256x256 tiles).

Architecture:
    - Generators (G_AB: A->B, G_BA: B->A): ResNet with 6 residual blocks,
      InstanceNorm2d, ReflectionPad2d, base channels ngf=32.
    - Discriminators (D_A, D_B): 70x70 PatchGAN, InstanceNorm2d, ndf=32.
    - Losses: LSGAN adversarial + Cycle-Consistency L1 + Identity L1.
    - Stability: CPU-backed ImagePool(50) replay buffer.
"""

import random
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Weight Initialization (CycleGAN / pix2pix standard: N(0, 0.02))
# ---------------------------------------------------------------------------

def init_weights(net: nn.Module, init_gain: float = 0.02) -> None:
    def init_func(m: nn.Module):
        classname = m.__class__.__name__
        if hasattr(m, "weight") and (
            classname.find("Conv") != -1 or classname.find("Linear") != -1
        ):
            nn.init.normal_(m.weight.data, 0.0, init_gain)
            if hasattr(m, "bias") and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find("BatchNorm2d") != -1:
            nn.init.normal_(m.weight.data, 1.0, init_gain)
            nn.init.constant_(m.bias.data, 0.0)

    net.apply(init_func)


# ---------------------------------------------------------------------------
# Generator: ResNet (6 residual blocks, InstanceNorm, ReflectionPad)
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=True),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=True),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResNetGenerator(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        ngf: int = 32,
        n_residual_blocks: int = 6,
    ):
        super().__init__()
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, ngf, kernel_size=7, bias=True),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
        ]

        # Downsampling (2 stages -> 4x spatial reduction)
        in_f = ngf
        for _ in range(2):
            out_f = in_f * 2
            layers += [
                nn.Conv2d(in_f, out_f, kernel_size=3, stride=2, padding=1, bias=True),
                nn.InstanceNorm2d(out_f),
                nn.ReLU(inplace=True),
            ]
            in_f = out_f

        # Residual bottleneck
        for _ in range(n_residual_blocks):
            layers.append(ResidualBlock(in_f))

        # Upsampling (2 stages via Resize-Conv to eliminate checkerboard artifacts)
        for _ in range(2):
            out_f = in_f // 2
            layers += [
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_f, out_f, kernel_size=3, stride=1, padding=0, bias=True),
                nn.InstanceNorm2d(out_f),
                nn.ReLU(inplace=True),
            ]
            in_f = out_f

        # Output layer -> [-1, 1]
        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, out_channels, kernel_size=7, bias=True),
            nn.Tanh(),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ---------------------------------------------------------------------------
# Discriminator: 70x70 PatchGAN
# ---------------------------------------------------------------------------

class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 3, ndf: int = 32, n_layers: int = 3):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers += [
                nn.Conv2d(
                    ndf * nf_mult_prev,
                    ndf * nf_mult,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=True,
                ),
                nn.InstanceNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        layers += [
            nn.Conv2d(
                ndf * nf_mult_prev,
                ndf * nf_mult,
                kernel_size=4,
                stride=1,
                padding=1,
                bias=True,
            ),
            nn.InstanceNorm2d(ndf * nf_mult),
            nn.LeakyReLU(0.2, inplace=True),
            # LSGAN raw score map (no sigmoid)
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ---------------------------------------------------------------------------
# Replay Buffer (CPU-backed to save GPU VRAM)
# ---------------------------------------------------------------------------

class ImagePool:
    """Stores previously generated images to stabilize discriminator updates."""

    def __init__(self, pool_size: int = 50):
        self.pool_size = pool_size
        self.images = []

    def query(self, images: torch.Tensor) -> torch.Tensor:
        if self.pool_size <= 0:
            return images
        device = images.device
        returned = []
        for img in images.detach():
            img_cpu = img.unsqueeze(0).cpu()
            if len(self.images) < self.pool_size:
                self.images.append(img_cpu)
                returned.append(img_cpu)
            else:
                if random.random() > 0.5:
                    idx = random.randint(0, self.pool_size - 1)
                    tmp = self.images[idx].clone()
                    self.images[idx] = img_cpu
                    returned.append(tmp)
                else:
                    returned.append(img_cpu)
        return torch.cat(returned, dim=0).to(device)


# ---------------------------------------------------------------------------
# Inference Helper (loads trained G_AB once and translates RGB uint8 images)
# ---------------------------------------------------------------------------

class CycleGANStainNormalizer:
    """Drop-in stain normalizer using a trained CycleGAN generator G_AB."""

    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        ngf: int = 32,
        n_residual_blocks: int = 6,
    ):
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        cfg = ckpt.get("config", {})
        ngf = cfg.get("ngf", ngf)
        n_residual_blocks = cfg.get("n_residual_blocks", n_residual_blocks)

        self.netG_AB = ResNetGenerator(ngf=ngf, n_residual_blocks=n_residual_blocks).to(self.device)
        state = ckpt["G_AB"] if "G_AB" in ckpt else ckpt
        self.netG_AB.load_state_dict(state)
        self.netG_AB.eval()

    @torch.no_grad()
    def normalize_pil(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        out = self.normalize_np(arr)
        return Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8))

    @torch.no_grad()
    def normalize_np(self, img_float01: np.ndarray) -> np.ndarray:
        """Translate HxWx3 float32 [0,1] RGB image from Domain A -> Domain B."""
        x = torch.from_numpy(img_float01).permute(2, 0, 1).unsqueeze(0).to(self.device)
        x = x * 2.0 - 1.0  # [0, 1] -> [-1, 1]
        y = self.netG_AB(x)
        y = (y.squeeze(0).permute(1, 2, 0).cpu().numpy() + 1.0) * 0.5
        return np.clip(y, 0.0, 1.0).astype(np.float32)

    @torch.no_grad()
    def normalize_tensor(self, x_01: torch.Tensor) -> torch.Tensor:
        """Translate (B,3,H,W) or (3,H,W) float32 tensor in [0,1]."""
        squeeze = False
        if x_01.ndim == 3:
            x_01 = x_01.unsqueeze(0)
            squeeze = True
        x = x_01.to(self.device) * 2.0 - 1.0
        y = (self.netG_AB(x) + 1.0) * 0.5
        y = y.clamp(0.0, 1.0)
        return y.squeeze(0) if squeeze else y


def build_cyclegan(
    ngf: int = 32,
    ndf: int = 32,
    n_residual_blocks: int = 6,
) -> Tuple[nn.Module, nn.Module, nn.Module, nn.Module]:
    G_AB = ResNetGenerator(ngf=ngf, n_residual_blocks=n_residual_blocks)
    G_BA = ResNetGenerator(ngf=ngf, n_residual_blocks=n_residual_blocks)
    D_A = PatchGANDiscriminator(ndf=ndf)
    D_B = PatchGANDiscriminator(ndf=ndf)
    for net in (G_AB, G_BA, D_A, D_B):
        init_weights(net)
    return G_AB, G_BA, D_A, D_B
