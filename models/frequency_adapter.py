"""
Frequency-Aware Diffusion Adapter
=================================
Extracts a differentiable 2D FFT radial power spectrum directly from input
images (torch.fft.fft2) and fuses it with ResNet50 + CLIP embeddings to
close the "Diffusion Gap" where semantic ViTs fail on Stable Diffusion faces.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RadialFrequencyExtractor(nn.Module):
    """Compute a normalized K-bin azimuthal 2D FFT power spectrum per image."""

    def __init__(self, num_bins: int = 32, image_size: int = 224) -> None:
        super().__init__()
        self.num_bins = num_bins
        cy, cx = image_size // 2, image_size // 2
        y = torch.arange(image_size).view(-1, 1).float() - cy
        x = torch.arange(image_size).view(1, -1).float() - cx
        radius = torch.sqrt(x * x + y * y)
        max_r = radius.max().clamp(min=1.0)
        bin_idx = torch.clamp((radius / max_r * num_bins).long(), max=num_bins - 1)
        self.register_buffer("bin_idx", bin_idx.view(-1))

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: Normalized RGB tensor [B, 3, H, W].

        Returns:
            L2-normalized radial frequency descriptor [B, num_bins].
        """
        gray = images.mean(dim=1)  # [B, H, W]
        fft = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2, -1))
        power = torch.log1p(fft.abs()).view(images.size(0), -1)

        out = torch.zeros(images.size(0), self.num_bins, device=images.device, dtype=power.dtype)
        counts = torch.zeros(self.num_bins, device=images.device, dtype=power.dtype)
        idx = self.bin_idx.unsqueeze(0).expand(images.size(0), -1)
        out.scatter_add_(1, idx, power)
        counts.scatter_add_(0, self.bin_idx, torch.ones_like(self.bin_idx, dtype=power.dtype))
        out = out / counts.clamp(min=1.0).unsqueeze(0)
        return F.normalize(out, p=2, dim=1)


class DiffusionAwareFusionClassifier(nn.Module):
    """
    Three-branch fusion: ResNet50 (spatial) + CLIP (semantic) + 2D FFT (spectral).
    Designed to retain accuracy on both GAN face-swaps and Diffusion-generated faces.
    """

    def __init__(
        self,
        dim_resnet: int = 2048,
        dim_clip: int = 512,
        dim_freq: int = 32,
        proj_dim: int = 256,
        dropout: float = 0.3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.proj_resnet = nn.Sequential(nn.Linear(dim_resnet, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU())
        self.proj_clip = nn.Sequential(nn.Linear(dim_clip, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU())
        self.proj_freq = nn.Sequential(nn.Linear(dim_freq, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU())

        # Log-space initialization: ResNet=0.30, CLIP=0.45, Frequency=0.25
        self.raw_weights = nn.Parameter(torch.log(torch.tensor([0.30, 0.45, 0.25])))

        self.classifier = nn.Sequential(
            nn.Linear(proj_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        f_resnet: torch.Tensor,
        f_clip: torch.Tensor,
        f_freq: torch.Tensor,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        r = self.proj_resnet(F.normalize(f_resnet, p=2, dim=1))
        c = self.proj_clip(F.normalize(f_clip, p=2, dim=1))
        q = self.proj_freq(F.normalize(f_freq, p=2, dim=1))

        w = F.softmax(self.raw_weights, dim=0)
        fused = w[0] * r + w[1] * c + w[2] * q
        logits = self.classifier(fused)

        if return_weights:
            return logits, {"resnet": w[0].item(), "clip": w[1].item(), "frequency": w[2].item()}
        return logits
