"""
Temporal Sequence Head for Video Deepfake Detection
===================================================
Aggregates per-frame embeddings [B, T, D] using a lightweight Transformer
encoder to capture temporal flickering, jaw jitter, and lighting shifts
that survive heavy video compression.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAttentionClassifier(nn.Module):
    """Lightweight temporal Transformer over frame-level feature sequences."""

    def __init__(
        self,
        feature_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 1,
        max_frames: int = 32,
        dropout: float = 0.3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_frames, feature_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=feature_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(feature_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frame_features: Sequence of frame embeddings [B, T, D].

        Returns:
            Video-level logits [B, num_classes].
        """
        t = frame_features.size(1)
        x = frame_features + self.pos_embed[:, :t, :]
        x = self.norm(self.encoder(x))
        pooled = x.mean(dim=1)
        return self.head(pooled)
