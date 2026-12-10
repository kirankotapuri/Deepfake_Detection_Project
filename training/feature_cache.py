"""
Feature Caching & Mixed-Precision Extraction Utilities
======================================================
Pre-extracts frozen backbone embeddings once using torch.amp.autocast so
downstream MLP / fusion training runs on cached tensors (10-30x faster).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


def extract_and_cache_features(
    loader: DataLoader,
    extractors: dict[str, nn.Module],
    device: torch.device,
    cache_path: str | Path | None = None,
    use_amp: bool = True,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """
    Extract frozen backbone embeddings for an entire DataLoader in one pass.

    Args:
        loader: DataLoader yielding (images, labels).
        extractors: Mapping of backbone_name -> frozen nn.Module.
        device: Target compute device.
        cache_path: Optional .pt file path to load/save cached features.
        use_amp: Enable mixed-precision autocast on CUDA.

    Returns:
        (features_by_backbone, labels_tensor) on CPU.
    """
    if cache_path is not None and Path(cache_path).exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        return payload["features"], payload["labels"]

    for ext in extractors.values():
        ext.eval()

    amp_enabled = use_amp and device.type == "cuda"
    buffers: dict[str, list[torch.Tensor]] = {k: [] for k in extractors}
    label_chunks: list[torch.Tensor] = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Caching backbone features", leave=False):
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                for name, ext in extractors.items():
                    feats = ext(images).float().cpu()
                    buffers[name].append(feats)
            label_chunks.append(labels.cpu())

    features = {name: torch.cat(chunks, dim=0) for name, chunks in buffers.items()}
    labels_all = torch.cat(label_chunks, dim=0)

    if cache_path is not None:
        out = Path(cache_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"features": features, "labels": labels_all}, out)

    return features, labels_all


def build_cached_loader(
    features: dict[str, torch.Tensor],
    labels: torch.Tensor,
    backbone_order: tuple[str, ...],
    batch_size: int = 64,
    shuffle: bool = True,
) -> DataLoader:
    """Wrap cached feature tensors in a fast in-memory TensorDataset DataLoader."""
    tensors = [features[name] for name in backbone_order] + [labels]
    dataset = TensorDataset(*tensors)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
