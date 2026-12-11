"""
PyTorch Dataset Loader for Deepfake Detection

Loads face images, applies transforms, and returns (image_tensor, label).
Supports directory-based structure: real/ and fake/ subdirectories.

Augmentation policy (train mode):
  - RandomHorizontalFlip               — mirrors faces
  - RandomRotation(±10°)               — slight head-tilt variation
  - ColorJitter(brightness, contrast)  — lighting variation
  - RandomGrayscale(p=0.05)            — occasional grayscale
  - RandomResizedCrop                  — small scale/aspect variation

Eval mode uses only Resize + CenterCrop + Normalize.
"""

import io
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms
from PIL import Image


# Default normalisation for ImageNet-pretrained models (ResNet50, DINOv2)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# OpenAI CLIP normalisation constants (from open_clip)
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD  = [0.26862954, 0.26130258, 0.26130258]


def get_normalization(backbone: str = "resnet") -> tuple[list[float], list[float]]:
    """Return (mean, std) normalization constants appropriate for the backbone."""
    if backbone.lower() == "clip":
        return CLIP_MEAN, CLIP_STD
    return IMAGENET_MEAN, IMAGENET_STD


class RandomJPEGCompression:
    """Apply random JPEG re-compression to simulate social-media/DFDC codec artifacts."""

    def __init__(self, quality_range: tuple[int, int] = (25, 95), p: float = 0.35) -> None:
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        quality = random.randint(*self.quality_range)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomDownscaleBlur:
    """Simulate low-resolution video compression via downscale-then-upscale."""

    def __init__(self, scale_range: tuple[float, float] = (0.45, 0.85), p: float = 0.3) -> None:
        self.scale_range = scale_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        s = random.uniform(*self.scale_range)
        small = img.resize((max(32, int(w * s)), max(32, int(h * s))), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BILINEAR)


def create_self_blended_image(img: Image.Image, seed_img: Image.Image | None = None) -> Image.Image:
    """
    Create a Self-Blended Image (SBI) training sample by blending a color/blur-shifted
    copy of the face into an oval central mask, simulating face-swap blending seams.
    """
    import numpy as np
    from PIL import ImageDraw, ImageFilter

    base = img.convert("RGB")
    donor = (seed_img or base).convert("RGB").resize(base.size)
    # Apply slight affine/color shift to donor so boundary seam is realistic
    arr_b = np.asarray(base, dtype=np.float32)
    arr_d = np.asarray(donor, dtype=np.float32)
    shift = np.array([random.uniform(-14, 14), random.uniform(-10, 10), random.uniform(-14, 14)], dtype=np.float32)
    arr_d = np.clip(arr_d + shift, 0, 255)

    w, h = base.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((int(w * 0.22), int(h * 0.16), int(w * 0.78), int(h * 0.86)), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(3, min(w, h) // 24)))
    m = (np.asarray(mask, dtype=np.float32) / 255.0)[..., None]

    blended = np.clip(arr_d * m + arr_b * (1.0 - m), 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def get_train_transform(
    image_size: int = 224,
    backbone: str = "resnet",
    jpeg_aug: bool = True,
) -> transforms.Compose:
    """Augmented transform for training — increases generalisation."""
    mean, std = get_normalization(backbone)
    ops: list = [
        transforms.Resize((image_size + 16, image_size + 16)),
        transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
        transforms.RandomGrayscale(p=0.05),
    ]
    if jpeg_aug:
        ops.append(RandomDownscaleBlur(scale_range=(0.45, 0.85), p=0.3))
        ops.append(RandomJPEGCompression(quality_range=(25, 95), p=0.35))
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(ops)


def get_eval_transform(image_size: int = 224, backbone: str = "resnet") -> transforms.Compose:
    """Deterministic transform for validation / test."""
    mean, std = get_normalization(backbone)
    return transforms.Compose([
        transforms.Resize((image_size + 16, image_size + 16)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


class DeepfakeDataset(Dataset):
    """
    Dataset for deepfake detection.

    Expected structure:
        root/
            real/    -> label 0
            fake/    -> label 1
        OR a CSV/filelist with paths and labels.

    Returns (image_tensor, label) for each sample.
    """

    def __init__(
        self,
        root: str,
        transform: transforms.Compose | None = None,
        use_subdirs: bool = True,
        image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
        augment: bool = False,
        image_size: int = 224,
        backbone: str = "resnet",
    ):
        """
        Args:
            root: Root directory containing real/ and fake/ subdirs.
            transform: Custom torchvision transforms; overrides augment flag.
            use_subdirs: If True, expect real/ and fake/ subdirs.
            image_extensions: Valid image extensions.
            augment: If True and transform is None, use train-time augmentation.
            image_size: Target spatial size (224 is standard for ImageNet models).
            backbone: Backbone name for normalization ('resnet', 'clip', 'dinov2').
        """
        self.root = Path(root)
        if transform is not None:
            self.transform = transform
        elif augment:
            self.transform = get_train_transform(image_size, backbone=backbone)
        else:
            self.transform = get_eval_transform(image_size, backbone=backbone)

        self.samples: list[tuple[Path, int]] = []

        if use_subdirs:
            self._load_from_subdirs(image_extensions)
        else:
            self._load_flat(image_extensions)

    def _default_transform(self) -> transforms.Compose:
        """Kept for backwards compatibility; returns eval transform."""
        return get_eval_transform()

    def _load_from_subdirs(self, image_extensions: tuple[str, ...]) -> None:
        """Load paths from real/ and fake/ subdirectories."""
        for subdir, label in [("real", 0), ("fake", 1)]:
            sub_path = self.root / subdir
            if not sub_path.exists():
                continue
            for f in sub_path.rglob("*"):
                if f.suffix.lower() in image_extensions and f.is_file():
                    self.samples.append((f, label))

    def _load_flat(self, image_extensions: tuple[str, ...]) -> None:
        """Load from flat structure: infer label from path (real/fake)."""
        for f in self.root.rglob("*"):
            if f.suffix.lower() not in image_extensions or not f.is_file():
                continue
            path_lower = str(f).lower()
            label = 1 if "fake" in path_lower else 0
            self.samples.append((f, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def get_dataloader(
    dataset: Dataset,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 2,
    balance_classes: bool = False,
) -> torch.utils.data.DataLoader:
    """
    Create DataLoader for the dataset.

    Args:
        dataset: DeepfakeDataset instance.
        batch_size: Batch size.
        shuffle: Shuffle data (ignored when balance_classes=True).
        num_workers: Number of worker processes (0 = main process).
        balance_classes: If True, use WeightedRandomSampler so each class
                         is seen equally often per epoch — combats imbalance.

    Returns:
        DataLoader instance.
    """
    sampler = None
    if balance_classes and hasattr(dataset, "samples"):
        labels = [label for _, label in dataset.samples]
        class_counts = torch.bincount(torch.tensor(labels))
        # Weight each sample so rarer class gets upsampled
        weights = 1.0 / class_counts.float()
        sample_weights = torch.tensor([weights[lbl] for lbl in labels], dtype=torch.float)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle = False  # sampler and shuffle are mutually exclusive

    # Only drop the last incomplete batch when dataset is large enough that
    # doing so won't empty the loader entirely.
    n_samples = len(dataset)  # type: ignore[arg-type]
    drop_last = n_samples > batch_size * 2

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
    )
