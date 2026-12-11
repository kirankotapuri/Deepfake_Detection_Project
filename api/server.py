"""
FastAPI Inference & Explainability Server
=========================================
Bridges the Next.js forensic frontend (web/src/app/api/analyze/route.ts)
with real PyTorch backbone inference, GradCAM, and 2D FFT spectral analysis.

Run locally:
    uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api.model_hub import ensure_checkpoint
from explainability.gradcam import gradcam_resnet, overlay_heatmap
from models.attention_fusion_classifier import ImprovedFusionClassifier
from models.clip_feature_extractor import CLIPFeatureExtractor
from models.dinov2_feature_extractor import DINOv2FeatureExtractor
from models.frequency_adapter import DiffusionAwareFusionClassifier, RadialFrequencyExtractor
from models.resnet_feature_extractor import ResNetFeatureExtractor
from preprocessing.dataset_loader import get_eval_transform
from training.train_classifier import LinearClassifier


app = FastAPI(
    title="Deepfake Detection Forensic API",
    version="1.1.0",
    description="Multi-backbone (ResNet50 + CLIP + DINOv2) deepfake inference, GradCAM & 2D FFT server.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = Path("checkpoints/cross")

_MODELS: dict[str, Any] = {}
_FACE_CASCADE = (
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")
    else None
)


def _crop_face(pil_img: Image.Image, margin: float = 0.20) -> Image.Image:
    """Detect the largest face with OpenCV and crop with margin; fallback to center-square."""
    if _FACE_CASCADE is not None and not _FACE_CASCADE.empty():
        rgb = np.asarray(pil_img)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            pad_x, pad_y = int(w * margin), int(h * margin)
            return pil_img.crop((
                max(0, x - pad_x),
                max(0, y - pad_y),
                min(pil_img.width, x + w + pad_x),
                min(pil_img.height, y + h + pad_y),
            ))

    # Fallback for widescreen frames: center-square crop avoids aspect-ratio distortion
    w, h = pil_img.size
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = max(0, (h - side) // 3)  # bias slightly upper-center for portraits
        return pil_img.crop((left, top, left + side, top + side))
    return pil_img


class FrameInput(BaseModel):
    dataUrl: str
    timestamp: float = 0.0


class AnalyzeRequest(BaseModel):
    videoName: str = "upload"
    backbone: str = "fusion"
    frames: list[FrameInput] = []


class _ResNetGradCAMWrapper(nn.Module):
    """Combines frozen ResNet backbone + linear classifier for GradCAM."""

    def __init__(self, extractor: ResNetFeatureExtractor, classifier: nn.Module) -> None:
        super().__init__()
        self.extractor = extractor
        self.classifier = classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extractor(x))


def _decode_data_url(data_url: str) -> Image.Image:
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(encoded)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _encode_png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _compute_fft_spectrum(img: Image.Image) -> tuple[float, str]:
    """Compute real 2D FFT high-frequency ratio and colorized spectrum data URL."""
    gray = np.asarray(img.resize((224, 224)).convert("L"), dtype=np.float32)
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(fshift))

    h, w = mag.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    high_mask = dist > (min(h, w) * 0.25)
    ratio = float(mag[high_mask].mean() / (mag.mean() + 1e-6))
    score = float(np.clip((ratio - 0.65) * 1.8, 0.02, 0.98))

    norm_mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    colored = (cm.inferno(norm_mag)[:, :, :3] * 255).astype(np.uint8)
    spec_url = _encode_png_data_url(Image.fromarray(colored).resize((128, 128)))
    return score, spec_url


def _generate_gradcam_url(
    pil_img: Image.Image,
    resnet_ext: nn.Module,
    resnet_clf: nn.Module,
) -> str | None:
    """Compute real GradCAM overlay on ResNet50's final conv block."""
    try:
        backbone = getattr(resnet_ext, "backbone", None)
        if backbone is None:
            return None
        layer4 = list(backbone.children())[-2]
        target_layer = list(layer4.children())[-1]
        wrapper = _ResNetGradCAMWrapper(resnet_ext, resnet_clf).eval()  # type: ignore[arg-type]
        tensor = get_eval_transform(224, "resnet")(pil_img).unsqueeze(0).to(DEVICE)
        with torch.enable_grad():
            heatmap = gradcam_resnet(wrapper, target_layer, tensor)
        overlaid = overlay_heatmap(heatmap, pil_img.resize((224, 224)), alpha=0.5)
        return _encode_png_data_url(Image.fromarray(overlaid))
    except Exception:
        return None


def _get_backbone_models(backbone: str) -> tuple[dict[str, nn.Module], nn.Module]:
    if backbone in _MODELS:
        return _MODELS[backbone]

    if backbone == "fusion":
        resnet = ResNetFeatureExtractor(pretrained=True, freeze=True).to(DEVICE).eval()
        clip = CLIPFeatureExtractor(freeze=True).to(DEVICE).eval()

        diff_ckpt = ensure_checkpoint("celebdf_diffusion_fusion.pt", CKPT_DIR)
        if diff_ckpt.exists():
            freq_ext = RadialFrequencyExtractor().to(DEVICE).eval()
            clf = DiffusionAwareFusionClassifier().to(DEVICE).eval()
            ckpt = torch.load(diff_ckpt, map_location=DEVICE, weights_only=True)
            clf.load_state_dict(ckpt["diffusion_fusion_state"])
            ext_dict: dict[str, nn.Module] = {"resnet": resnet, "clip": clip, "freq": freq_ext}
        else:
            clf = ImprovedFusionClassifier().to(DEVICE).eval()
            ckpt_path = ensure_checkpoint("celebdf_fusion.pt", CKPT_DIR)
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
                clf.load_state_dict(ckpt["fusion_classifier_state"])
            ext_dict = {"resnet": resnet, "clip": clip}

        resnet_clf = LinearClassifier(resnet.feature_dim, num_classes=2).to(DEVICE).eval()
        res_ckpt = ensure_checkpoint("celebdf_resnet.pt", CKPT_DIR)
        if res_ckpt.exists():
            r_state = torch.load(res_ckpt, map_location=DEVICE, weights_only=True)
            resnet_clf.load_state_dict(r_state["classifier_state"])

        clip_clf = LinearClassifier(clip.feature_dim, num_classes=2).to(DEVICE).eval()
        clip_ckpt = ensure_checkpoint("celebdf_clip.pt", CKPT_DIR)
        if clip_ckpt.exists():
            c_state = torch.load(clip_ckpt, map_location=DEVICE, weights_only=True)
            clip_clf.load_state_dict(c_state["classifier_state"])

        ext_dict["resnet_clf"] = resnet_clf
        ext_dict["clip_clf"] = clip_clf
        bundle = (ext_dict, clf)
    else:
        if backbone == "resnet":
            ext = ResNetFeatureExtractor(pretrained=True, freeze=True).to(DEVICE).eval()
        elif backbone == "clip":
            ext = CLIPFeatureExtractor(freeze=True).to(DEVICE).eval()
        elif backbone == "dinov2":
            ext = DINOv2FeatureExtractor(freeze=True).to(DEVICE).eval()
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported backbone: {backbone}")

        clf = LinearClassifier(ext.feature_dim, num_classes=2).to(DEVICE).eval()
        ckpt_path = ensure_checkpoint(f"celebdf_{backbone}.pt", CKPT_DIR)
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
            clf.load_state_dict(ckpt["classifier_state"])
        bundle = ({backbone: ext}, clf)

    _MODELS[backbone] = bundle
    return bundle


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": str(DEVICE),
        "loaded_backbones": list(_MODELS.keys()),
        "checkpoint_dir_exists": CKPT_DIR.exists(),
    }


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    if not req.frames:
        raise HTTPException(status_code=400, detail="No frames provided for analysis.")

    t_start = time.perf_counter()
    extractors, classifier = _get_backbone_models(req.backbone)
    pil_images = [_crop_face(_decode_data_url(frame.dataUrl)) for frame in req.frames]

    backbone_scores: dict[str, float] = {}

    # 1. Batched backbone inference (3-5x faster on CPU than frame-by-frame)
    with torch.no_grad():
        if req.backbone == "fusion":
            tf_res = get_eval_transform(224, "resnet")
            tf_clip = get_eval_transform(224, "clip")
            batch_res = torch.stack([tf_res(im) for im in pil_images]).to(DEVICE)
            batch_clip = torch.stack([tf_clip(im) for im in pil_images]).to(DEVICE)
            f_res = extractors["resnet"](batch_res)
            f_clip = extractors["clip"](batch_clip)
            if "freq" in extractors:
                f_freq = extractors["freq"](batch_res)
                logits, weights = classifier(f_res, f_clip, f_freq, return_weights=True)
            else:
                logits, weights = classifier(f_res, f_clip, return_weights=True)

            # Reuse already-extracted embeddings for zero-cost ResNet & CLIP comparison scores
            res_probs = torch.softmax(extractors["resnet_clf"](f_res), dim=1)[:, 1].cpu().tolist()
            clip_probs = torch.softmax(extractors["clip_clf"](f_clip), dim=1)[:, 1].cpu().tolist()
            backbone_scores["resnet"] = round(float(np.mean(res_probs)), 4)
            backbone_scores["clip"] = round(float(np.mean(clip_probs)), 4)
        else:
            tf = get_eval_transform(224, req.backbone)
            batch = torch.stack([tf(im) for im in pil_images]).to(DEVICE)
            feats = extractors[req.backbone](batch)
            logits = classifier(feats)
            weights = {req.backbone: 1.0}

        fake_probs = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()

    # 2. Compute GradCAM only on frame 0 and the highest-fake-probability frame
    peak_idx = int(np.argmax(fake_probs))
    gradcam_indices = {0, peak_idx} if req.backbone in ("resnet", "fusion") else set()
    gradcam_urls: dict[int, str | None] = {}
    for g_idx in gradcam_indices:
        clf_for_cam = classifier if req.backbone == "resnet" else extractors["resnet_clf"]
        gradcam_urls[g_idx] = _generate_gradcam_url(pil_images[g_idx], extractors["resnet"], clf_for_cam)

    # 3. Compute 2D FFT spectra and assemble per-frame results
    frame_results = []
    for idx, (frame, pil_img, fake_prob) in enumerate(zip(req.frames, pil_images, fake_probs)):
        fft_score, fft_url = _compute_fft_spectrum(pil_img)
        frame_results.append({
            "index": idx,
            "timestamp": frame.timestamp,
            "fakeProbability": round(float(fake_prob), 4),
            "fftFrequencyAnomaly": round(fft_score, 4),
            "gradcamDataUrl": gradcam_urls.get(idx),
            "fftSpectrumDataUrl": fft_url,
            "weights": weights,
        })

    avg_fake = float(np.mean(fake_probs))
    backbone_scores[req.backbone] = round(avg_fake, 4)
    inference_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

    return {
        "videoName": req.videoName,
        "backbone": req.backbone,
        "verdict": "FAKE" if avg_fake >= 0.5 else "REAL",
        "confidence": round(avg_fake if avg_fake >= 0.5 else 1.0 - avg_fake, 4),
        "fakeProbability": round(avg_fake, 4),
        "backboneScores": backbone_scores,
        "inferenceMs": inference_ms,
        "device": str(DEVICE),
        "frames": frame_results,
    }
