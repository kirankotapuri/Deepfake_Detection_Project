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
from pathlib import Path
from typing import Any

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
    resnet_ext: ResNetFeatureExtractor,
    resnet_clf: nn.Module,
) -> str | None:
    """Compute real GradCAM overlay on ResNet50's final conv block."""
    try:
        # resnet_ext.backbone[-2] is layer4 (before AdaptiveAvgPool2d)
        target_layer = resnet_ext.backbone[-2][-1]
        wrapper = _ResNetGradCAMWrapper(resnet_ext, resnet_clf).eval()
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
        clf = ImprovedFusionClassifier().to(DEVICE).eval()
        ckpt_path = ensure_checkpoint("celebdf_fusion.pt", CKPT_DIR)
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
            clf.load_state_dict(ckpt["fusion_classifier_state"])

        resnet_clf = LinearClassifier(resnet.feature_dim, num_classes=2).to(DEVICE).eval()
        res_ckpt = ensure_checkpoint("celebdf_resnet.pt", CKPT_DIR)
        if res_ckpt.exists():
            r_state = torch.load(res_ckpt, map_location=DEVICE, weights_only=True)
            resnet_clf.load_state_dict(r_state["classifier_state"])

        bundle = ({"resnet": resnet, "clip": clip, "resnet_clf": resnet_clf}, clf)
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

    extractors, classifier = _get_backbone_models(req.backbone)
    frame_results = []

    for idx, frame in enumerate(req.frames):
        pil_img = _decode_data_url(frame.dataUrl)
        fft_score, fft_url = _compute_fft_spectrum(pil_img)
        gradcam_url: str | None = None

        with torch.no_grad():
            if req.backbone == "fusion":
                x_res = get_eval_transform(224, "resnet")(pil_img).unsqueeze(0).to(DEVICE)
                x_clip = get_eval_transform(224, "clip")(pil_img).unsqueeze(0).to(DEVICE)
                f_res = extractors["resnet"](x_res)
                f_clip = extractors["clip"](x_clip)
                logits, weights = classifier(f_res, f_clip, return_weights=True)
            else:
                x = get_eval_transform(224, req.backbone)(pil_img).unsqueeze(0).to(DEVICE)
                feats = extractors[req.backbone](x)
                logits = classifier(feats)
                weights = {req.backbone: 1.0}

            probs = torch.softmax(logits, dim=1)
            fake_prob = float(probs[0, 1].item())

        if req.backbone == "resnet":
            gradcam_url = _generate_gradcam_url(pil_img, extractors["resnet"], classifier)
        elif req.backbone == "fusion":
            gradcam_url = _generate_gradcam_url(pil_img, extractors["resnet"], extractors["resnet_clf"])

        frame_results.append({
            "index": idx,
            "timestamp": frame.timestamp,
            "fakeProbability": round(fake_prob, 4),
            "fftFrequencyAnomaly": round(fft_score, 4),
            "gradcamDataUrl": gradcam_url,
            "fftSpectrumDataUrl": fft_url,
            "weights": weights,
        })

    avg_fake = float(np.mean([f["fakeProbability"] for f in frame_results]))
    return {
        "videoName": req.videoName,
        "backbone": req.backbone,
        "verdict": "FAKE" if avg_fake >= 0.5 else "REAL",
        "confidence": round(avg_fake if avg_fake >= 0.5 else 1.0 - avg_fake, 4),
        "fakeProbability": round(avg_fake, 4),
        "frames": frame_results,
    }
