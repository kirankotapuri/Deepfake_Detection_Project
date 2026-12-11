# DeepfakeForensic AI — Multi-Backbone Cross-Dataset Deepfake Detection

> **Full-Stack ML & Computer Vision System** for real-time deepfake detection across **GAN face-swaps** and **Diffusion-generated faces**, featuring **ResNet50 + CLIP + DINOv2** linear probing, **2D FFT spectral fusion**, **ResNet50 GradCAM explainability**, a **FastAPI** inference engine, and a **Next.js 16** forensic web console.

[![Python Tests & Web CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Inference%20API-009688?logo=fastapi&logoColor=white)](api/server.py)
[![Next.js 16](https://img.shields.io/badge/Next.js%2016-TypeScript-000000?logo=nextdotjs&logoColor=white)](web/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)](Dockerfile)

---

## Executive Summary & Key Results

Most academic deepfake detectors overfit to a single dataset's lighting and compression, collapsing to near-random accuracy on unseen generators. **DeepfakeForensic AI** addresses both **cross-dataset generalization** and the **Diffusion Gap** in an end-to-end production system:

- **90.31% Validation Accuracy (Mixed GAN + Diffusion):** Built [`DiffusionAwareFusionClassifier`](models/frequency_adapter.py) combining **ResNet50 (spatial)**, **CLIP ViT-B/32 (semantic)**, and a differentiable **2D FFT Radial Frequency Extractor (`torch.fft.fft2`)** trained on `140k-real-and-fake-faces` + Stable Diffusion portraits.
- **+8.7% Cross-Dataset F1 Gain:** Replaced overfitting Multi-Head Attention with L2-normalized projections and learned scalar blending (`64.5% CLIP + 35.5% ResNet50`) in [`ImprovedFusionClassifier`](models/attention_fusion_classifier.py), boosting Celeb-DF → UADFV F1 from `0.6452` to `0.7033` (`0.8254` AUC).
- **Solving the Diffusion Gap Diagnostic:** Demonstrated that GAN-trained CLIP collapses on Stable Diffusion faces (`0.1579` AUC) because it equates photorealism with authenticity, and mitigated it with spectral frequency fusion.
- **CPU-Optimized Production Serving:** Batched tensor inference (`torch.stack`), selective GradCAM (frame 0 + peak-probability frame), OpenCV Haar face cropping with upper-center fallback, browser-side video keyframe extraction (up to 12 frames, zero full-video upload overhead), and in-memory result caching.

---

## System Architecture

```text
  Next.js 16 + TypeScript Web Console (Vercel)
   ├── Video / Image / Live Webcam Capture (browser-side keyframe extraction)
   ├── Interactive Forensic Wireframe & Sample Previews + Demo/Live Mode
   ├── Verdict Ring, Frame Timeline Scrubber, GradCAM & 2D FFT Inspector
   └── JSON & Print/PDF Forensic Report Export
            │
            ▼  HTTPS (Cloudflare Tunnel / Localhost) → POST /analyze
  FastAPI Inference & Explainability Server (api/server.py, Docker)
   ├── OpenCV Face Detection & Crop (+ upper-center square fallback)
   ├── Batched Frozen Backbones: ResNet50 (2048-d) · CLIP ViT-B/32 (512-d) · DINOv2 (768-d)
   ├── 2D FFT Radial Power Spectrum (RadialFrequencyExtractor, 32-bin)
   ├── Learned Fusion Heads (ImprovedFusionClassifier / DiffusionAwareFusionClassifier)
   └── Real-Time ResNet50 GradCAM + Colorized 2D FFT Spectrum + Latency Telemetry
```

---

## Benchmark & Training Results

### Cross-Dataset Transfer & Fusion Highlights
| Experiment | Backbone / Architecture | Key Metric | Finding |
| :--- | :--- | :--- | :--- |
| **Celeb-DF → UADFV** | CLIP ViT-B/32 (Linear Probe) | **77.08% Acc · 0.8310 AUC** | Highest peak GAN transfer |
| **12-Scenario Mean** | ResNet50 (CNN) | **0.524 ± 0.028 Acc** | Most stable across unseen distributions |
| **Celeb-DF → UADFV** | **2-Backbone Fusion (CLIP + ResNet50)** | **0.7033 F1 (+8.7%)** | Outperforms single backbones & 3-BB attention |
| **Celeb-DF → Stable Diffusion** | CLIP vs. ResNet50 | `0.1579` vs `0.6260` AUC | Exposes CLIP's "Diffusion Gap" |
| **140k Faces + SD Mix** | CLIP / Fusion (`celebdf_fusion.pt`) | **89.31% / 89.21% Val Acc** | Strong within-distribution GAN detection |
| **Mixed GAN + Diffusion** | **`DiffusionAwareFusionClassifier`** | **90.31% Val Acc** | Closes Diffusion Gap via 2D FFT branch |

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Deep Learning & CV** | PyTorch, TorchVision, `open_clip_torch`, Hugging Face `transformers` & `diffusers`, OpenCV (`cv2`), Pillow, scikit-learn, NumPy, SciPy |
| **Backend & MLOps** | FastAPI, Uvicorn, Pydantic, Docker, Hugging Face Hub (`api/model_hub.py`), Cloudflare Tunnel (`cloudflared`), GitHub Actions CI, `unittest` |
| **Frontend** | Next.js 16 (App Router, Turbopack), React 19, TypeScript 5, Lucide React, `next/font/google` |

---

## Quick Start

### 1. Setup Python Environment & Run Tests
```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash (or .\.venv\Scripts\Activate.ps1 in PowerShell)
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 2. Run Full-Stack Locally (FastAPI + Next.js)
Place trained `.pt` checkpoints (`celebdf_resnet.pt`, `celebdf_clip.pt`, `celebdf_fusion.pt`, `celebdf_diffusion_fusion.pt`) in `checkpoints/cross/` (or set `HF_REPO_ID` for automatic Hugging Face Hub download):
```bash
# Terminal 1 — FastAPI ML Backend
uvicorn api.server:app --host 0.0.0.0 --port 8000

# Terminal 2 — Next.js Web Console
npm run dev
```
Open **`http://localhost:3000`**, click **`Demo Mode` → check `Use Python API`**, and test with any image, video, or live webcam snapshot.

### 3. 1-Click Live Demo (Vercel + Cloudflare Quick Tunnel)
```bash
bash scripts/start_live.sh
```
Starts FastAPI + `cloudflared` and automatically copies the `https://*.trycloudflare.com/analyze` endpoint to your clipboard for pasting into your deployed Vercel app's **Settings**.

### 4. Docker Deployment
```bash
docker build -t deepfake-forensic-api .
docker run -p 8000:8000 -e HF_REPO_ID="<your-hf-username>/<your-checkpoints-repo>" deepfake-forensic-api
```

### 5. Research & Training CLI
```bash
python main.py --mode cross_eval
python -m scripts.run_attention_fusion_experiment
python main.py --mode diffusion --diffusion-dir dataset/diffusion_faces
python -m scripts.run_explainability
```

---

## Project Structure

```text
Deepfake_Detection_Project/
├── api/                     # FastAPI inference server (server.py) & HF Hub loader (model_hub.py)
├── config/                  # YAML & dataclass pipeline configuration
├── docs/                    # Research analysis, paper guides & confusion matrices
├── evaluation/              # Frame & video-level metrics (aggregate_video_predictions), ROC/CM
├── explainability/          # ResNet50 GradCAM & t-SNE embedding visualization
├── models/                  # ResNet50, CLIP, DINOv2, Weighted Fusion, 2D FFT Adapter & Temporal Head
├── pipeline/                # Training, cross-dataset, fusion, diffusion & inference pipelines
├── preprocessing/           # MTCNN face crop, frame extraction, JPEG/blur/SBI augmentations
├── scripts/                 # Experiment runners, graph generators & 1-click live demo launcher
├── tests/                   # Automated unit tests (unittest / pytest compatible)
├── training/                # MLP/fusion trainers, AMP feature caching & partial tail unfreezing
├── utils/                   # Config loader, logger & shared helpers
├── web/                     # Next.js 16 + React 19 forensic web console
├── Dockerfile               # Production container for FastAPI inference backend
├── main.py                  # Primary Python CLI entrypoint
└── vercel.json              # Vercel Next.js deployment configuration
```

---

## Credits

- **Production Engineering, ML Optimization & Full-Stack Architecture:** **K. Kiran Kumar**
- **Foundational Research (SRM University AP):** N.Y.S. Surya Prabha, K. Kiran Kumar, H.T. Sumanth Raj — Guided by Dr. Ajay Dilip Kumar Marapatla
