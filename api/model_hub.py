"""
Optional Hugging Face Hub Checkpoint Auto-Downloader
====================================================
If local checkpoints are absent and HF_REPO_ID is configured (e.g.
"username/deepfake-detection-checkpoints"), downloads .pt weights on demand.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path


def ensure_checkpoint(
    filename: str,
    ckpt_dir: Path,
    repo_id: str | None = None,
) -> Path:
    """
    Ensure `ckpt_dir / filename` exists locally; download from Hugging Face Hub if configured.
    Returns the local Path (which may still not exist if no remote repo is configured).
    """
    local_path = ckpt_dir / filename
    if local_path.exists():
        return local_path

    repo = repo_id or os.getenv("HF_REPO_ID", "").strip()
    if not repo:
        return local_path

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    try:
        urllib.request.urlretrieve(url, str(local_path))
    except Exception as exc:
        if local_path.exists():
            local_path.unlink(missing_ok=True)
        print(f"[model_hub] Could not download {filename} from {repo}: {exc}")

    return local_path
