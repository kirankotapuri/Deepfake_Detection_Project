"""Unit tests for core ML utilities, fusion initialization, and video aggregation."""

import importlib.util
import py_compile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestSyntaxAndStructure(unittest.TestCase):
    def test_python_modules_compile(self):
        targets = [
            ROOT / "main.py",
            ROOT / "models" / "attention_fusion_classifier.py",
            ROOT / "models" / "frequency_adapter.py",
            ROOT / "models" / "temporal_head.py",
            ROOT / "preprocessing" / "dataset_loader.py",
            ROOT / "pipeline" / "inference_pipeline.py",
            ROOT / "training" / "feature_cache.py",
            ROOT / "training" / "finetune.py",
            ROOT / "evaluation" / "metrics.py",
            ROOT / "api" / "model_hub.py",
            ROOT / "api" / "server.py",
        ]
        for path in targets:
            self.assertTrue(path.exists(), f"Missing expected file: {path}")
            py_compile.compile(str(path), doraise=True)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch not installed")
class TestFusionAndPreprocessing(unittest.TestCase):
    def test_fusion_weight_initialization(self):
        import torch
        import torch.nn.functional as F
        from models.attention_fusion_classifier import (
            ImprovedFusionClassifier,
            ImprovedFusionWithDINO,
        )

        m2 = ImprovedFusionClassifier()
        w_clip = torch.sigmoid(m2.clip_weight).item()
        self.assertAlmostEqual(w_clip, 0.65, places=4)

        m3 = ImprovedFusionWithDINO()
        weights = F.softmax(m3.raw_weights, dim=0).tolist()
        self.assertAlmostEqual(weights[0], 0.30, places=4)
        self.assertAlmostEqual(weights[1], 0.60, places=4)
        self.assertAlmostEqual(weights[2], 0.10, places=4)

    def test_backbone_normalization(self):
        from preprocessing.dataset_loader import CLIP_MEAN, IMAGENET_MEAN, get_normalization

        self.assertEqual(get_normalization("clip")[0], CLIP_MEAN)
        self.assertEqual(get_normalization("resnet")[0], IMAGENET_MEAN)
        self.assertEqual(get_normalization("dinov2")[0], IMAGENET_MEAN)


@unittest.skipUnless(importlib.util.find_spec("sklearn") is not None, "scikit-learn not installed")
class TestVideoMetrics(unittest.TestCase):
    def test_aggregate_video_predictions(self):
        import numpy as np
        from evaluation.metrics import aggregate_video_predictions

        video_ids = ["v1", "v1", "v2", "v2"]
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])
        res = aggregate_video_predictions(video_ids, y_true, y_prob)
        self.assertEqual(res["num_videos"], 2.0)
        self.assertEqual(res["accuracy"], 1.0)
        self.assertEqual(res["auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
