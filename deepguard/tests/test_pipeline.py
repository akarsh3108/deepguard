from pathlib import Path

import numpy as np
import pytest

from deepguard.explain import region_attribution, template_explanation
from deepguard.forgery import face_mask, self_blend

ROOT = Path(__file__).resolve().parent.parent


def test_self_blend_changes_only_the_face():
    rng = np.random.RandomState(0)
    face = (np.random.RandomState(1).rand(256, 256, 3) * 255).astype(np.uint8)
    fake = self_blend(face, rng)
    diff = np.abs(fake.astype(int) - face.astype(int)).sum(2)
    assert fake.shape == face.shape
    assert diff[:10, :10].mean() < diff[100:160, 100:160].mean()


def test_mask_is_soft_and_bounded():
    m = face_mask(256, np.random.RandomState(0))
    assert 0 <= m.min() and m.max() <= 1 and 0 < m.mean() < 0.6


def test_region_attribution_sums_to_one():
    shares = region_attribution(np.random.RandomState(0).rand(256, 256).astype(np.float32))
    assert abs(sum(shares.values()) - 1) < 1e-4


def test_template_explanation_mentions_verdict():
    f = {"media": "image", "verdict": "FAKE", "score": 0.9, "threshold": 0.5, "faces_analysed": 1,
         "flagged_segments": [], "top_regions": [("blend boundary", 0.4)], "cues": {"colour_gap": 9.0}, "temporal_jitter": None}
    text = " ".join(template_explanation(f))
    assert "manipulated" in text and "blend" in text


@pytest.mark.skipif(not (ROOT / "weights" / "deepguard_effb0_sbi.pt").exists(), reason="checkpoint not trained")
def test_end_to_end_on_sample():
    from deepguard.pipeline import DeepGuard
    report, vis = DeepGuard().analyze(ROOT / "samples" / "real_portrait.jpg", backend="template")
    assert report["verdict"] in {"REAL", "FAKE"} and 0 <= report["score"] <= 1 and "pair" in vis
