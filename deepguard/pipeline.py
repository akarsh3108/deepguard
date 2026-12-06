import json
import time
from pathlib import Path

import numpy as np
import torch

from .explain import artifact_cues, explain, region_attribution
from .faces import FaceDetector, align, read_media
from .model import CHECKPOINT, GradCAM, load_detector, overlay, to_tensor

CALIBRATION = CHECKPOINT.parent / "calibration.json"


class DeepGuard:
    def __init__(self, checkpoint=CHECKPOINT, threshold=None):
        self.detector = FaceDetector()
        self.model, self.meta = load_detector(checkpoint)
        self.cam = GradCAM(self.model)
        cal = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
        self.threshold = threshold if threshold is not None else cal.get("threshold", 0.5)

    def score_face(self, face_bgr):
        prob, cam = self.cam(to_tensor(face_bgr)[None])
        return float(prob[0]), cam[0]

    def analyze(self, path, every_n=5, max_frames=60, backend="auto"):
        t0 = time.time()
        frames, fps = read_media(path, every_n, max_frames)
        is_video = fps > 0
        rows, best = [], None
        for idx, frame in frames:
            faces = self.detector(frame)
            if not faces:
                rows.append({"frame": idx, "t": idx / fps if is_video else 0.0, "p_fake": None})
                continue
            crop, _ = align(frame, faces[0])
            p, cam = self.score_face(crop)
            rows.append({"frame": idx, "t": round(idx / fps, 2) if is_video else 0.0, "p_fake": round(p, 4),
                         "box": list(faces[0].box), "n_faces": len(faces)})
            if best is None or p > best["p"]:
                best = {"p": p, "frame": idx, "crop": crop, "cam": cam}

        scores = np.array([r["p_fake"] for r in rows if r["p_fake"] is not None])
        if is_video:
            self._smooth(rows)
        smooth = np.array([r["smoothed"] for r in rows if r.get("smoothed") is not None]) if is_video else scores
        score = float(smooth.max()) if len(scores) else 0.0
        segments = self._segments(rows, every_n, fps) if is_video else []
        fake = bool(segments) if is_video else score >= self.threshold
        report = {
            "input": Path(path).name,
            "media_type": "video" if is_video else "image",
            "verdict": "NO FACE" if not len(scores) else ("FAKE" if fake else "REAL"),
            "score": round(score, 4),
            "threshold": round(self.threshold, 4),
            "frames_sampled": len(frames),
            "frames_with_faces": int(len(scores)),
            "segments": segments,
            "temporal_jitter": round(float(np.abs(np.diff(scores)).mean()), 4) if is_video and len(scores) > 1 else None,
            "timeline": rows,
            "model": {"backbone": "efficientnet_b0", **self.meta},
        }
        visuals = {}
        if best is not None:
            report["top_frame"] = {"frame": best["frame"], "p_fake": round(best["p"], 4),
                                   "regions": region_attribution(best["cam"]), "cues": artifact_cues(best["crop"])}
            visuals = {"crop": best["crop"], "heatmap": overlay(best["crop"], best["cam"]),
                       "pair": np.hstack([best["crop"], overlay(best["crop"], best["cam"])])}
            report["explanation"], report["explainer"] = explain(report, visuals["pair"], backend)
        report["runtime_s"] = round(time.time() - t0, 2)
        return report, visuals

    @staticmethod
    def _smooth(rows, k=3):
        valid = [r for r in rows if r["p_fake"] is not None]
        vals = [r["p_fake"] for r in valid]
        for i, r in enumerate(valid):
            r["smoothed"] = round(float(np.median(vals[max(0, i - k // 2):i + k // 2 + 1])), 4)

    def _segments(self, rows, every_n, fps, min_len=2):
        segs, cur = [], None
        for r in rows:
            hit = r.get("smoothed") is not None and r["smoothed"] >= self.threshold
            if hit and cur is None:
                cur = [r["frame"], r["frame"]]
            elif hit:
                cur[1] = r["frame"]
            elif cur is not None:
                segs.append(cur)
                cur = None
        if cur is not None:
            segs.append(cur)
        segs = [(a, b) for a, b in segs if (b - a) // every_n + 1 >= min_len]
        return [{"start_frame": a, "end_frame": b, "start_s": round(a / fps, 2), "end_s": round((b + every_n) / fps, 2)}
                for a, b in segs]


@torch.no_grad()
def batch_scores(model, faces, bs=32):
    out = []
    for i in range(0, len(faces), bs):
        x = torch.stack([to_tensor(f) for f in faces[i:i + bs]])
        out.append(torch.sigmoid(model(x)[:, 0]))
    return torch.cat(out).numpy()
