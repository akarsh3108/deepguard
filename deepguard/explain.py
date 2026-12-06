import base64
import json
import os
import urllib.request

import cv2
import numpy as np

from .faces import template

REGIONS = ["eyes", "nose", "mouth", "cheeks / jaw", "blend boundary", "background"]


def region_masks(size):
    t = template(size)
    re, le, nose, mr, ml = t
    eye_w = np.linalg.norm(le - re)
    m = {k: np.zeros((size, size), np.uint8) for k in REGIONS}
    for e in (re, le):
        cv2.ellipse(m["eyes"], tuple(int(v) for v in e), (int(eye_w * 0.32), int(eye_w * 0.2)), 0, 0, 360, 1, -1)
    cv2.ellipse(m["nose"], tuple(int(v) for v in nose - [0, eye_w * 0.12]), (int(eye_w * 0.2), int(eye_w * 0.32)), 0, 0, 360, 1, -1)
    cv2.ellipse(m["mouth"], tuple(int(v) for v in (mr + ml) / 2), (int(eye_w * 0.45), int(eye_w * 0.22)), 0, 0, 360, 1, -1)
    c = tuple(int(v) for v in t.mean(0))
    inner, outer = np.zeros_like(m["eyes"]), np.zeros_like(m["eyes"])
    cv2.ellipse(inner, c, (int(eye_w * 0.95), int(eye_w * 1.25)), 0, 0, 360, 1, -1)
    cv2.ellipse(outer, c, (int(eye_w * 1.35), int(eye_w * 1.65)), 0, 0, 360, 1, -1)
    used = m["eyes"] | m["nose"] | m["mouth"]
    m["cheeks / jaw"] = inner & (1 - used)
    m["blend boundary"] = outer & (1 - inner)
    m["background"] = 1 - outer
    return m, inner.astype(bool), (outer & (1 - inner)).astype(bool)


def region_attribution(cam):
    masks, _, _ = region_masks(cam.shape[0])
    total = cam.sum() + 1e-8
    return {k: float((cam * v).sum() / total) for k, v in masks.items()}


def artifact_cues(face):
    size = face.shape[0]
    _, inner, ring = region_masks(size)
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    color_gap = float(np.linalg.norm(lab[inner].mean(0)[1:] - lab[ring].mean(0)[1:]))
    lap = cv2.Laplacian(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
    sharp_ratio = float(lap[inner].var() / (lap[ring].var() + 1e-6))
    return {"colour_gap": round(color_gap, 2), "sharpness_ratio": round(sharp_ratio, 2)}


def facts(report):
    top = report.get("top_frame") or {}
    regions = sorted(top.get("regions", {}).items(), key=lambda kv: -kv[1])
    return {
        "media": report["media_type"],
        "verdict": report["verdict"],
        "score": report["score"],
        "threshold": report["threshold"],
        "faces_analysed": report["frames_with_faces"],
        "flagged_segments": report.get("segments", []),
        "top_regions": [(k, round(v, 2)) for k, v in regions[:3]],
        "cues": top.get("cues", {}),
        "temporal_jitter": report.get("temporal_jitter"),
    }


PROMPT = """You are a media-forensics assistant writing for a non-expert.
Use ONLY the measured facts below and the attached image (face crop | Grad-CAM heatmap).
Facts: {facts}
Write 3-5 short bullet points: (1) verdict and confidence in plain words; (2) which facial regions drove
the decision and what artifact that suggests; (3) for video, when in the clip it happens; (4) what the
reader should do next. Never claim more certainty than the score supports."""


def template_explanation(f):
    t = f["threshold"]
    conf = (f["score"] - t) / (1 - t + 1e-6) if f["score"] >= t else (t - f["score"]) / (t + 1e-6)
    level = "high" if conf > 0.6 else "moderate" if conf > 0.25 else "low"
    lines = []
    if f["verdict"] == "FAKE":
        lines.append(f"Likely manipulated: fake score {f['score']:.2f} (threshold {f['threshold']:.2f}), {level} confidence.")
    else:
        lines.append(f"No strong sign of face manipulation: fake score {f['score']:.2f} (threshold {f['threshold']:.2f}), {level} confidence.")
    if f["top_regions"]:
        names = ", ".join(f"{k} ({v:.0%})" for k, v in f["top_regions"][:2])
        lines.append(f"The heatmap is concentrated on these regions: {names}.")
    cues = f["cues"]
    if f["verdict"] == "FAKE":
        hints = []
        if any(k == "blend boundary" for k, _ in f["top_regions"][:2]):
            hints.append("a blending seam around the face outline")
        if cues.get("colour_gap", 0) > 6:
            hints.append(f"a skin-tone mismatch between the inner face and its surroundings (gap {cues['colour_gap']:.1f})")
        if cues.get("sharpness_ratio", 1) < 0.6 or cues.get("sharpness_ratio", 1) > 1.8:
            hints.append(f"inner-face texture that is {'smoother' if cues['sharpness_ratio'] < 1 else 'sharper'} than the surrounding skin")
        if hints:
            lines.append("This pattern is consistent with " + "; ".join(hints) + ".")
    if f["media"] == "video" and f["flagged_segments"]:
        segs = ", ".join(f"{s['start_s']:.1f}-{s['end_s']:.1f}s" for s in f["flagged_segments"])
        lines.append(f"Suspicious frames are concentrated at {segs}; the rest of the clip scores lower.")
    if f["verdict"] == "FAKE":
        lines.append("Do not share it as authentic; look for the original source or a second verification before acting on it.")
    else:
        lines.append("This is not proof of authenticity: new generators can evade detectors, so verify the source if the stakes are high.")
    return lines


def ollama_explanation(f, image_bgr, model=None, host=None):
    host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
    model = model or os.getenv("DEEPGUARD_VLM", "qwen2.5vl:3b")
    img = base64.b64encode(cv2.imencode(".png", image_bgr)[1]).decode()
    body = json.dumps({"model": model, "prompt": PROMPT.format(facts=json.dumps(f)), "images": [img], "stream": False}).encode()
    req = urllib.request.Request(f"{host}/api/generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        text = json.loads(r.read())["response"]
    return [l.lstrip("-*• ").strip() for l in text.splitlines() if l.strip()]


def explain(report, image_bgr=None, backend="auto"):
    f = facts(report)
    if backend in ("auto", "ollama") and image_bgr is not None:
        try:
            return ollama_explanation(f, image_bgr), "vlm:" + os.getenv("DEEPGUARD_VLM", "qwen2.5vl:3b")
        except Exception:
            if backend == "ollama":
                raise
    return template_explanation(f), "grounded-template"
