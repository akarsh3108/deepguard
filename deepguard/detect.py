"""Command-line deepfake check: python detect.py <image-or-video> [--backend template|ollama|auto]"""
import argparse
import json
from pathlib import Path

import cv2

from deepguard.pipeline import DeepGuard

p = argparse.ArgumentParser()
p.add_argument("input")
p.add_argument("--backend", default="auto", choices=["auto", "template", "ollama"])
p.add_argument("--every", type=int, default=5)
p.add_argument("--out", default="outputs")
a = p.parse_args()

dg = DeepGuard()
report, vis = dg.analyze(a.input, every_n=a.every, backend=a.backend)
print(f"[load]    {a.input}  ({report['media_type']}, {report['frames_sampled']} frame(s) sampled)")
for r in report["timeline"]:
    if r["p_fake"] is None:
        print(f"  t={r['t']:>5.2f}s  no face")
        continue
    v = r.get("smoothed", r["p_fake"])
    bar = "#" * int(round(v * 24))
    mark = " <" if v >= report["threshold"] else ""
    sm = f"  smoothed={v:.3f}" if "smoothed" in r else ""
    print(f"  t={r['t']:>5.2f}s  p_fake={r['p_fake']:.3f}{sm} |{bar:<24}|{mark}")
print(f"[verdict] {report['verdict']}  score={report['score']:.3f}  threshold={report['threshold']:.3f}")
if report["segments"]:
    print("[flagged] " + ", ".join(f"{s['start_s']:.1f}-{s['end_s']:.1f}s" for s in report["segments"]))
if "top_frame" in report:
    top = sorted(report["top_frame"]["regions"].items(), key=lambda kv: -kv[1])[:3]
    print("[regions] " + "  ".join(f"{k}={v:.2f}" for k, v in top) + f"  cues={report['top_frame']['cues']}")
    print(f"[explain] ({report['explainer']})")
    for line in report["explanation"]:
        print("   - " + line)
stem = Path(a.input).stem
Path(a.out).mkdir(exist_ok=True)
json.dump(report, open(f"{a.out}/{stem}_report.json", "w"), indent=2)
if vis:
    cv2.imwrite(f"{a.out}/{stem}_gradcam.png", vis["pair"])
print(f"[saved]   {a.out}/{stem}_report.json  ({report['runtime_s']}s)")
