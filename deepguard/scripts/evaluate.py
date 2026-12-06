"""Calibrates the threshold on val, then evaluates on held-out identities and an unseen manipulation."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepguard.forgery import face_swap, jpeg, self_blend  # noqa: E402
from deepguard.model import load_detector  # noqa: E402
from deepguard.pipeline import CALIBRATION, batch_scores  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/faces")
p.add_argument("--repeats", type=int, default=3)
a = p.parse_args()

load = lambda s: [cv2.imread(str(f)) for f in sorted(Path(a.data, s).glob("*.png"))]
idx = json.load(open(Path(a.data, "index.json")))
ident = {r["file"]: r["identity"] for r in idx}
test_files = sorted(Path(a.data, "test").glob("*.png"))
val, test = load("val"), [cv2.imread(str(f)) for f in test_files]
test_ids = [ident[f.name] for f in test_files]
model, meta = load_detector()
rng = np.random.RandomState(7)

real_v = [jpeg(f, 90) for f in val for _ in range(a.repeats)]
fake_v = [jpeg(self_blend(f, rng), 90) for f in val for _ in range(a.repeats)]
yv = np.r_[np.zeros(len(real_v)), np.ones(len(fake_v))]
pv = batch_scores(model, real_v + fake_v)
t = float(np.percentile(pv[yv == 0], 95))
CALIBRATION.write_text(json.dumps({"threshold": round(t, 4), "val_auc": round(roc_auc_score(yv, pv), 4)}, indent=1))


def swaps(q):
    out = []
    for i, dst in enumerate(test):
        others = [j for j in range(len(test)) if test_ids[j] != test_ids[i]]
        for _ in range(a.repeats):
            out.append(jpeg(face_swap(test[rng.choice(others)], dst, rng), q))
    return out


sets = {
    "Self-blended (seen type)": lambda q: [jpeg(self_blend(f, rng), q) for f in test for _ in range(a.repeats)],
    "Face swap (unseen type)": swaps,
}
results, curves = [], {}
print(f"[eval] checkpoint epoch={meta.get('epoch')}  threshold={t:.3f} (val reals 95th pct -> target false-alarm rate 5%)")
print(f"[eval] test: {len(test)} real faces from {len(set(test_ids))} held-out identities/photos, x{a.repeats} augmentations\n")
print(f"{'fake type':<26}{'JPEG q':>7}{'AUC':>8}{'Acc':>8}{'TPR':>8}{'FPR':>8}")
for name, make in sets.items():
    for q in (90, 50):
        real = [jpeg(f, q) for f in test for _ in range(a.repeats)]
        fake = make(q)
        y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
        s = batch_scores(model, real + fake)
        pred = s >= t
        row = {"fake_type": name, "jpeg_q": q, "auc": roc_auc_score(y, s), "acc": (pred == y).mean(),
               "tpr": pred[y == 1].mean(), "fpr": pred[y == 0].mean(), "n": len(y)}
        results.append(row)
        f_, t_, _ = roc_curve(y, s)
        curves[f"{name} | q{q}"] = {"fpr": f_.tolist(), "tpr": t_.tolist(), "auc": row["auc"]}
        print(f"{name:<26}{q:>7}{row['auc']:>8.3f}{row['acc']:>8.3f}{row['tpr']:>8.3f}{row['fpr']:>8.3f}")
json.dump({"threshold": t, "results": results, "curves": curves}, open("outputs/eval_results.json", "w"), indent=1, default=float)
print("\n[eval] saved outputs/eval_results.json, weights/calibration.json")
