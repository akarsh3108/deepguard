"""Fine-tunes ImageNet EfficientNet-B0 on real faces vs. self-blended pseudo-fakes."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepguard.forgery import jpeg, self_blend  # noqa: E402
from deepguard.model import CHECKPOINT, build_model, to_tensor  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/faces")
p.add_argument("--epochs", type=int, default=8)
p.add_argument("--steps", type=int, default=30)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

torch.manual_seed(a.seed)
torch.set_num_threads(max(1, torch.get_num_threads()))
rng = np.random.RandomState(a.seed)
load = lambda s: [cv2.imread(str(f)) for f in sorted(Path(a.data, s).glob("*.png"))]
train, val = load("train"), load("val")


def augment(face, r):
    if r.rand() < 0.5:
        face = face[:, ::-1].copy()
    s = face.shape[0]
    M = cv2.getRotationMatrix2D((s / 2, s / 2), r.uniform(-8, 8), r.uniform(0.92, 1.08))
    M[:, 2] += r.uniform(-0.04, 0.04, 2) * s
    face = cv2.warpAffine(face, M, (s, s), borderMode=cv2.BORDER_REFLECT)
    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1:] *= r.uniform(0.8, 1.2, 2)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def make(face, label, r):
    face = augment(face, r)
    if label:
        face = self_blend(face, r)
    if r.rand() < 0.7:
        face = jpeg(face, r.uniform(55, 95))
    return to_tensor(face)


def batch(pool, r):
    ys = r.rand(a.bs) < 0.5
    xs = [make(pool[r.randint(len(pool))], y, r) for y in ys]
    return torch.stack(xs), torch.tensor(ys, dtype=torch.float32)


vr = np.random.RandomState(123)
val_set = [(make(f, y, vr), y) for f in val for y in (0, 1) for _ in range(2)]
vx = torch.stack([x for x, _ in val_set])
vy = np.array([y for _, y in val_set])

model = build_model()
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps, pct_start=0.15)
print(f"[train] efficientnet_b0 (ImageNet init)  params={sum(q.numel() for q in model.parameters())/1e6:.2f}M  device=cpu")
print(f"[train] train faces={len(train)}  val faces={len(val)} (identity-disjoint)  fakes=self-blended on the fly")
best, hist = -1, []
for ep in range(1, a.epochs + 1):
    model.train()
    t0, tot = time.time(), 0.0
    for _ in range(a.steps):
        x, y = batch(train, rng)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x)[:, 0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item()
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(torch.cat([model(vx[i:i + 32])[:, 0] for i in range(0, len(vx), 32)])).numpy()
    auc, acc = roc_auc_score(vy, pv), ((pv >= 0.5) == vy).mean()
    hist.append({"epoch": ep, "loss": tot / a.steps, "val_auc": auc, "val_acc": acc})
    tag = ""
    if auc > best:
        best, tag = auc, "  *saved"
        meta = {"epoch": ep, "val_auc": round(auc, 4), "train_faces": len(train), "input": 224}
        torch.save({"model": model.state_dict(), "meta": meta}, CHECKPOINT)
    print(f"epoch {ep:>2}/{a.epochs}  loss={tot/a.steps:.4f}  val_auc={auc:.3f}  val_acc={acc:.3f}  ({time.time()-t0:.0f}s){tag}")
json.dump(hist, open("outputs/train_history.json", "w"), indent=1)
print(f"[train] best val_auc={best:.3f} -> {CHECKPOINT.relative_to(CHECKPOINT.parent.parent)}")
