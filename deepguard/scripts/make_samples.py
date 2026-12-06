"""Builds demo inputs from a held-out public-domain portrait (NASA, via scikit-image)."""
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage import data as skdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepguard.faces import FaceDetector, align  # noqa: E402
from deepguard.forgery import face_mask, self_blend  # noqa: E402

out = Path("samples")
out.mkdir(exist_ok=True)
rng = np.random.RandomState(11)
img = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
face = FaceDetector()(img)[0]
crop, M = align(img, face)
Minv = cv2.invertAffineTransform(M)


def paste(edited, mask):
    H, W = img.shape[:2]
    e = cv2.warpAffine(edited, Minv, (W, H), borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    m = cv2.warpAffine(mask, Minv, (W, H))[..., None]
    return np.clip(e * m + img.astype(np.float32) * (1 - m), 0, 255).astype(np.uint8)


def retouch(c):
    smooth = cv2.bilateralFilter(c, 9, 60, 9)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] = np.clip(lab[..., 0] * 1.06 + 6, 0, 255)
    lab[..., 1] += 5
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


ones = np.ones(crop.shape[:2], np.float32)
blended = paste(self_blend(crop, rng), ones)
r2 = np.random.RandomState(3)
retouched = paste(retouch(crop), face_mask(crop.shape[0], r2)[..., 0])
cv2.imwrite(str(out / "real_portrait.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(str(out / "blended_face.jpg"), blended, [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(str(out / "retouched_face.jpg"), retouched, [cv2.IMWRITE_JPEG_QUALITY, 92])


def clip(name, fake_frames, fake_img):
    vw = cv2.VideoWriter(str(out / name), cv2.VideoWriter_fourcc(*"mp4v"), 15, (384, 384))
    for t in range(90):
        src = fake_img if t in fake_frames else img
        s = 400 + int(30 * np.sin(t / 12))
        ox = 30 + int(25 * np.cos(t / 15))
        vw.write(cv2.resize(src[0:s, ox:ox + s], (384, 384), interpolation=cv2.INTER_AREA))
    vw.release()


clip("clip_real.mp4", range(0), img)
clip("clip_partial_fake.mp4", range(35, 65), blended)
print("\n".join(sorted(p.name for p in out.iterdir())))
