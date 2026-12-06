import cv2
import numpy as np

from .faces import template


def face_mask(size, rng):
    """Soft elliptical mask covering the inner face, randomised in size, position and feathering."""
    pts = template(size)
    c = pts.mean(0) + rng.uniform(-0.03, 0.03, 2) * size
    eye_w = np.linalg.norm(pts[1] - pts[0])
    axes = (int(eye_w * rng.uniform(0.95, 1.35)), int(eye_w * rng.uniform(1.15, 1.6)))
    m = np.zeros((size, size), np.float32)
    cv2.ellipse(m, (int(c[0]), int(c[1])), axes, rng.uniform(-10, 10), 0, 360, 1, -1)
    if rng.rand() < 0.5:
        k = np.ones((3, 3), np.uint8)
        m = cv2.erode(m, k, iterations=int(rng.randint(1, 8))) if rng.rand() < 0.5 else cv2.dilate(m, k, iterations=int(rng.randint(1, 8)))
    k = int(rng.choice([5, 9, 15, 21, 31]))
    m = cv2.GaussianBlur(m, (k, k), 0)
    return (m * rng.uniform(0.75, 1.0))[..., None]


def _color_jitter(img, rng):
    out = img.astype(np.float32)
    out = out * rng.uniform(0.9, 1.1, 3) + rng.uniform(-12, 12, 3)
    if rng.rand() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.rand() < 0.3:
        out = cv2.addWeighted(out, 1.6, cv2.GaussianBlur(out, (0, 0), 2), -0.6, 0)
    return np.clip(out, 0, 255)


def self_blend(face, rng=np.random):
    """Self-Blended Image (Shiohara & Yamasaki, CVPR 2022): a pseudo-fake made from one real face."""
    h = face.shape[0]
    src = _color_jitter(face, rng)
    M = cv2.getRotationMatrix2D((h / 2, h / 2), rng.uniform(-4, 4), rng.uniform(0.94, 1.06))
    M[:, 2] += rng.uniform(-0.03, 0.03, 2) * h
    src = cv2.warpAffine(src, M, (h, h), borderMode=cv2.BORDER_REFLECT)
    m = face_mask(h, rng)
    return np.clip(src * m + face.astype(np.float32) * (1 - m), 0, 255).astype(np.uint8)


def color_transfer(src, dst, mask):
    s = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = cv2.cvtColor(dst, cv2.COLOR_BGR2LAB).astype(np.float32)
    w = mask[..., 0] > 0.5
    for c in range(3):
        s[..., c] = (s[..., c] - s[..., c][w].mean()) / (s[..., c][w].std() + 1e-6) * d[..., c][w].std() + d[..., c][w].mean()
    return cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def face_swap(src_face, dst_face, rng=np.random):
    """Classic landmark-aligned face swap (different identity), used only as an unseen test manipulation."""
    m = face_mask(dst_face.shape[0], rng)
    src = color_transfer(src_face, dst_face, m).astype(np.float32)
    return np.clip(src * m + dst_face.astype(np.float32) * (1 - m), 0, 255).astype(np.uint8)


def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1], cv2.IMREAD_COLOR)
