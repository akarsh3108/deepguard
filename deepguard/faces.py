from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "face_detection_yunet_2023mar.onnx"
CROP = 256
# canonical 5-point template (right eye, left eye, nose, right mouth, left mouth) for a 256x256 crop
TEMPLATE = np.array([[89.3, 108.0], [166.7, 108.0], [128.0, 150.0], [96.0, 190.0], [160.0, 190.0]], np.float32)
SCALE = 0.8


def template(size=CROP, scale=SCALE):
    return ((TEMPLATE - CROP / 2) * scale + CROP / 2) * size / CROP


@dataclass
class Face:
    box: tuple
    landmarks: np.ndarray
    score: float


class FaceDetector:
    def __init__(self, weights=WEIGHTS, threshold=0.8):
        self.net = cv2.FaceDetectorYN.create(str(weights), "", (320, 320), threshold)

    def __call__(self, bgr, min_size=40):
        self.net.setInputSize(bgr.shape[1::-1])
        _, res = self.net.detect(bgr)
        faces = []
        for r in [] if res is None else res:
            x, y, w, h = r[:4]
            if min(w, h) < min_size:
                continue
            faces.append(Face(tuple(int(v) for v in (x, y, w, h)), r[4:14].reshape(5, 2).astype(np.float32), float(r[14])))
        return sorted(faces, key=lambda f: -f.box[2] * f.box[3])


def align(bgr, face, size=CROP, scale=SCALE):
    t = template(size, scale)
    M, _ = cv2.estimateAffinePartial2D(face.landmarks, t, method=cv2.LMEDS)
    crop = cv2.warpAffine(bgr, M, (size, size), borderMode=cv2.BORDER_REFLECT)
    return crop, M


def landmarks_in_crop(face, M):
    pts = np.hstack([face.landmarks, np.ones((5, 1), np.float32)])
    return pts @ M.T


def read_media(path, every_n=5, max_frames=60):
    img = cv2.imread(str(path))
    if img is not None:
        return [(0, img)], 0.0
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if i % every_n == 0:
            frames.append((i, f))
        i += 1
    cap.release()
    return frames, fps
