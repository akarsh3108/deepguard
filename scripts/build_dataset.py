"""Detects, aligns and crops faces into identity-disjoint train / val / test splits."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
from skimage import data as skdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepguard.faces import FaceDetector, align  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--raw", default="data/raw")
p.add_argument("--out", default="data/faces")
a = p.parse_args()
raw = Path(a.raw)

VAL = {"John_Savage", "2008_004176"}
TEST = {"John_Shimkus", "John_Simm", "bald_guys", "astronaut"}


def sources():
    for d in sorted((raw / "dlib/examples/johns").iterdir()):
        for f in sorted(d.glob("*.jpg")):
            yield d.name, f, 1
    for f in sorted((raw / "dlib/examples/faces").glob("*.jpg")):
        yield f.stem, f, 30
    for d in sorted((raw / "face_recognition/examples/knn_examples/train").iterdir()):
        for f in sorted(d.iterdir()):
            yield d.name, f, 1
    for f in ["biden.jpg", "obama.jpg", "two_people.jpg", "lin-manuel-miranda.png", "alex-lacamoire.png"]:
        yield Path(f).stem.split("-")[0].split("_")[0], raw / "face_recognition/examples" / f, 2
    yield "astronaut", None, 1


det = FaceDetector()
out = Path(a.out)
counts, index = Counter(), []
for ident, f, max_faces in sources():
    img = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR) if f is None else cv2.imread(str(f))
    if img is None:
        continue
    split = "test" if ident in TEST else "val" if ident in VAL else "train"
    for k, face in enumerate(det(img, min_size=28)[:max_faces]):
        crop, _ = align(img, face)
        name = f"{ident}_{(f.stem if f else 'img')}_{k}.png"
        (out / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / split / name), crop)
        counts[split] += 1
        index.append({"split": split, "identity": ident, "file": name})

json.dump(index, open(out / "index.json", "w"), indent=1)
ids = {s: len({r["identity"] for r in index if r["split"] == s}) for s in counts}
for s in ["train", "val", "test"]:
    print(f"{s:<5}  faces={counts[s]:>4}  identities/photos={ids.get(s, 0)}")
print(f"saved aligned 256x256 crops to {out}/")
