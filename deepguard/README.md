# DeepGuard — Explainable Deepfake Detection

DeepGuard checks an image or short video for face manipulation and explains its verdict in plain language.

**Pipeline:** frame sampling → YuNet face detection + 5-point alignment → EfficientNet-B0 detector (ImageNet init, fine-tuned on self-blended pseudo-fakes) → Grad-CAM → facial-region attribution and artifact cues → grounded explanation (local VLM via Ollama, or a template fallback) → JSON report and Streamlit UI.

## Quick start

```bash
pip install -r requirements.txt
python detect.py samples/clip_partial_fake.mp4      # CLI
streamlit run app.py                                 # web demo
pytest -q                                            # tests
```

Trained weights (`weights/deepguard_effb0_sbi.pt`), the YuNet face detector and the calibrated threshold are included.

## Reproduce training

```bash
bash scripts/fetch_public_faces.sh     # small public face sets from the dlib and face_recognition repos
python scripts/build_dataset.py        # aligned crops, identity-disjoint train/val/test
python scripts/train.py --epochs 12 --steps 40
python scripts/evaluate.py             # calibrates threshold on val, tests on held-out identities
python scripts/make_samples.py         # demo inputs from a held-out public-domain NASA portrait
```

## VLM explanations (optional)

Install [Ollama](https://ollama.com), run `ollama pull qwen2.5vl:3b`, then use `--backend ollama` (CLI) or pick *ollama* in the app.
The VLM only sees measured facts (score, flagged segments, region shares, colour/sharpness cues) and the face/heatmap image.
Without Ollama, `auto` falls back to a deterministic template built from the same facts.

## Layout

```
deepguard/  faces.py  forgery.py  model.py  explain.py  pipeline.py
scripts/    fetch_public_faces.sh  build_dataset.py  train.py  evaluate.py  make_samples.py
app.py  detect.py  tests/  weights/  samples/
```

## Limitations

Trained on ~70 faces on CPU, so this is a proof of concept, not a production detector. It has not yet been tested on FaceForensics++, Celeb-DF or diffusion-generated faces. Do not use it as the sole basis for decisions about real people.

Author: Akarsh Singh (UPES Dehradun, B.Tech CSE Data Science)
