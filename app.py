import json
import tempfile
from pathlib import Path

import altair as alt
import cv2
import pandas as pd
import streamlit as st

from deepguard.pipeline import DeepGuard

st.set_page_config(page_title="DeepGuard", page_icon="🛡️", layout="wide")
SAMPLES = Path(__file__).parent / "samples"


@st.cache_resource
def engine():
    return DeepGuard()


st.markdown("## 🛡️ DeepGuard &nbsp;<span style='font-size:0.55em;color:#6b7280'>Explainable deepfake detection</span>", unsafe_allow_html=True)

with st.sidebar:
    st.header("Input")
    up = st.file_uploader("Image or video", type=["jpg", "jpeg", "png", "mp4", "mov", "avi"])
    samples = sorted(p.name for p in SAMPLES.iterdir() if p.suffix.lower() in {".jpg", ".png", ".mp4"})
    options = ["—"] + samples
    qp = st.query_params.get("sample")
    pick = st.selectbox("…or try a sample", options, index=options.index(qp) if qp in options else 0)
    every = st.slider("Analyse every n-th frame", 1, 10, 3)
    backend = st.radio("Explainer", ["auto", "template", "ollama"], horizontal=True,
                       help="auto uses a local VLM through Ollama if it is running, otherwise the grounded template")
    st.caption(f"Model: EfficientNet-B0 · SBI fine-tuned · threshold {engine().threshold:.2f}")

path = None
if up is not None:
    tmp = Path(tempfile.mkdtemp()) / up.name
    tmp.write_bytes(up.getvalue())
    path = tmp
elif pick != "—":
    path = SAMPLES / pick

if path is None:
    st.info("Upload an image or a short video, or pick a sample from the sidebar.")
    st.stop()

with st.spinner("Detecting faces, scoring frames, building explanation…"):
    report, vis = engine().analyze(path, every_n=every, backend=backend)

verdict = report["verdict"]
color = {"FAKE": "#dc2626", "REAL": "#16a34a"}.get(verdict, "#6b7280")
c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
c1.markdown(f"<div style='background:{color};color:white;border-radius:10px;padding:14px 18px'>"
            f"<div style='font-size:0.85em;opacity:.85'>Verdict · {report['input']}</div>"
            f"<div style='font-size:2em;font-weight:700'>{verdict}</div></div>", unsafe_allow_html=True)
c2.metric("Fake score", f"{report['score']:.2f}")
c2.caption(f"decision threshold {report['threshold']:.2f}")
c3.metric("Faces analysed", report["frames_with_faces"])
c3.caption(f"{report['frames_sampled']} frame(s) sampled")
c4.metric("Runtime", f"{report['runtime_s']:.1f}s")
c4.caption(f"{report['media_type']} · CPU")

left, right = st.columns([1.1, 1])
with left:
    if vis:
        st.subheader("Most suspicious face")
        a, b = st.columns(2)
        a.image(cv2.cvtColor(vis["crop"], cv2.COLOR_BGR2RGB), caption="Aligned face crop", use_container_width=True)
        b.image(cv2.cvtColor(vis["heatmap"], cv2.COLOR_BGR2RGB), caption="Grad-CAM: what drove the score", use_container_width=True)
with right:
    st.subheader("Why")
    st.caption(f"Explainer: {report.get('explainer', '-')}")
    for line in report.get("explanation", []):
        st.markdown(f"- {line}")
    if "top_frame" in report:
        reg = pd.DataFrame(sorted(report["top_frame"]["regions"].items(), key=lambda kv: -kv[1]), columns=["region", "share"])
        st.altair_chart(alt.Chart(reg).mark_bar(color="#2563eb").encode(
            x=alt.X("share:Q", axis=alt.Axis(format="%"), title="Share of heatmap"), y=alt.Y("region:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            tooltip=["region", alt.Tooltip("share:Q", format=".0%")]
        ).properties(height=220), use_container_width=True)

if report["media_type"] == "video":
    st.subheader("Score timeline")
    df = pd.DataFrame([r for r in report["timeline"] if r["p_fake"] is not None])
    line = alt.Chart(df).mark_line(point=True, color="#2563eb").encode(
        x=alt.X("t:Q", title="time (s)"), y=alt.Y("smoothed:Q", title="fake probability (smoothed)", scale=alt.Scale(domain=[0, 1])),
        tooltip=["t", "p_fake", "smoothed"])
    rule = alt.Chart(pd.DataFrame({"y": [report["threshold"]]})).mark_rule(strokeDash=[5, 4], color="#dc2626").encode(y="y:Q")
    st.altair_chart((line + rule).properties(height=230), use_container_width=True)
    if report["segments"]:
        st.caption("Flagged segments: " + ", ".join(f"{s['start_s']:.1f}–{s['end_s']:.1f}s" for s in report["segments"]))

st.download_button("Download JSON report", json.dumps(report, indent=2), f"{Path(report['input']).stem}_deepguard.json", "application/json")
