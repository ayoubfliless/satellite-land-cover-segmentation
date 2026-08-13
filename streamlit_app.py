"""Streamlit live demo — Satellite Land-Cover Segmentation (OpenEarthMap, 8 classes).

Runs the exported ONNX U-Net via onnxruntime (no PyTorch — light enough for
Streamlit Community Cloud's free tier). Upload an aerial tile → per-pixel
land-cover overlay + an interactive before/after map slider + per-class coverage.
"""

from __future__ import annotations

import base64
import io
import os

import numpy as np
import onnxruntime as ort
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

st.set_page_config(page_title="Satellite Land-Cover Segmentation",
                   page_icon="🛰️", layout="wide", initial_sidebar_state="expanded")

REPO_URL = "https://github.com/ayoubfliless/satellite-land-cover-segmentation"

# --------------------------------------------------------------------------- #
CLASS_NAMES = ["Unknown", "Bareland", "Rangeland", "Developed space", "Road",
               "Tree", "Water", "Agriculture land", "Building"]
PALETTE = [(0, 0, 0), (128, 0, 0), (0, 255, 36), (148, 148, 148), (255, 255, 255),
           (34, 97, 38), (0, 69, 255), (75, 181, 73), (222, 31, 7)]
NUM_CLASSES = len(CLASS_NAMES)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INFER_SIZE = 512
MODEL_PATH = "models/unet_openearthmap.onnx"


@st.cache_resource(show_spinner="Loading the segmentation model…")
def load_session():
    return ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])


@st.cache_data(show_spinner=False)
def run_model(image_bytes: bytes):
    """Cached by raw bytes so re-selecting the same tile is instant."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = image.size
    small = image.resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)
    x = (np.array(small, dtype=np.float32) / 255.0 - MEAN) / STD
    x = np.transpose(x, (2, 0, 1))[None].astype(np.float32)
    logits = load_session().run(None, {"input": x})[0]
    mask = logits.argmax(1)[0].astype(np.uint8)
    mask = np.array(Image.fromarray(mask).resize((w, h), Image.NEAREST))
    return image, mask


def colorize(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for idx, color in enumerate(PALETTE):
        rgb[mask == idx] = color
    return rgb


def _data_uri(img: Image.Image) -> str:
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def slider_map_html(original: Image.Image, overlay: Image.Image) -> str:
    w, h = original.size
    orig_uri, over_uri = _data_uri(original), _data_uri(overlay)
    legend = "".join(
        f'<span style="display:inline-flex;align-items:center;margin:2px 12px 2px 0;'
        f'font-size:12px;color:#cfcfcf;"><span style="width:13px;height:13px;border-radius:3px;'
        f'border:1px solid #666;background:rgb{PALETTE[i]};display:inline-block;margin-right:5px;">'
        f'</span>{CLASS_NAMES[i]}</span>' for i in range(1, NUM_CLASSES))
    return f"""
<div style="font-family:system-ui,sans-serif;">
  <div id="map" style="width:100%;height:520px;border-radius:12px;background:#111;"></div>
  <div style="margin-top:10px;display:flex;align-items:center;gap:12px;">
    <span style="font-size:13px;color:#cfcfcf;">🛰️ Satellite</span>
    <input id="op" type="range" min="0" max="100" value="70"
           style="flex:1;accent-color:#3ba55d;">
    <span style="font-size:13px;color:#cfcfcf;">🗺️ Prediction</span>
  </div>
  <div style="margin-top:8px;">{legend}</div>
</div>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
(function() {{
  function init() {{
    if (typeof L === 'undefined') return setTimeout(init, 120);
    var map = L.map('map', {{ crs: L.CRS.Simple, minZoom: -5, attributionControl: false }});
    var bounds = [[0,0],[{h},{w}]];
    L.imageOverlay("{orig_uri}", bounds).addTo(map);
    var pred = L.imageOverlay("{over_uri}", bounds, {{opacity: 0.7}}).addTo(map);
    map.fitBounds(bounds);
    document.getElementById('op').addEventListener('input', function() {{
      pred.setOpacity(this.value/100);
    }});
  }}
  init();
}})();
</script>
"""


def coverage_html(cov: dict) -> str:
    rows = []
    for name, frac in sorted(cov.items(), key=lambda kv: kv[1], reverse=True):
        r, g, b = PALETTE[CLASS_NAMES.index(name)]
        pct = frac * 100
        rows.append(
            f'<div style="margin:9px 0;">'
            f'<div style="display:flex;justify-content:space-between;font-size:13px;'
            f'color:#e6e6e6;margin-bottom:3px;"><span>{name}</span>'
            f'<span style="color:#9aa0a6;">{pct:.1f}%</span></div>'
            f'<div style="background:rgba(255,255,255,.08);border-radius:6px;height:10px;">'
            f'<div style="width:{pct:.1f}%;background:rgb({r},{g},{b});height:10px;'
            f'border-radius:6px;"></div></div></div>')
    return '<div style="font-family:system-ui,sans-serif;">' + "".join(rows) + "</div>"


# --------------------------------------------------------------------------- #
# Sidebar — controls + about
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🛰️ Land-Cover Segmentation")
    st.caption("Per-pixel land cover from aerial imagery.")
    uploaded = st.file_uploader("Upload an aerial tile", type=["png", "jpg", "jpeg", "tif", "tiff"])

    example_bytes = None
    ex_dir = "app/examples"
    if os.path.isdir(ex_dir):
        exs = [f for f in sorted(os.listdir(ex_dir))
               if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        if exs:
            pick = st.selectbox("…or try an example", exs, index=0)
            if uploaded is None and pick:
                with open(os.path.join(ex_dir, pick), "rb") as f:
                    example_bytes = f.read()

    st.divider()
    st.markdown(
        "**Model**  \nU-Net · EfficientNet-B4  \n"
        "**Dataset**  \nOpenEarthMap · 8 classes  \n"
        "**Scores**  \nmIoU 0.638 · Dice 0.77")
    st.markdown(f"[⭐ View on GitHub]({REPO_URL})")
    st.caption("Built by Ayoub Fliless")

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("🛰️ Satellite Land-Cover Segmentation")
st.markdown(
    "Per-pixel segmentation of aerial imagery into **8 land-cover classes** "
    "(OpenEarthMap). A **U-Net / EfficientNet-B4** model exported to **ONNX** and "
    "running on CPU. Drag the slider to fade between the image and the prediction.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("mIoU", "0.638")
m2.metric("Mean Dice", "0.772")
m3.metric("Classes", "8")
m4.metric("CPU latency", "307 ms")
st.divider()

# --------------------------------------------------------------------------- #
# Body
# --------------------------------------------------------------------------- #
data = uploaded.read() if uploaded is not None else example_bytes

if data is None:
    st.info("⬆️ Upload an aerial / satellite tile in the sidebar — or pick an example.")
else:
    with st.spinner("Segmenting…"):
        image, mask = run_model(data)
    overlay = Image.fromarray(colorize(mask))

    st.subheader("Interactive prediction")
    st.caption("Drag the slider to reveal the model's per-pixel land-cover map.")
    components.html(slider_map_html(image, overlay), height=640, scrolling=False)

    total = mask.size
    cov = {CLASS_NAMES[i]: float((mask == i).sum()) / total
           for i in range(1, NUM_CLASSES) if (mask == i).sum() / total > 0.001}

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Class coverage")
        st.markdown(coverage_html(cov), unsafe_allow_html=True)
    with right:
        st.subheader("Side by side")
        st.image(image, caption="Input", use_container_width=True)
        st.image(overlay, caption="Prediction", use_container_width=True)

st.divider()
st.caption(f"Model & code → {REPO_URL}  ·  Dataset: OpenEarthMap (Xia et al., WACV 2023)")
