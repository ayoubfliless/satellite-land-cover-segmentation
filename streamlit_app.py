"""Streamlit live demo — Satellite Land-Cover Segmentation (OpenEarthMap, 8 classes).

Runs the exported ONNX U-Net via onnxruntime (no PyTorch needed — light enough for
Streamlit Community Cloud's free tier). Upload an aerial tile → per-pixel land-cover
overlay + an interactive before/after map slider + per-class coverage.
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
                   page_icon="🛰️", layout="wide")

# --------------------------------------------------------------------------- #
CLASS_NAMES = ["Unknown", "Bareland", "Rangeland", "Developed space", "Road",
               "Tree", "Water", "Agriculture land", "Building"]
PALETTE = [(0, 0, 0), (128, 0, 0), (0, 255, 36), (148, 148, 148), (255, 255, 255),
           (34, 97, 38), (0, 69, 255), (75, 181, 73), (222, 31, 7)]
NUM_CLASSES = len(CLASS_NAMES)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INFER_SIZE = 512   # the ONNX model runs at 512x512
MODEL_PATH = "models/unet_openearthmap.onnx"


@st.cache_resource(show_spinner="Loading the segmentation model…")
def load_session():
    return ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])


def predict_mask(image: Image.Image) -> np.ndarray:
    sess = load_session()
    image = image.convert("RGB")
    w, h = image.size
    small = image.resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)
    x = (np.array(small, dtype=np.float32) / 255.0 - MEAN) / STD
    x = np.transpose(x, (2, 0, 1))[None].astype(np.float32)
    logits = sess.run(None, {"input": x})[0]          # (1, C, 512, 512)
    mask = logits.argmax(1)[0].astype(np.uint8)
    return np.array(Image.fromarray(mask).resize((w, h), Image.NEAREST))


def colorize(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for idx, color in enumerate(PALETTE):
        rgb[mask == idx] = color
    return rgb


def _data_uri(img: Image.Image) -> str:
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _legend_html() -> str:
    rows = []
    for idx in range(1, NUM_CLASSES):
        r, g, b = PALETTE[idx]
        rows.append(
            f'<span style="display:inline-flex;align-items:center;margin:2px 10px 2px 0;'
            f'font-size:13px;color:#333;"><span style="width:14px;height:14px;border:1px solid #999;'
            f'background:rgb({r},{g},{b});display:inline-block;margin-right:5px;"></span>'
            f'{CLASS_NAMES[idx]}</span>')
    return '<div style="margin-top:8px;">' + "".join(rows) + "</div>"


def slider_map_html(original: Image.Image, overlay: Image.Image) -> str:
    w, h = original.size
    orig_uri, over_uri = _data_uri(original), _data_uri(overlay)
    return f"""
<div style="font-family:sans-serif;">
  <div id="map" style="width:100%;height:460px;border-radius:10px;background:#eee;"></div>
  <div style="margin-top:8px;display:flex;align-items:center;gap:10px;">
    <span style="font-size:13px;color:#333;">Satellite</span>
    <input id="op" type="range" min="0" max="100" value="70" style="flex:1;">
    <span style="font-size:13px;color:#333;">Prediction</span>
  </div>
  {_legend_html()}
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


# --------------------------------------------------------------------------- #
st.title("🛰️ Satellite Land-Cover Segmentation")
st.markdown(
    "Per-pixel land-cover segmentation of aerial imagery into **8 classes** "
    "(OpenEarthMap). **U-Net + EfficientNet-B4**, exported to ONNX and running on "
    "CPU — **mIoU 0.638**. Upload a tile, then drag the slider to fade between the "
    "image and the prediction. Works best on aerial / satellite-style tiles."
)

col_in, col_out = st.columns(2)
with col_in:
    up = st.file_uploader("Aerial image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    ex_dir = "app/examples"
    if os.path.isdir(ex_dir):
        exs = [f for f in sorted(os.listdir(ex_dir)) if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif"))]
        if exs:
            pick = st.selectbox("…or try an example", ["—"] + exs)
            if pick != "—" and up is None:
                up = os.path.join(ex_dir, pick)

if up is not None:
    image = Image.open(up)
    mask = predict_mask(image)
    overlay = Image.fromarray(colorize(mask))
    blended = Image.blend(image.convert("RGB").resize(overlay.size), overlay, alpha=0.55)

    with col_in:
        st.image(image, caption="Input", use_container_width=True)
    with col_out:
        st.image(blended, caption="Segmentation overlay", use_container_width=True)

    st.subheader("Interactive map")
    components.html(slider_map_html(image.convert("RGB"), overlay), height=580, scrolling=False)

    st.subheader("Class coverage")
    total = mask.size
    cov = {CLASS_NAMES[i]: float((mask == i).sum()) / total
           for i in range(1, NUM_CLASSES) if (mask == i).sum() / total > 0.001}
    for name, frac in sorted(cov.items(), key=lambda kv: kv[1], reverse=True):
        st.write(f"**{name}** — {frac*100:.1f}%")
        st.progress(min(frac, 1.0))
else:
    st.info("⬆️ Upload an aerial / satellite tile to run the model.")
