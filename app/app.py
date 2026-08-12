"""Gradio demo: semantic segmentation of aerial imagery (OpenEarthMap, 8 classes).

Self-contained so the Hugging Face Space only needs: app.py, requirements.txt,
the model weights (.pt), and optional example images. Upload a tile -> get a
color overlay, an interactive before/after map slider, and per-class coverage.
"""

from __future__ import annotations

import base64
import io
import os

import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

try:
    import gradio as gr
except ImportError as e:  # pragma: no cover
    raise SystemExit("Install gradio: pip install gradio") from e

# --------------------------------------------------------------------------- #
# Config (kept in sync with src/model.py)
# --------------------------------------------------------------------------- #
CLASS_NAMES = [
    "Unknown", "Bareland", "Rangeland", "Developed space", "Road",
    "Tree", "Water", "Agriculture land", "Building",
]
PALETTE = [
    (0, 0, 0), (128, 0, 0), (0, 255, 36), (148, 148, 148), (255, 255, 255),
    (34, 97, 38), (0, 69, 255), (75, 181, 73), (222, 31, 7),
]
NUM_CLASSES = len(CLASS_NAMES)
ENCODER = "efficientnet-b4"
ARCH = "Unet"   # U-Net won the fair comparison (0.629 vs 0.604 mIoU)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INFER_SIZE = 512
WEIGHTS_PATH = os.environ.get("WEIGHTS_PATH", "unet_openearthmap.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    model = getattr(smp, ARCH)(
        encoder_name=ENCODER, encoder_weights=None,
        in_channels=3, classes=NUM_CLASSES,
    )
    if os.path.exists(WEIGHTS_PATH):
        state = torch.load(WEIGHTS_PATH, map_location=DEVICE)
        model.load_state_dict(state)
    else:
        print(f"[warn] weights not found at {WEIGHTS_PATH} — running untrained.")
    model.to(DEVICE).eval()
    return model


MODEL = load_model()


def _colorize(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for idx, color in enumerate(PALETTE):
        rgb[mask == idx] = color
    return rgb


def _to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _predict_mask(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    w, h = image.size
    small = image.resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)
    x = np.array(small).astype(np.float32) / 255.0
    x = np.transpose((x - MEAN) / STD, (2, 0, 1))
    x = torch.from_numpy(x).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        mask_small = MODEL(x).argmax(1).squeeze(0).cpu().numpy().astype(np.uint8)
    return np.array(Image.fromarray(mask_small).resize((w, h), Image.NEAREST))


def _legend_html() -> str:
    rows = []
    for idx in range(1, NUM_CLASSES):
        r, g, b = PALETTE[idx]
        rows.append(
            f'<span style="display:inline-flex;align-items:center;margin:2px 10px 2px 0;'
            f'font-size:13px;"><span style="width:14px;height:14px;border:1px solid #999;'
            f'background:rgb({r},{g},{b});display:inline-block;margin-right:5px;"></span>'
            f'{CLASS_NAMES[idx]}</span>'
        )
    return '<div style="margin-top:8px;">' + "".join(rows) + "</div>"


def _slider_map_html(original: Image.Image, overlay: Image.Image) -> str:
    """Interactive Leaflet (CRS.Simple) before/after with an opacity slider."""
    w, h = original.size
    orig_uri, over_uri = _to_data_uri(original), _to_data_uri(overlay)
    return f"""
<div>
  <div id="map" style="width:100%;height:460px;border-radius:10px;"></div>
  <div style="margin-top:8px;display:flex;align-items:center;gap:10px;">
    <span style="font-size:13px;">Satellite</span>
    <input id="op" type="range" min="0" max="100" value="70" style="flex:1;">
    <span style="font-size:13px;">Prediction</span>
  </div>
  {_legend_html()}
</div>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
(function() {{
  function init() {{
    if (typeof L === 'undefined') {{ return setTimeout(init, 120); }}
    var W = {w}, H = {h};
    var map = L.map('map', {{ crs: L.CRS.Simple, minZoom: -5, attributionControl: false }});
    var bounds = [[0,0],[H,W]];
    L.imageOverlay("{orig_uri}", bounds).addTo(map);
    var pred = L.imageOverlay("{over_uri}", bounds, {{opacity: 0.7}}).addTo(map);
    map.fitBounds(bounds);
    var slider = document.getElementById('op');
    slider.addEventListener('input', function() {{ pred.setOpacity(this.value/100); }});
  }}
  init();
}})();
</script>
"""


def predict(image: Image.Image):
    if image is None:
        return None, "<p>Upload an image to run the model.</p>", {}
    mask = _predict_mask(image)
    color = _colorize(mask)
    overlay_img = Image.fromarray(color)
    # 55/45 blended overlay for the static preview.
    blended = Image.blend(image.convert("RGB").resize(overlay_img.size),
                          overlay_img, alpha=0.55)
    html = _slider_map_html(image.convert("RGB"), overlay_img)
    total = mask.size
    coverage = {
        CLASS_NAMES[i]: float((mask == i).sum()) / total
        for i in range(1, NUM_CLASSES) if (mask == i).sum() / total > 0.001
    }
    return blended, html, coverage


TITLE = "🛰️ Satellite Land-Cover Segmentation"
DESCRIPTION = (
    "Per-pixel land-cover segmentation of aerial imagery into 8 classes "
    "(OpenEarthMap). U-Net with an EfficientNet-B4 encoder (mIoU 0.638), "
    "running on CPU. Drag the slider to fade between the image and the "
    "prediction. Works best on aerial/satellite-style tiles."
)

with gr.Blocks(title="Satellite Land-Cover Segmentation") as demo:
    gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Aerial image")
            btn = gr.Button("Segment", variant="primary")
            examples_dir = "examples"
            if os.path.isdir(examples_dir):
                ex = [os.path.join(examples_dir, f) for f in sorted(os.listdir(examples_dir))]
                if ex:
                    gr.Examples(examples=ex, inputs=inp)
        with gr.Column():
            out_overlay = gr.Image(label="Segmentation overlay")
            out_cov = gr.Label(label="Class coverage", num_top_classes=8)
    out_map = gr.HTML(label="Interactive map")
    btn.click(predict, inputs=inp, outputs=[out_overlay, out_map, out_cov])
    inp.change(predict, inputs=inp, outputs=[out_overlay, out_map, out_cov])

if __name__ == "__main__":
    demo.launch()
