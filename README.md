# 🛰️ Satellite Land-Cover Segmentation

Per-pixel semantic segmentation of aerial / satellite imagery into **8 land-cover
classes** (bareland, rangeland, developed space, road, tree, water, agriculture,
building), trained on the [**OpenEarthMap**](https://open-earth-map.org/) benchmark.
Upload a tile in the live demo and get an instant colored land-cover map with an
interactive before/after slider.

<p align="center">
  <a href="https://satellite-land-cover-segmentation.streamlit.app"><b>▶ Live Demo</b></a> ·
  <a href="notebooks/train_openearthmap_kaggle.ipynb"><b>Training Notebook</b></a> ·
  <a href="#results"><b>Results</b></a>
</p>

<!-- Replace with your demo GIF once recorded: -->
<p align="center"><img src="assets/demo.gif" alt="Live demo" width="750"></p>

---

## Why this project

A clean, **end-to-end, deployed** computer-vision project: get the data → train →
benchmark two architectures → evaluate honestly → export to ONNX → ship a live
demo. It targets **CV/ML Engineering** and **Remote Sensing**, and it's
deployment-aware: the model is exported to **ONNX** and benchmarked for **CPU
inference**, so the live demo runs without a GPU.

## What it does

Given an aerial image, a **U-Net** with an **EfficientNet-B4** encoder
predicts a land-cover class for every pixel. The [demo](https://satellite-land-cover-segmentation.streamlit.app)
renders the prediction as a color overlay on an interactive Leaflet map with an
opacity slider, plus per-class coverage percentages.

## Results

Trained on OpenEarthMap (2,303 train / 384 val) at native resolution. I benchmarked
two architectures under **identical conditions (same encoder, 60 epochs each)** and
shipped the winner:

| Model | Encoder | Val mIoU (60 epochs, no TTA) |
|-------|---------|:----------------------------:|
| **U-Net** (shipped) | EfficientNet-B4 | **0.629** |
| DeepLabv3+          | EfficientNet-B4 | 0.604 |

Evaluated with **test-time augmentation**, the shipped U-Net reaches
**mIoU 0.638 · mean Dice 0.772 · pixel accuracy 0.788**.

**Per-class (U-Net, with TTA):**

| Metric | Building | Agriculture | Water | Tree | Road | Developed | Rangeland | Bareland |
|--------|:--------:|:-----------:|:-----:|:----:|:----:|:---------:|:---------:|:--------:|
| IoU  | 0.78 | 0.76 | 0.75 | 0.69 | 0.64 | 0.56 | 0.54 | 0.39 |
| Dice | 0.88 | 0.86 | 0.86 | 0.82 | 0.78 | 0.72 | 0.70 | 0.56 |

<p align="center">
  <img src="assets/confusion_matrix.png" width="45%">
  <img src="assets/sample_predictions.png" width="45%">
</p>

### Deployment benchmark

CPU inference latency at 512×512 (batch 1), PyTorch vs. ONNX Runtime:

| Runtime | Latency | Model size |
|---------|:-------:|:----------:|
| PyTorch (CPU)   | 907 ms | — |
| ONNX Runtime    | 307 ms | 78 MB |

ONNX Runtime is **2.95× faster** on CPU — the deployment path used by the live demo.

## Repo structure

```
├── streamlit_app.py        # LIVE DEMO (Streamlit + ONNX) — deployed on Streamlit Cloud
├── requirements.txt        # demo deps (streamlit, onnxruntime, …)
├── requirements-train.txt  # training/eval deps (torch, smp, …)
├── models/
│   └── unet_openearthmap.onnx   # exported model the demo runs
├── notebooks/
│   ├── train_openearthmap_kaggle.ipynb  # Kaggle: train (B4) → eval → compare → ONNX
│   ├── evaluate_unet_kaggle.ipynb       # eval-only: metrics, figures, ONNX export
│   └── train_openearthmap.ipynb         # Colab variant
├── src/
│   ├── model.py            # architecture, classes, palette, preprocessing
│   └── predict.py          # inference + CLI
├── app/                    # alternative Gradio app (for HF Spaces / local)
├── assets/                 # confusion matrix, sample predictions, metrics.json
└── LICENSE
```

## Reproduce

**Train (free GPU):** open `notebooks/train_openearthmap_kaggle.ipynb` on Kaggle,
attach the OpenEarthMap dataset, set the accelerator to GPU, and `Run all`. It
trains both architectures, evaluates them, and exports the weights + ONNX.

**Run the demo locally:**

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The demo loads `models/unet_openearthmap.onnx` and runs on CPU via ONNX Runtime —
no GPU or PyTorch needed. It's deployed free on **Streamlit Community Cloud**
(connect the GitHub repo, main file `streamlit_app.py`).

## Model & data notes

- **Dataset:** [OpenEarthMap](https://zenodo.org/records/7223446) (Xia et al.,
  WACV 2023) — 8 classes, 0.25–0.5 m GSD, 44 countries. Trained on the public
  Kaggle mirror (2,303 train / 384 val); the xBD-sourced tiles are excluded.
- **Architecture:** U-Net with an **EfficientNet-B4** encoder (ImageNet-pretrained).
  U-Net was chosen after it beat DeepLabv3+ (0.629 vs 0.604) in a fair 60-epoch
  comparison on the same encoder.
- **Best on:** aerial / satellite-style tiles — it's a land-cover model, not a
  general image classifier.

## License

MIT © 2026 [Ayoub Fliless](https://github.com/ayoubfliless). OpenEarthMap labels
are CC BY-NC-SA 4.0; see the dataset page for source-image licenses.
