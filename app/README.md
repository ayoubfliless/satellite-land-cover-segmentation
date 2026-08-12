---
title: Satellite Land-Cover Segmentation
emoji: 🛰️
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: true
license: mit
---

# Satellite Land-Cover Segmentation (OpenEarthMap)

Upload an aerial / satellite image tile and get a **per-pixel land-cover map**
across 8 classes (bareland, rangeland, developed space, road, tree, water,
agriculture, building), rendered as a color overlay plus an interactive
before/after map slider.

- Model: U-Net with an EfficientNet-B4 encoder (mIoU 0.638, runs on CPU).
- Trained on the [OpenEarthMap](https://open-earth-map.org/) dataset.
- Code & training notebook: https://github.com/ayoubfliless/satellite-land-cover-segmentation

Built by [Ayoub Fliless](https://github.com/ayoubfliless).
