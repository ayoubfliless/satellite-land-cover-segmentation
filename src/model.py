"""Model, classes, palette, and preprocessing for the OpenEarthMap segmenter.

Shared by the training notebook and the Gradio demo so the architecture,
class list, color palette, and normalization stay identical end-to-end.
"""

from __future__ import annotations

from typing import List

import numpy as np
import segmentation_models_pytorch as smp
import torch

# ---------------------------------------------------------------------------
# OpenEarthMap classes. Index 0 is the "unknown/background" label used by the
# dataset; classes 1..8 are the real land-cover types.
# ---------------------------------------------------------------------------
CLASS_NAMES: List[str] = [
    "Unknown",           # 0
    "Bareland",          # 1
    "Rangeland",         # 2
    "Developed space",   # 3
    "Road",              # 4
    "Tree",              # 5
    "Water",             # 6
    "Agriculture land",  # 7
    "Building",          # 8
]
NUM_CLASSES = len(CLASS_NAMES)  # 9 (incl. background)

# RGB color for each class index, used to paint the segmentation overlay.
PALETTE: List[tuple] = [
    (0, 0, 0),        # 0 Unknown        - black / transparent
    (128, 0, 0),      # 1 Bareland       - dark red
    (0, 255, 36),     # 2 Rangeland      - bright green
    (148, 148, 148),  # 3 Developed      - grey
    (255, 255, 255),  # 4 Road           - white
    (34, 97, 38),     # 5 Tree           - dark green
    (0, 69, 255),     # 6 Water          - blue
    (75, 181, 73),    # 7 Agriculture    - medium green
    (222, 31, 7),     # 8 Building       - red
]

# Backbone/encoder. EfficientNet-B4 is a mid-size backbone chosen for accuracy;
# it still exports cleanly to ONNX and runs on CPU for the live demo.
ENCODER = "efficientnet-b4"
ENCODER_WEIGHTS = "imagenet"

# ImageNet normalization used by the encoder (smp expects this for imagenet weights).
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_model(arch: str = "DeepLabV3Plus", encoder: str = ENCODER,
                encoder_weights: str | None = ENCODER_WEIGHTS,
                num_classes: int = NUM_CLASSES):
    """Create a segmentation model.

    arch: one of "DeepLabV3Plus" (headline) or "Unet" (comparison baseline) —
    or any smp architecture name. Both use the same lightweight encoder so the
    comparison is apples-to-apples.
    """
    factory = getattr(smp, arch)
    return factory(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
    )


def preprocess(image_np: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB -> 3xHxW float32 normalized (no batch dim)."""
    x = image_np.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.transpose(x, (2, 0, 1))


def colorize(mask: np.ndarray) -> np.ndarray:
    """HxW int mask -> HxWx3 uint8 RGB using PALETTE."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for idx, color in enumerate(PALETTE):
        rgb[mask == idx] = color
    return rgb


def load_trained_model(weights_path: str, arch: str = "Unet",
                       device: str = "cpu"):
    """Build the model and load fine-tuned weights for inference."""
    model = build_model(arch=arch, encoder_weights=None)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
