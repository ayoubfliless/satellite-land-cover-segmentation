"""Inference helpers: run the trained segmenter on a single image.

Reused by the Gradio app and available as a CLI. Handles arbitrary image sizes
by resizing to a fixed inference size, then mapping the mask back.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from PIL import Image

from model import CLASS_NAMES, colorize, load_trained_model, preprocess

INFER_SIZE = 512  # square size the model runs at (keeps CPU inference fast)


def segment(image: Image.Image, model, device: str = "cpu",
            infer_size: int = INFER_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mask HxW int, color_overlay HxWx3 uint8) at the ORIGINAL size."""
    image = image.convert("RGB")
    orig_w, orig_h = image.size
    small = image.resize((infer_size, infer_size), Image.BILINEAR)

    x = torch.from_numpy(preprocess(np.array(small))).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        mask_small = logits.argmax(1).squeeze(0).cpu().numpy().astype(np.uint8)

    # Upsample the mask back to the original resolution (nearest = keep labels).
    mask = np.array(
        Image.fromarray(mask_small).resize((orig_w, orig_h), Image.NEAREST)
    )
    return mask, colorize(mask)


def class_coverage(mask: np.ndarray) -> Dict[str, float]:
    """Percentage of pixels per class (skips the Unknown/background class)."""
    total = mask.size
    out = {}
    for idx, name in enumerate(CLASS_NAMES):
        if idx == 0:
            continue
        pct = float((mask == idx).sum()) / total * 100.0
        if pct > 0.1:
            out[name] = round(pct, 1)
    return dict(sorted(out.items(), key=lambda kv: kv[1], reverse=True))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Segment an aerial image tile.")
    parser.add_argument("image", help="Path to an RGB image file.")
    parser.add_argument("--weights", default="models/unet_openearthmap.pt")
    parser.add_argument("--arch", default="Unet")
    parser.add_argument("--out", default="overlay.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_trained_model(args.weights, arch=args.arch, device=device)
    mask, overlay = segment(Image.open(args.image), model, device=device)
    Image.fromarray(overlay).save(args.out)
    print(f"Saved overlay -> {args.out}")
    for name, pct in class_coverage(mask).items():
        print(f"{name:20s} {pct:5.1f}%")
