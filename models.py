"""SAM2 model loading and mask refinement (Apple Silicon safe)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

SAM_DEVICE = "cpu"  # MPS lacks several SAM2 ops; CPU is stable on Mac
SAM_PREDICTOR = None


def load_sam2():
    global SAM_PREDICTOR
    if SAM_PREDICTOR is not None:
        return SAM_PREDICTOR

    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        raise ImportError(
            "SAM2 not installed. Run: pip install git+https://github.com/facebookresearch/sam2.git"
        ) from exc

    checkpoint = Path("sam2_hiera_large.pt")
    if not checkpoint.exists():
        checkpoint = Path(__file__).parent / "sam2_hiera_large.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"SAM2 checkpoint missing: {checkpoint}")

    model = build_sam2("sam2_hiera_l.yaml", str(checkpoint), device=SAM_DEVICE)
    SAM_PREDICTOR = SAM2ImagePredictor(model)
    return SAM_PREDICTOR


def run_sam2_refine(image: Image.Image, detections: list[dict]) -> list[dict]:
    predictor = load_sam2()
    predictor.set_image(np.array(image))

    refined: list[dict] = []
    for det in detections:
        bbox = np.array(det["bbox"], dtype=np.float32)
        with torch.no_grad():
            masks, _, _ = predictor.predict(box=bbox[None, :], multimask_output=False)

        if masks is not None and len(masks) > 0:
            refined.append({**det, "mask": masks[0]})
        else:
            refined.append(det)
    return refined
