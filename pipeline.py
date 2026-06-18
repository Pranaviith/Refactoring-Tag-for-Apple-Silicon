"""Scan images, label from parent folder, segment with SAM2, export YOLO polygons."""

from __future__ import annotations

import datetime
import gc
import os
import shutil
import zipfile
from pathlib import Path
from typing import Generator

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CONFIDENCE_THRESHOLD = 0.65


def _clear_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _ensure_dirs(output_root: Path) -> tuple[Path, Path, Path]:
    final_images = output_root / "final_dataset" / "images"
    final_labels = output_root / "final_dataset" / "labels"
    review = output_root / "review_queue"
    for d in (final_images, final_labels, review):
        d.mkdir(parents=True, exist_ok=True)
    return final_images, final_labels, review


def scan_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    found = [
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not p.name.startswith("._")
    ]
    found.sort()
    return found


def write_yolo_annotation(
    detections: list[dict],
    class_tags: list[str],
    img_path: Path,
    dest_label_dir: Path,
    img_w: int,
    img_h: int,
) -> Path:
    label_map = {tag.lower().strip(): i for i, tag in enumerate(class_tags)}
    lines: list[str] = []

    for det in detections:
        label_key = det["label"].lower().strip()
        class_id = next(
            (idx for tag, idx in label_map.items() if tag in label_key or label_key in tag),
            len(class_tags),
        )

        polygon_str = ""
        if det.get("mask") is not None:
            try:
                import cv2

                contours, _ = cv2.findContours(
                    det["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    pts = []
                    for pt in contour:
                        x, y = pt[0]
                        pts.append(f"{max(0, min(img_w, x)) / img_w:.6f} {max(0, min(img_h, y)) / img_h:.6f}")
                    if len(pts) >= 3:
                        polygon_str = " ".join(pts)
            except Exception:
                polygon_str = ""

        if not polygon_str:
            x1, y1, x2, y2 = det["bbox"]
            x1, x2 = max(0.0, min(img_w, x1)), max(0.0, min(img_w, x2))
            y1, y2 = max(0.0, min(img_h, y1)), max(0.0, min(img_h, y2))
            polygon_str = (
                f"{x1/img_w:.6f} {y1/img_h:.6f} "
                f"{x2/img_w:.6f} {y1/img_h:.6f} "
                f"{x2/img_w:.6f} {y2/img_h:.6f} "
                f"{x1/img_w:.6f} {y2/img_h:.6f}"
            )

        lines.append(f"{class_id} {polygon_str}")

    ann_path = dest_label_dir / f"{img_path.stem}.txt"
    ann_path.write_text("\n".join(lines))
    return ann_path


def draw_detections(image: Image.Image, detections: list[dict], threshold: float) -> Image.Image:
    vis = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", vis.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except Exception:
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        score = det["score"]
        colour = (72, 199, 116, 200) if score >= threshold else (255, 107, 107, 200)
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=3)
        tag_text = f"{det['label']} {score:.2f}"
        draw.rectangle([x1, y1 - 18, x1 + len(tag_text) * 8, y1], fill=colour)
        draw.text((x1 + 2, y1 - 17), tag_text, fill=(255, 255, 255, 255), font=font)

    return Image.alpha_composite(vis, overlay).convert("RGB")


def make_error_card(filename: str, error: str, size: int = 400) -> Image.Image:
    img = Image.new("RGB", (size, size), (180, 50, 50))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((12, 40), f"File: {filename}", fill=(255, 255, 255), font=font)
    y = 90
    for line in _wrap_text(error, 38)[:8]:
        draw.text((12, y), line, fill=(255, 255, 255), font=font)
        y += 28
    return img


def _wrap_text(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], []
    for word in words:
        trial = " ".join(current + [word])
        if len(trial) > width and current:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines


def process_image(
    img_path: Path,
    class_tags: list[str],
    threshold: float,
    output_root: Path,
    use_sam2: bool = True,
) -> dict:
    from models import run_sam2_refine

    result: dict = {
        "path": img_path,
        "status": "error",
        "detections": [],
        "preview": None,
        "error": None,
    }

    try:
        image = Image.open(img_path).convert("RGB")
    except Exception as exc:
        result["error"] = f"Cannot open image: {exc}"
        result["preview"] = make_error_card(img_path.name, result["error"])
        _clear_memory()
        return result

    w, h = image.width, image.height
    detections = [{
        "label": img_path.parent.name,
        "bbox": [w * 0.15, h * 0.15, w * 0.85, h * 0.85],
        "score": 1.0,
    }]

    if use_sam2:
        try:
            detections = run_sam2_refine(image, detections)
        except Exception as exc:
            result["error"] = f"SAM2 error: {exc}"
            result["preview"] = make_error_card(img_path.name, result["error"])
            _clear_memory()
            return result

    result["detections"] = detections

    try:
        final_img_dir, final_label_dir, review_dir = _ensure_dirs(output_root)
        confident = [d for d in detections if d["score"] >= threshold]

        if confident:
            shutil.copy2(img_path, final_img_dir / img_path.name)
            write_yolo_annotation(confident, class_tags, img_path, final_label_dir, w, h)
            result["status"] = "final"
        else:
            shutil.copy2(img_path, review_dir / img_path.name)
            result["status"] = "review"
    except Exception as exc:
        result["error"] = f"Pipeline routing error: {exc}"
        result["preview"] = make_error_card(img_path.name, result["error"])
        _clear_memory()
        return result

    try:
        result["preview"] = draw_detections(image, detections, threshold)
    except Exception:
        result["preview"] = image.copy()

    _clear_memory()
    return result


def run_pipeline(
    input_folder: str,
    class_tags: list[str],
    threshold: float,
    output_root: str,
    use_sam2: bool = True,
) -> Generator[dict, None, None]:
    images = scan_images(input_folder)
    total = len(images)
    out_root = Path(output_root)
    stats = {"final": 0, "review": 0, "error": 0}

    for i, img_path in enumerate(images, start=1):
        res = process_image(img_path, class_tags, threshold, out_root, use_sam2)
        if res["status"] in stats:
            stats[res["status"]] += 1
        res.update({"current": i, "total": total, "stats": dict(stats)})
        yield res


def export_versioned_dataset(output_root: Path, class_tags: list[str]) -> Path | None:
    final_images = output_root / "final_dataset" / "images"
    if not final_images.is_dir() or not any(final_images.iterdir()):
        return None

    version_id = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    dataset_name = f"Dataset_v{version_id}"
    export_path = output_root / dataset_name

    if export_path.exists():
        shutil.rmtree(export_path)
    shutil.copytree(output_root / "final_dataset", export_path)

    yaml_path = export_path / "data.yaml"
    yaml_path.write_text(yaml.dump({
        "path": f"./{dataset_name}",
        "train": "images",
        "val": "images",
        "names": {i: name for i, name in enumerate(class_tags)},
    }, default_flow_style=False))

    zip_path = output_root / f"{dataset_name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(export_path):
            for file in files:
                file_path = Path(root) / file
                zf.write(file_path, file_path.relative_to(output_root))

    return zip_path


def count_outputs(output_root: str | Path) -> dict[str, int]:
    root = Path(output_root)
    final_images = root / "final_dataset" / "images"
    final_labels = root / "final_dataset" / "labels"
    review = root / "review_queue"

    def _count_images(directory: Path) -> int:
        if not directory.is_dir():
            return 0
        return sum(
            1 for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    return {
        "final": _count_images(final_images),
        "labels": len(list(final_labels.glob("*.txt"))) if final_labels.is_dir() else 0,
        "review": _count_images(review),
    }
