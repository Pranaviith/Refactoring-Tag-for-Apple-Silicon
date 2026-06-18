"""Shared pipeline state for Gradio UI and FastAPI."""

from __future__ import annotations

import threading
import traceback
from pathlib import Path

from pipeline import count_outputs, export_versioned_dataset, run_pipeline

DEFAULT_OUTPUT = str(Path(__file__).parent / "outputs")
DEFAULT_THRESHOLD = 0.65
DEFAULT_TAGS = ["healthy", "cavity"]

_lock = threading.Lock()
_running = threading.Event()
_results: list[dict] = []
_config: dict = {}


def parse_tags(tags: str | list[str]) -> list[str]:
    if isinstance(tags, list):
        return [t.strip() for t in tags if str(t).strip()]
    return [t.strip() for t in tags.split(",") if t.strip()]


def is_running() -> bool:
    return _running.is_set()


def _serialize_result(result: dict) -> dict:
    return {
        "filename": result["path"].name,
        "path": str(result["path"]),
        "status": result["status"],
        "error": result.get("error"),
        "detections": [
            {
                "label": d["label"],
                "score": d["score"],
                "bbox": d["bbox"],
                "has_mask": d.get("mask") is not None,
            }
            for d in result.get("detections", [])
        ],
    }


def get_status() -> dict:
    with _lock:
        results = list(_results)
        config = dict(_config)

    if not results:
        return {
            "running": is_running(),
            "current": 0,
            "total": 0,
            "progress": 0,
            "stats": {"final": 0, "review": 0, "error": 0},
            "label": "Running..." if is_running() else "Idle",
            "results": [],
            "config": config,
        }

    last = results[-1]
    current = last.get("current", len(results))
    total = last.get("total", max(len(results), 1))
    stats = last.get("stats", {})
    label = (
        f"Processed {current}/{total} | "
        f"Final: {stats.get('final', 0)} | "
        f"Review: {stats.get('review', 0)} | "
        f"Errors: {stats.get('error', 0)}"
    )

    return {
        "running": is_running(),
        "current": current,
        "total": total,
        "progress": int(100 * current / total) if total else 0,
        "stats": stats,
        "label": label,
        "results": [_serialize_result(r) for r in results],
        "config": config,
    }


def get_results_for_ui() -> list[dict]:
    with _lock:
        return list(_results)


def _worker(input_folder: str, class_tags: list[str], threshold: float, output_root: str, use_sam2: bool):
    global _results
    try:
        for result in run_pipeline(input_folder, class_tags, threshold, output_root, use_sam2):
            with _lock:
                _results.append(result)
    except Exception:
        traceback.print_exc()
    finally:
        _running.clear()


def start_pipeline(
    input_folder: str,
    tags: str | list[str],
    threshold: float = DEFAULT_THRESHOLD,
    output_root: str = DEFAULT_OUTPUT,
    use_sam2: bool = True,
) -> dict:
    global _results, _config

    if not input_folder:
        return {"ok": False, "message": "Input folder is required."}

    input_path = Path(input_folder)
    if not input_path.is_dir():
        return {"ok": False, "message": f"Folder not found: {input_folder}"}

    if is_running():
        return {"ok": False, "message": "Pipeline is already running."}

    class_tags = parse_tags(tags) or DEFAULT_TAGS
    with _lock:
        _results = []
        _config = {
            "input_folder": str(input_path),
            "tags": class_tags,
            "threshold": threshold,
            "output_root": output_root,
            "use_sam2": use_sam2,
        }

    _running.set()
    threading.Thread(
        target=_worker,
        args=(str(input_path), class_tags, threshold, output_root, use_sam2),
        daemon=True,
    ).start()

    return {"ok": True, "message": "Pipeline started."}


def build_export(output_root: str, tags: str | list[str]) -> dict:
    class_tags = parse_tags(tags) or DEFAULT_TAGS
    counts = count_outputs(output_root)
    zip_path = export_versioned_dataset(Path(output_root), class_tags)
    return {
        "counts": counts,
        "zip_path": str(zip_path) if zip_path else None,
    }
