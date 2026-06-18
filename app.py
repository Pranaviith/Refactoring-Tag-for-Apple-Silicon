"""Tag-Forge — minimal Gradio dashboard."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

import service
from pipeline import count_outputs, make_error_card

THEME = gr.themes.Monochrome(
    primary_hue="slate",
    secondary_hue="gray",
    neutral_hue="gray",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
)


def _gallery_from_status() -> tuple[int, list, str, str]:
    status = service.get_status()
    results = service.get_results_for_ui()
    pct = status.get("progress", 0)
    label = status["label"]

    gallery = []
    for r in results[-12:]:
        icon = {"final": "OK", "review": "?", "error": "ERR"}.get(r["status"], "ERR")
        caption = f"{icon} {r['path'].name}"
        if r.get("preview") is not None:
            gallery.append((r["preview"], caption))
        else:
            gallery.append((make_error_card(r["path"].name, r.get("error", "Unknown")), caption))

    output_root = status.get("config", {}).get("output_root", service.DEFAULT_OUTPUT)
    counts = count_outputs(output_root)
    stats = (
        f"Final: {counts['final']} | Labels: {counts['labels']} | "
        f"Review: {counts['review']}"
    )
    return pct, gallery, label, stats


def on_start(input_folder, tags, threshold, output_root, use_sam2):
    result = service.start_pipeline(input_folder, tags, threshold, output_root, use_sam2)
    return result["message"], 0, [], "Running", _gallery_from_status()[3]


def on_poll():
    pct, gallery, label, stats = _gallery_from_status()
    return pct, gallery, label, stats


def on_export(output_root, tags):
    data = service.build_export(output_root, tags)
    counts = data["counts"]
    stats = (
        f"Final: {counts['final']} | Labels: {counts['labels']} | "
        f"Review: {counts['review']}"
    )
    if data["zip_path"]:
        return stats, gr.update(value=data["zip_path"], visible=True)
    return stats, gr.update(value=None, visible=False)


def build_ui():
    with gr.Blocks(theme=gr.themes.Soft(), title="Refactoring Tag for Apple Silicon") as demo:
        gr.Markdown("# ⚙️ Refactoring Tag for Apple Silicon\n*Metadata-Driven Auto-Labeling for YOLOv8*")

        with gr.Row():
            input_folder = gr.Textbox(label="Input folder", placeholder=str(Path.cwd() / "test_data"))
            output_root = gr.Textbox(label="Output", value=service.DEFAULT_OUTPUT)

        with gr.Row():
            tags_input = gr.Textbox(label="Classes (comma-separated)", value=", ".join(service.DEFAULT_TAGS))
            threshold = gr.Slider(0, 1, value=service.DEFAULT_THRESHOLD, step=0.01, label="Confidence gate")
            use_sam2 = gr.Checkbox(value=True, label="SAM2 masks")

        with gr.Row():
            start_btn = gr.Button("Run", variant="primary")
            export_btn = gr.Button("Export YOLO zip")

        status_msg = gr.Textbox(label="Status", interactive=False)
        progress = gr.Slider(0, 100, value=0, label="Progress", interactive=False)
        batch_label = gr.Textbox(value="Idle", label="Batch", interactive=False)
        output_stats = gr.Textbox(value="Final: 0 | Labels: 0 | Review: 0", label="Output counts", interactive=False)
        gallery = gr.Gallery(label="Recent", columns=4, height=420, object_fit="contain")
        download = gr.File(label="Dataset zip", visible=False, interactive=False)

        start_btn.click(
            on_start,
            [input_folder, tags_input, threshold, output_root, use_sam2],
            [status_msg, progress, gallery, batch_label, output_stats],
        )
        export_btn.click(on_export, [output_root, tags_input], [output_stats, download])
        gr.Timer(2).tick(on_poll, outputs=[progress, gallery, batch_label, output_stats])

    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=7866)
