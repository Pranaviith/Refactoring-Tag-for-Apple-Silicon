# ⚙️ Refactoring Tag for Apple Silicon

This is a hardware-optimized, metadata-driven auto-labeling data pipeline designed for generating high-quality YOLO instance segmentation datasets. 

It is tailored for Apple Silicon (Mac MPS/CPU unified memory) to prevent Out-Of-Memory (OOM) crashes and MPS-unsupported operator errors, and provides real-time progress monitoring and visual error tracking through a Gradio dashboard.

---

## 🚀 Key Features

*   **Metadata-Driven Labeling**: Automatically extracts class labels based on the parent folder name of scanned images (e.g. `data/Cavity/img.jpg` -> Class: `Cavity`), eliminating zero-shot classification latency.
*   **Precision Refinement**: Generates a center-anchored bounding box `[W*0.15, H*0.15, W*0.85, H*0.85]` for each image and runs it through **Segment Anything Model 2 (SAM2)** on CPU to produce precise, high-fidelity logical boundary polygon segmentations.
*   **Active Learning Confidence Gate**: Labeled images with SAM2 IoU scores meeting or exceeding the user-defined threshold go straight to `/final_dataset` along with their YOLO segmentations (`.txt`). Low confidence images are gracefully routed to `/review_queue` for human auditing.
*   **Apple Silicon Optimization**: 
    *   Forces SAM2 to run on CPU context, preventing MPS `NotImplementedError` crashes.
    *   Explicit `gc.collect()` garbage collection and `torch.mps.empty_cache()` flushes unified memory after processing every image to eliminate RAM leaks on large batches.
    *   Mac system ghost shadow file filtering (ignores files starting with `._`).
*   **Gradio Dashboard**: Single-page Gradio UI styled with a modern Soft theme featuring setup sliders, real-time batch progress stats (`Processed X/Y | Final: A | Review: B | Errors: C`), latest image preview, and one-click zipped YOLO dataset exporter.
*   **Visual Error Indicators**: Corrupted or unreadable images are caught gracefully and represented as red error cards inside the dashboard gallery, showing the exact error trace.

---

## 📁 Repository Structure

```
AUTO LB/
├── app.py              # Gradio Single-Page Dashboard & Thread Orchestration
├── pipeline.py         # Image Scanning, Metadata Extraction, YOLO Segmentations, & Export
├── models.py           # SAM2 Loading & CPU Inference Wrapper
├── requirements.txt    # Pinned Python Dependencies
├── setup_env.sh        # Python Virtual Environment Bootstrapping Script
├── sam2_hiera_large.pt # SAM2 Model Checkpoint (Weights)
├── sam2_hiera_l.yaml   # SAM2 Model Configuration
└── outputs/            # Default Outputs directory
    ├── final_dataset/  # High-confidence images + YOLO .txt pairs (polygons)
    └── review_queue/   # Low-confidence images for manual review
```

---

## 📦 Installation & Setup

### 1. Bootstrap the Environment
Run the setup shell script to create a virtual environment, install PyTorch with MPS, and pull dependencies (including the SAM2 codebase):

```bash
chmod +x setup_env.sh
./setup_env.sh
```

### 2. Download SAM2 Model Checkpoint
Ensure you have the `sam2_hiera_large.pt` checkpoint inside the workspace directory. If you do not have it, download it via `curl`:

```bash
curl -L -o sam2_hiera_large.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
```

---

## 🖥️ Usage Guide

### 1. Launch the Dashboard
Activate the virtual environment and start the Gradio app:

```bash
source .venv/bin/activate
python app.py
```
By default, the server runs on **http://localhost:7866**.

### 2. Configure and Start Batch Setup
*   **Raw Data Path**: Point to your raw folder containing structured label subdirectories (e.g. `/Users/username/Desktop/my_images/`).
*   **Output Directory**: Specify where the final routed dataset and review queues will be created.
*   **YOLO Class Names**: Enter class names corresponding to the subdirectory folder names in a comma-separated string (e.g., `healthy, cavity`).
*   **Confidence Gate**: Set the threshold slider (default `0.65`).
*   **Start Processing**: Click **🚀 Start Processing Batch**.

### 3. Monitor Execution
*   Switch to the **Live Monitor** tab.
*   Observe the real-time progress bar, label counter, and the gallery.
*   Successfully processed images are marked with green icons (✅ Final) or yellow icons (🔍 Review).
*   Any unreadable or corrupted files display as a red thumbnail labeled with the specific processing crash trace (❌ File (Error)).

### 4. Build and Export Dataset
*   Switch to the **YOLO Export** tab.
*   Click **Refresh & Build YOLO Dataset**.
*   This duplicates the final dataset, generates the matching YOLO `data.yaml` configuration, and produces a ready-to-train versioned `.zip` file available for direct download.
