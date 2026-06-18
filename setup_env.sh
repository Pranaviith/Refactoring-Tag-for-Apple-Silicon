#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

echo "Tag-Forge — setup"
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --quiet --upgrade pip wheel setuptools

pip install torch torchvision
pip install -r "$SCRIPT_DIR/requirements.txt"
pip install "git+https://github.com/facebookresearch/sam2.git" || echo "SAM2 install failed — masks will be skipped."

python3 - <<'PY'
import torch, gradio, fastapi, PIL, cv2, yaml
print(f"torch={torch.__version__} mps={torch.backends.mps.is_available()}")
print(f"gradio={gradio.__version__} fastapi={fastapi.__version__}")
try:
    import sam2
    print(f"sam2={sam2.__version__}")
except Exception as e:
    print(f"sam2 unavailable: {e}")
PY

echo ""
echo "Ready:"
echo "  source $VENV_DIR/bin/activate"
echo "  python app.py      # UI on :7866"
echo "  python api.py      # API on :8000"
