#!/usr/bin/env bash
set -e

VENV_DIR="/kaggle/working/.venv_mobile_vton"
PYTHON="$VENV_DIR/bin/python"

echo "=== 1. Membuat virtual environment Python 3.10 via uv ==="
echo "(Kaggle memakai Python 3.13 secara default yang bentrok dengan diffusers==0.32.2 / transformers==4.42.0)"
uv python install 3.10
uv venv "$VENV_DIR" --python 3.10

echo "=== 2. Install PyTorch 2.1.2+cu118 & NumPy 1.26.4 ==="
uv pip install --python "$PYTHON" \
    torch==2.1.2 torchvision==0.16.2 \
    --index-url https://download.pytorch.org/whl/cu118

uv pip install --python "$PYTHON" "numpy==1.26.4"

echo "=== 3. Install dependensi Mobile-VTON (tanpa mmcv/mmengine/pycocotools) ==="
uv pip install --python "$PYTHON" \
    "diffusers==0.32.2" \
    "transformers==4.42.0" \
    "accelerate==1.12.0" \
    "peft==0.9.0" \
    "huggingface-hub==0.26.2" \
    "timm" \
    "safetensors" \
    "einops" \
    "omegaconf" \
    "sentencepiece" \
    "tiktoken" \
    "fvcore" \
    "matplotlib" \
    "scipy" \
    "scikit-image" \
    "opencv-python-headless"

echo "=== 4. Patch torchao_quantizer.py agar diffusers 0.32.2 kompatibel dengan torch 2.0.1 ==="
"$PYTHON" - << 'EOF'
from pathlib import Path
import diffusers

target = Path(diffusers.__file__).parent / "quantizers" / "torchao" / "torchao_quantizer.py"
source = target.read_text()
old = """    else:
        SUPPORTED_TORCH_DTYPES_FOR_QUANTIZATION = (
            torch.int8,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        )
"""
new = """    else:
        SUPPORTED_TORCH_DTYPES_FOR_QUANTIZATION = (
            torch.int8,
        )
"""
if old in source:
    target.write_text(source.replace(old, new, 1))
    print("Patch torchao_quantizer.py berhasil diterapkan.")
elif new in source:
    print("Patch torchao_quantizer.py sudah diterapkan sebelumnya.")
else:
    raise RuntimeError("Pola torchao_quantizer.py tidak ditemukan.")
EOF

echo "=== Selesai! Jalankan kode dengan: $PYTHON ==="
