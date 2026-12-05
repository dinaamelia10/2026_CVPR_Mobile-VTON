#!/usr/bin/env bash
set -e

echo "=== Menginstall paket tambahan untuk Mobile-VTON di Kaggle ==="
echo "Catatan: tidak menimpa torch/torchvision bawaan Kaggle, dan melewati mmcv/mmengine/pycocotools."

pip install -q \
    "diffusers==0.32.2" \
    "transformers==4.42.0" \
    "accelerate==1.12.0" \
    "peft==0.9.0" \
    "timm" \
    "safetensors" \
    "huggingface-hub" \
    "einops" \
    "omegaconf" \
    "sentencepiece" \
    "tiktoken" \
    "fvcore"

echo "=== Instalasi selesai. Cek environment dengan: python my_work/scripts/check_env.py ==="
