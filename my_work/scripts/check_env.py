"""Cek kesiapan GPU, dependensi Python, dan modul Mobile-VTON sebelum inferensi."""

import importlib
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def main():
    print("=== 1. Cek PyTorch & GPU ===")
    import torch

    print(f"Python       : {sys.version.split()[0]}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"CUDA avail   : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"GPU [{idx}]      : {props.name} ({vram_gb:.2f} GB VRAM)")
    else:
        print("PERINGATAN: GPU tidak aktif! Aktifkan Accelerator GPU di panel kanan Kaggle.")

    print("\n=== 2. Cek Paket Utama ===")
    packages = [
        "diffusers",
        "transformers",
        "accelerate",
        "peft",
        "timm",
        "safetensors",
        "huggingface_hub",
        "einops",
        "omegaconf",
        "PIL",
        "cv2",
        "skimage",
        "fvcore",
    ]
    failed = []
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "OK")
            print(f"  [OK] {pkg:<16} -> {ver}")
        except Exception as exc:
            print(f"  [FAIL] {pkg:<14} -> {exc}")
            failed.append(pkg)

    print("\n=== 3. Cek Modul Repo Mobile_VTON ===")
    repo_modules = [
        "Mobile_VTON.utils.misc",
        "Mobile_VTON.models.autoencoders.vae",
        "Mobile_VTON.models.unets.unet_2d_condition_tryon",
        "Mobile_VTON.models.unets.unet_2d_condition_garment",
        "Mobile_VTON.pipelines.tryon_pipeline_full_cat",
    ]
    for mod_name in repo_modules:
        try:
            importlib.import_module(mod_name)
            print(f"  [OK] {mod_name}")
        except Exception as exc:
            print(f"  [FAIL] {mod_name} -> {exc}")
            failed.append(mod_name)

    if failed:
        print(f"\nKESIMPULAN: Ada {len(failed)} modul gagal dimuat: {failed}")
        sys.exit(1)
    print("\nKESIMPULAN: Semua environment dan modul Mobile-VTON siap dipakai!")


if __name__ == "__main__":
    main()
