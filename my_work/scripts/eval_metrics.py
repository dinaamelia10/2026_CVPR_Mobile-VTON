"""Evaluasi metrik Mobile-VTON (SSIM, LPIPS, FID) dan profil parameter/ukuran komponen."""

import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def folder_size_mb(path: str) -> float:
    """Hitung total ukuran file dalam folder (MB)."""
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = os.path.join(root, fname)
            if os.path.isfile(fpath):
                total += os.path.getsize(fpath)
    return total / (1024 ** 2)


def profile_checkpoint(ckpt_path: str) -> None:
    """Hitung jumlah parameter dan ukuran file tiap komponen model."""
    from diffusers.models.autoencoders import AutoencoderKL
    from transformers import AutoModel, CLIPTextModelWithProjection
    from Mobile_VTON.models.autoencoders.vae import Decoder
    from Mobile_VTON.models.unets.unet_2d_condition_garment import (
        UNet2DConditionModel as Unet_Garment,
    )
    from Mobile_VTON.models.unets.unet_2d_condition_tryon import (
        UNet2DConditionModel as Unet_Tryon,
    )

    with open(os.path.join(ckpt_path, "vae_decoder", "decoder.json"), "r") as f:
        vd_cfg = json.load(f)
    vae_decoder = Decoder(**vd_cfg)
    vae_decoder.load_state_dict(
        torch.load(os.path.join(ckpt_path, "vae_decoder", "decoder.pt"), map_location="cpu"),
        strict=True,
    )

    components = [
        ("text_encoder", CLIPTextModelWithProjection.from_pretrained(ckpt_path, subfolder="text_encoder")),
        ("text_encoder_2", CLIPTextModelWithProjection.from_pretrained(ckpt_path, subfolder="text_encoder_2")),
        ("image_encoder (DINOv2)", AutoModel.from_pretrained(ckpt_path, subfolder="image_encoder")),
        ("vae (encoder)", AutoencoderKL.from_pretrained(ckpt_path, subfolder="vae")),
        ("vae_decoder (custom)", vae_decoder),
        ("denoiser_garment (GarmentNet)", Unet_Garment.from_pretrained(ckpt_path, subfolder="denoiser_garment")),
        ("denoiser (TryOnNet)", Unet_Tryon.from_pretrained(ckpt_path, subfolder="denoiser")),
    ]

    print("\n=== PROFIL KOMPONEN MODEL MOBILE-VTON ===")
    print(f"{'Komponen':<34} | {'Parameter (Juta)':>16} | {'Ukuran Disk (MB)':>16}")
    print("-" * 74)
    total_params = 0
    total_mb = 0.0
    for name, mod in components:
        subfolder = name.split(" ")[0]
        params = sum(p.numel() for p in mod.parameters())
        size_mb = folder_size_mb(os.path.join(ckpt_path, subfolder))
        total_params += params
        total_mb += size_mb
        print(f"{name:<34} | {params / 1e6:>16.2f} | {size_mb:>16.2f}")
    print("-" * 74)
    print(f"{'TOTAL':<34} | {total_params / 1e6:>16.2f} | {total_mb:>16.2f}")


def eval_paired(pred_dir: str, gt_dir: str, device: torch.device) -> None:
    """Hitung rata-rata SSIM dan LPIPS pada hasil inferensi paired."""
    from skimage.metrics import structural_similarity as ssim_fn

    try:
        import lpips
    except ImportError:
        print("Paket 'lpips' belum terpasang. Jalankan: uv pip install --python <PYTHON> lpips")
        return

    loss_fn = lpips.LPIPS(net="alex").to(device).eval()
    to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])

    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*")))
    ssim_scores, lpips_scores = [], []

    for pred_path in pred_files:
        fname = os.path.basename(pred_path)
        # inference.py menamai output: f"{im_name[:-4]}_{c_name}"
        # Untuk paired, misal 00006_00_00006_00.jpg -> cari kecocokan di gt_dir
        gt_path = None
        for cand in os.listdir(gt_dir):
            stem = os.path.splitext(cand)[0]
            if fname == f"{stem}_{cand}":
                gt_path = os.path.join(gt_dir, cand)
                break
        if gt_path is None:
            for cand in os.listdir(gt_dir):
                if fname.startswith(os.path.splitext(cand)[0] + "_"):
                    gt_path = os.path.join(gt_dir, cand)
                    break
        if gt_path is None or not os.path.exists(gt_path):
            continue

        pred_pil = Image.open(pred_path).convert("RGB")
        gt_pil = Image.open(gt_path).convert("RGB").resize(pred_pil.size, Image.BICUBIC)

        pred_np = np.array(pred_pil)
        gt_np = np.array(gt_pil)
        ssim_val = ssim_fn(gt_np, pred_np, channel_axis=2, data_range=255)
        ssim_scores.append(float(ssim_val))

        with torch.no_grad():
            t_pred = to_tensor(pred_pil).unsqueeze(0).to(device)
            t_gt = to_tensor(gt_pil).unsqueeze(0).to(device)
            lpips_val = loss_fn(t_pred, t_gt).item()
            lpips_scores.append(float(lpips_val))

    if not ssim_scores:
        print(f"Tidak ditemukan pasangan gambar yang cocok antara {pred_dir} dan {gt_dir}.")
        return

    print(f"\n=== HASIL EVALUASI PAIRED ({len(ssim_scores)} gambar) ===")
    print(f"SSIM  (lebih tinggi lebih baik): {np.mean(ssim_scores):.4f} +/- {np.std(ssim_scores):.4f}")
    print(f"LPIPS (lebih rendah lebih baik): {np.mean(lpips_scores):.4f} +/- {np.std(lpips_scores):.4f}")


def eval_fid(pred_dir: str, gt_dir: str) -> None:
    """Hitung FID memakai clean-fid."""
    try:
        from cleanfid import fid
    except ImportError:
        print("Paket 'clean-fid' belum terpasang. Jalankan: uv pip install --python <PYTHON> clean-fid")
        return

    score = fid.compute_fid(pred_dir, gt_dir, mode="clean")
    print(f"\n=== HASIL FID ===")
    print(f"FID (lebih rendah lebih baik): {score:.4f}")


def main():
    parser = argparse.ArgumentParser("Evaluasi metrik dan profil model Mobile-VTON")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path folder checkpoint untuk profil parameter")
    parser.add_argument("--pred_dir", type=str, default=None, help="Folder output gambar hasil try-on")
    parser.add_argument("--gt_dir", type=str, default=None, help="Folder gambar ground truth (mis. test/image)")
    parser.add_argument("--run_fid", action="store_true", help="Hitung FID (disarankan >= 50 gambar)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.checkpoint_path:
        profile_checkpoint(args.checkpoint_path)

    if args.pred_dir and args.gt_dir:
        eval_paired(args.pred_dir, args.gt_dir, device)
        if args.run_fid:
            eval_fid(args.pred_dir, args.gt_dir)


if __name__ == "__main__":
    main()
