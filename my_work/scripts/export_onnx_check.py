"""Uji kelayakan ekspor on-device (ONNX & TorchScript) untuk komponen ringan Mobile-VTON."""

import argparse
import json
import os
import sys
import time

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from Mobile_VTON.models.autoencoders.vae import Decoder


def main():
    parser = argparse.ArgumentParser("Uji ekspor ONNX & TorchScript vae_decoder Mobile-VTON")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="/kaggle/working/exported_onnx")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg_path = os.path.join(args.checkpoint_path, "vae_decoder", "decoder.json")
    ckpt_file = os.path.join(args.checkpoint_path, "vae_decoder", "decoder.pt")

    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    in_ch = cfg.get("in_channels", 16)
    decoder = Decoder(**cfg)
    decoder.load_state_dict(torch.load(ckpt_file, map_location="cpu"), strict=True)
    decoder.eval().requires_grad_(False)

    dummy_latent = torch.randn(1, in_ch, 128, 96)  # latent untuk resolusi 1024x768

    print(f"=== Uji Ekspor VAE Decoder (input shape: {tuple(dummy_latent.shape)}) ===")
    with torch.no_grad():
        t0 = time.time()
        ref_out = decoder(dummy_latent)
        pt_ms = (time.time() - t0) * 1000
    print(f"PyTorch CPU output shape: {tuple(ref_out.shape)} | latensi: {pt_ms:.1f} ms")

    # 1. Uji TorchScript trace
    ts_path = os.path.join(args.out_dir, "vae_decoder.pt")
    try:
        traced = torch.jit.trace(decoder, dummy_latent)
        traced.save(ts_path)
        ts_mb = os.path.getsize(ts_path) / (1024 ** 2)
        with torch.no_grad():
            t0 = time.time()
            ts_out = traced(dummy_latent)
            ts_ms = (time.time() - t0) * 1000
        diff = (ref_out - ts_out).abs().max().item()
        print(f"[OK] TorchScript : {ts_mb:.2f} MB | latensi CPU: {ts_ms:.1f} ms | max_diff: {diff:.6f}")
    except Exception as exc:
        print(f"[GAGAL] TorchScript: {exc}")

    # 2. Uji Ekspor ONNX
    onnx_path = os.path.join(args.out_dir, "vae_decoder.onnx")
    try:
        torch.onnx.export(
            decoder,
            dummy_latent,
            onnx_path,
            input_names=["latent"],
            output_names=["image"],
            opset_version=17,
            do_constant_folding=True,
        )
        onnx_mb = os.path.getsize(onnx_path) / (1024 ** 2)
        print(f"[OK] ONNX Export : {onnx_mb:.2f} MB -> {onnx_path}")
    except Exception as exc:
        print(f"[GAGAL] ONNX Export: {exc}")
        return

    # 3. Verifikasi ONNX Runtime jika terpasang
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        t0 = time.time()
        ort_out = sess.run(None, {"latent": dummy_latent.numpy()})[0]
        ort_ms = (time.time() - t0) * 1000
        diff = float(abs(ref_out.numpy() - ort_out).max())
        print(f"[OK] ONNXRuntime CPU : latensi {ort_ms:.1f} ms | max_diff: {diff:.6f}")
    except ImportError:
        print("Info: onnxruntime tidak terpasang (opsional: uv pip install onnxruntime).")
    except Exception as exc:
        print(f"[GAGAL] ONNXRuntime: {exc}")


if __name__ == "__main__":
    main()
