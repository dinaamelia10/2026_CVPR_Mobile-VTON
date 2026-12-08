"""Demo Web Interaktif Mobile-VTON (mendukung Webcam & Upload Gambar via Gradio)."""

import argparse
import json
import os
import sys
import time

import gradio as gr
from PIL import Image, ImageOps
import torch
from torchvision import transforms

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders import AutoencoderKL
from transformers import AutoImageProcessor, AutoModel, CLIPTextModelWithProjection, CLIPTokenizer

from Mobile_VTON.models.autoencoders.vae import Decoder
from Mobile_VTON.models.unets.unet_2d_condition_garment import UNet2DConditionModel as Unet_Garment
from Mobile_VTON.models.unets.unet_2d_condition_tryon import UNet2DConditionModel as Unet_Tryon
from Mobile_VTON.pipelines.tryon_pipeline_full_cat import (
    T2IMobilePipelineV1_3_NotLoadingT5_Decoder as TryonPipeline,
)
from Mobile_VTON.utils.misc import get_real_path
from my_work.scripts.linkedin_video import create_linkedin_video

NEG_PROMPT = (
    "deformed, distorted, disfigured, poorly drawn, bad anatomy, wrong anatomy, extra limb, "
    "missing limb, floating limbs, mutated hands and fingers, disconnected limbs, mutation, "
    "mutated, ugly, disgusting, blurry, amputation, NSFW"
)

TARGET_W, TARGET_H = 768, 1024


def load_pipeline(ckpt_path: str, dtype_name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dtype_name == "fp16" and device.type == "cuda":
        weight_dtype = torch.float16
    elif dtype_name == "bf16" and device.type == "cuda":
        weight_dtype = torch.bfloat16
    else:
        weight_dtype = torch.float32

    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
    tokenizer_one = CLIPTokenizer.from_pretrained(ckpt_path, subfolder="tokenizer")
    tokenizer_two = CLIPTokenizer.from_pretrained(ckpt_path, subfolder="tokenizer_2")
    text_encoder_one = CLIPTextModelWithProjection.from_pretrained(ckpt_path, subfolder="text_encoder")
    text_encoder_two = CLIPTextModelWithProjection.from_pretrained(ckpt_path, subfolder="text_encoder_2")
    vae = AutoencoderKL.from_pretrained(ckpt_path, subfolder="vae")

    vd_cfg = get_real_path(os.path.join(ckpt_path, "vae_decoder", "decoder.json"))
    vd_ckpt = get_real_path(os.path.join(ckpt_path, "vae_decoder", "decoder.pt"))
    with open(vd_cfg, "r") as f:
        vd_cfg_json = json.load(f)
    vae_decoder = Decoder(**vd_cfg_json)
    vae_decoder.load_state_dict(torch.load(vd_ckpt, map_location="cpu"), strict=True)

    image_processor = AutoImageProcessor.from_pretrained(os.path.join(ckpt_path, "image_encoder"))
    image_encoder = AutoModel.from_pretrained(ckpt_path, subfolder="image_encoder")
    denoiser = Unet_Tryon.from_pretrained(ckpt_path, subfolder="denoiser")
    denoiser_garment = Unet_Garment.from_pretrained(ckpt_path, subfolder="denoiser_garment")

    vae.to(device, dtype=weight_dtype)
    vae_decoder.to(device, dtype=torch.float32)
    text_encoder_one.to(device, dtype=weight_dtype)
    text_encoder_two.to(device, dtype=weight_dtype)
    denoiser.to(device, dtype=weight_dtype)
    denoiser_garment.to(device, dtype=weight_dtype)
    image_encoder.to(device, dtype=weight_dtype)

    for m in [vae, vae_decoder, text_encoder_one, text_encoder_two, denoiser, denoiser_garment, image_encoder]:
        m.eval().requires_grad_(False)

    pipe = TryonPipeline(
        vae=vae,
        vae_decoder=vae_decoder,
        scheduler=scheduler,
        tokenizer=tokenizer_one,
        tokenizer_2=tokenizer_two,
        text_encoder=text_encoder_one,
        text_encoder_2=text_encoder_two,
        image_encoder=image_encoder,
        denoiser=denoiser,
        denoiser_garment=denoiser_garment,
    )
    return pipe, image_processor, device, weight_dtype


def load_study_presets(study_dir: str):
    """Muat contoh foto & baju studi Indonesia sebagai preset tombol cepat."""
    presets = []
    cloth_dir = os.path.join(study_dir, "test", "cloth")
    desc_file = os.path.join(study_dir, "test", "image_descriptions.txt")
    descs = {}
    if os.path.exists(desc_file):
        with open(desc_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(": ", 1)
                if len(parts) == 2:
                    descs[parts[0]] = parts[1]
    if os.path.isdir(cloth_dir):
        for fname in sorted(os.listdir(cloth_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                presets.append((os.path.join(cloth_dir, fname), descs.get(fname, "an upper-body garment")))
    return presets


def main():
    parser = argparse.ArgumentParser("Demo Web Gradio + Webcam Mobile-VTON")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--study_dir", type=str, default="my_work/study/study_dataset")
    parser.add_argument("--share", action="store_true", help="Aktifkan link publik *.gradio.live (untuk Kaggle)")
    parser.add_argument(
        "--video_output", type=str, default="my_work/results_small/linkedin_demo.mp4",
        help="Lokasi MP4 4:5 yang dibuat automaticamente dopo try-on.",
    )
    args = parser.parse_args()

    print("Memuat model Mobile-VTON...")
    pipe, image_processor, device, weight_dtype = load_pipeline(args.checkpoint_path, args.mixed_precision)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    print("Model siap di device:", device, "| dtype:", weight_dtype)

    def run_tryon(person_img, cloth_img, cloth_desc, steps, guidance, seed):
        if person_img is None or cloth_img is None:
            return None, "Harap masukkan foto orang (webcam/upload) dan foto baju terlebih dahulu.", None

        t0 = time.time()
        person_fit = ImageOps.fit(person_img.convert("RGB"), (TARGET_W, TARGET_H), method=Image.BICUBIC)
        cloth_pad = ImageOps.pad(cloth_img.convert("RGB"), (TARGET_W, TARGET_H), method=Image.BICUBIC, color=(255, 255, 255))

        ip_img = image_processor(images=cloth_pad, return_tensors="pt").pixel_values
        cloth_pure = tf(cloth_pad).unsqueeze(0)
        image_t = tf(person_fit).unsqueeze(0)

        desc = (cloth_desc or "an upper-body garment").strip()
        desc_words = desc.split()
        prompt_person = "Replace the upper body with " + (" ".join(desc_words[1:]) if len(desc_words) > 1 else desc)

        generator = torch.Generator(device=device).manual_seed(int(seed))
        autocast_ctx = (
            torch.autocast(device_type=device.type, dtype=weight_dtype)
            if device.type == "cuda" and weight_dtype != torch.float32
            else torch.no_grad()
        )

        with torch.no_grad(), autocast_ctx:
            prompt_embeds, neg_prompt_embeds, pooled_embeds, neg_pooled_embeds = pipe.encode_prompt(
                prompt=[prompt_person],
                prompt_2=[prompt_person],
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
                negative_prompt=[NEG_PROMPT],
                device=device,
            )
            prompt_embeds_c, neg_prompt_embeds_c, _, _ = pipe.encode_prompt(
                prompt=[desc],
                prompt_2=[desc],
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
                negative_prompt=[NEG_PROMPT],
                device=device,
            )
            out_img = pipe(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=neg_prompt_embeds,
                pooled_prompt_embeds=pooled_embeds,
                negative_pooled_prompt_embeds=neg_pooled_embeds,
                num_inference_steps=int(steps),
                generator=generator,
                height=TARGET_H,
                width=TARGET_W,
                guidance_scale=float(guidance),
                text_embeds_cloth=prompt_embeds_c,
                negative_text_embeds_cloth=neg_prompt_embeds_c,
                cloth=cloth_pure.to(device),
                image=(image_t.to(device) + 1.0) / 2.0,
                ip_adapter_image=ip_img.to(device),
                device=device,
            )[0][0]

        elapsed = time.time() - t0
        status = f"Selesai dalam {elapsed:.1f} detik ({device}, {args.mixed_precision})."
        try:
            video_path = create_linkedin_video(
                person_img, cloth_img, out_img, args.video_output, garment_description=desc
            )
            status += f" Video LinkedIn tersimpan: {video_path}"
        except Exception as exc:
            video_path = None
            status += f" Video belum berhasil dibuat: {exc}"
        return out_img, status, video_path

    presets = load_study_presets(args.study_dir)
    person_default = os.path.join(args.study_dir, "test", "image", "person_pria.jpg")

    with gr.Blocks(title="Mobile-VTON Demo (Studi Pakaian Indonesia)") as demo:
        gr.Markdown(
            "## Demo Virtual Try-On Mobile-VTON (Upload Gambar)\n"
            "Upload foto orang dan baju, lalu isi deskripsi sesuai baju yang diunggah "
            "(mis. *a dark green short-sleeve polo shirt*) sebelum klik **Coba Baju**. "
            "Deskripsi yang sama dipakai untuk proses try-on dan teks video MP4.\n"
            "*Aksen hijau adalah elemen desain, bukan anotasi ground truth.*"
        )
        with gr.Row():
            person_in = gr.Image(label="Foto Orang (Upload)", type="pil", sources=["upload"])
            cloth_in = gr.Image(label="Foto Baju (Flat-lay / Upload)", type="pil", sources=["upload"])
        with gr.Row():
            out_img = gr.Image(label="Hasil Virtual Try-On", type="pil")
            video_out = gr.Video(label="Video LinkedIn MP4 (4:5)", format="mp4")

        desc_in = gr.Textbox(
            label="Deskripsi Baju (Inggris; samakan dengan baju yang diunggah)",
            value="",
            placeholder="a dark green short-sleeve polo shirt",
        )
        with gr.Row():
            steps_in = gr.Slider(10, 40, value=28, step=1, label="Inference Steps")
            guidance_in = gr.Slider(1.0, 5.0, value=2.5, step=0.1, label="Guidance Scale")
            seed_in = gr.Number(value=42, label="Seed", precision=0)

        run_btn = gr.Button("Coba Baju & Buat Video LinkedIn", variant="primary")
        status_out = gr.Textbox(label="Status & Waktu Proses", interactive=False)

        if presets:
            ex_rows = [
                [person_default if os.path.exists(person_default) else None, c_path, c_desc]
                for c_path, c_desc in presets
            ]
            gr.Examples(
                examples=ex_rows,
                inputs=[person_in, cloth_in, desc_in],
                label="Preset Baju Studi Indonesia (Klik untuk langsung mengisi)",
            )

        run_btn.click(
            fn=run_tryon,
            inputs=[person_in, cloth_in, desc_in, steps_in, guidance_in, seed_in],
            outputs=[out_img, status_out, video_out],
        )

    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
