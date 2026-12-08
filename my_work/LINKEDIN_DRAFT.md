# Draf Postingan LinkedIn — Mobile-VTON + Studi Pakaian Indonesia

> **Panduan sebelum posting:**
> - Isi bagian `[...]` dengan angka nyata dari hasil run Kaggle #2 dan hasil `analyze_study.py`.
> - Lampirkan **3–5 slide gambar / video singkat** (misal: kolase hasil Batik/Hijab/Kaos Teks + grafik skor + cuplikan demo Webcam Gradio).
> - Pastikan wajah di gambar tetap etis (pada proyek ini memakai gambar sintetis AI-generated — dan itu disebutkan secara jujur di postingan!).

---

## Draf Postingan (Bahasa Indonesia — Santai & Teknis)

Sebagai proyek mata kuliah Visi Komputer, saya mencoba mengeksplorasi paper CVPR 2026: **Mobile-VTON: High-Fidelity On-Device Virtual Try-On** (Wan et al., 2026) — sebuah model virtual try-on berbasis diffusion yang dirancang cukup ringan untuk berjalan di perangkat mobile (di paper aslinya dijalankan INT8 di flagship Snapdragon dalam ~80 detik/gambar, bukan real-time).

Karena repo resminya baru menyediakan skrip inferensi PyTorch, saya fokus mengerjakan dua hal:
1. **Reproduksi & Adaptasi Pipeline** di GPU gratis Kaggle (Tesla T4, `fp16`), sekaligus membangun **demo web interaktif berbasis Gradio + Webcam** dan uji ekspor komponen `vae_decoder` ke **TorchScript / ONNX**.
2. **Studi Kecil Ketahanan Domain Lokal (Pakaian Indonesia):** seberapa tahan model yang dilatih pada dataset fesyen Barat/standar ini ketika diuji pada motif & gaya berpakaian di luar distribusinya?

**Apa yang saya uji (15 kombinasi: 3 subjek sintetis x 5 pakaian)?**
- **Batik Parang & Mega Mendung:** menguji ketahanan terhadap motif tradisional yang padat dan halus.
- **Polo Pria:** menguji pergeseran bentuk tubuh & pakaian pria.
- **Pengguna Berhijab:** menguji area kepala–leher dan cakupan distribusi data latih.
- **Kaos Bertulisan ("JAKARTA STUDIO 2026"):** *sanity check* keterbatasan yang diakui penulis di paper (sulit mereproduksi teks kecil/logo dengan tajam).
- **Tunik Panjang:** menguji batas cakupan pakaian di luar atasan standar.

**Hasil & Temuan Utama:**
- **Baseline Kaggle (Tesla T4, `1024x768`, `fp16`):** `[ISI WAKTU/GAMBAR]`, pada subset 50 gambar VITON-HD diperoleh SSIM `[ISI]`, LPIPS `[ISI]`, FID `[ISI]`.
- **Studi Pakaian Indonesia:**
  - [ISI 1–2 kalimat temuan nyata, misalnya: warna dan siluet baju batik/polo cukup terjaga dengan rata-rata skor baju `[X]/5`, namun ...]
  - [ISI temuan pada kaos bertulisan & pengguna berhijab / tunik serta penyebab utamanya]
- **Ekspor ONNX (`vae_decoder`):** `[ISI ukuran MB & latensi CPU dari export_onnx_check.py]`.

*(Catatan transparansi: ini adalah studi eksploratif skala kecil menggunakan input gambar uji sintetis AI-generated untuk mengisolasi pose dan menjaga privasi, bukan benchmark besar. Metode dan bobot model sepenuhnya karya Wan et al. CVPR 2026 dengan lisensi non-komersial CC BY-NC-SA 4.0).*

Kode eksperimen, skrip evaluasi, demo webcam Gradio, dan catatan log lengkapnya saya rapikan di folder `my_work/` pada fork GitHub saya:
https://github.com/dinaamelia10/2026_CVPR_Mobile-VTON/tree/main/my_work

Paper asli: https://arxiv.org/abs/2603.00947

#ComputerVision #VirtualTryOn #GenerativeAI #DiffusionModels #CVPR2026 #DeepLearning #MachineLearning #Portfolio
