# Eksperimen & Studi Domain Lokal: Mobile-VTON (CVPR 2026)

Folder `my_work/` berisi pekerjaan proyek mata kuliah Visi Komputer sekaligus portofolio eksperimen berbasis paper **Mobile-VTON: High-Fidelity On-Device Virtual Try-On** ([Wan et al., CVPR 2026](https://arxiv.org/abs/2603.00947)).

> **Kredit & Lisensi:** Metode, arsitektur, dan bobot model sepenuhnya milik penulis asli ([`tmllab/2026_CVPR_Mobile-VTON`](https://github.com/tmllab/2026_CVPR_Mobile-VTON)). Karya turunan di folder ini mengikuti lisensi **CC BY-NC-SA 4.0** (non-komersial).

---

## Kontribusi Proyek Ini
1. **Reproduksi & Penyesuaian Environment Kaggle (Python 3.10 + `uv`):**
   - Menyesuaikan pipeline inferensi agar berjalan di GPU T4 Kaggle (`--mixed_precision fp16`, single-process `python inference.py`, serta tambahan argumen `--max_batches` di [`inference.py`](../inference.py)).
   - Mengatasi konflik runtime Python 3.13 / `diffusers 0.42.0` di Kaggle lewat [`scripts/install_kaggle.sh`](scripts/install_kaggle.sh) (`torch==2.1.2+cu118`, `diffusers==0.32.2`, `transformers==4.42.0`).
2. **Studi Ketahanan Domain Pakaian Indonesia (`study/`):**
   - Menguji ketahanan model try-on ringan (yang dilatih pada dataset fesyen standar) terhadap kategori lokal: **Batik** (Parang & Mega Mendung), **Polo Pria**, **Pengguna Berhijab**, **Kaos Bertulisan** (*sanity check* keterbatasan paper), dan **Tunik Panjang**.
   - Penilaian terstruktur menggunakan rubrik skala `1-5` (*Kesetiaan Baju*, *Keutuhan Orang*, *Artefak*) + label penyebab gagal (`P`/`M`/`I`/`O`) di [`study/rubrik_penilaian.csv`](study/rubrik_penilaian.csv).
   - *Catatan metodologi:* Sampel 8 foto uji pada studi kecil ini menggunakan gambar sintetis (AI-generated) untuk menjaga privasi dan mengisolasi faktor pose/latar.
3. **Demo Web Interaktif (Webcam) & Uji Ekspor ONNX:**
   - [`scripts/demo_gradio.py`](scripts/demo_gradio.py): antarmuka web Gradio yang mendukung input **Webcam** dan preset pakaian Indonesia.
   - [`scripts/export_onnx_check.py`](scripts/export_onnx_check.py): uji ekspor komponen ringan (`vae_decoder`) ke TorchScript & ONNX.

---

## Ringkasan Hasil Eksperimen

### 1. Reproduksi & Profiling di Kaggle (Tesla T4, `1024x768`, `fp16`)
| Metrik | Hasil |
|---|---|
| Run awal (8 gambar VITON-HD `paired`) | `268.9 detik` total (termasuk load model) |
| Evaluasi subset 50 gambar (`paired`) | SSIM: `[ISI]` · LPIPS: `[ISI]` · FID: `[ISI]` |
| Total parameter / ukuran model | `[ISI dari Sel 3]` |
| Ekspor `vae_decoder` (ONNX / TorchScript) | `[ISI dari export_onnx_check.py]` |

### 2. Ringkasan Studi Pakaian Indonesia (15 Kombinasi: 3 Orang x 5 Baju)
*(Diisi otomatis setelah menjalankan `python my_work/scripts/analyze_study.py`)*
- Grafik skor & kolase perbandingan tersimpan di `results_small/`.

---

## Struktur `my_work/`
- `scripts/install_kaggle.sh` — setup Python 3.10 + dependensi inferensi di Kaggle.
- `scripts/check_env.py` — verifikasi GPU dan import modul `Mobile_VTON`.
- `scripts/prepare_study_data.py` — konversi foto studi ke `768x1024` RGB `.jpg` & generate `test_pairs.txt`.
- `scripts/eval_metrics.py` — hitung parameter/ukuran komponen + SSIM, LPIPS, FID.
- `scripts/analyze_study.py` — rekap skor rubrik, grafik batang, dan kolase hasil.
- `scripts/demo_gradio.py` — demo web interaktif dengan input Webcam.
- `scripts/export_onnx_check.py` — uji ekspor TorchScript & ONNX untuk `vae_decoder`.
- `notebooks/` — notebook Kaggle Hari 1 & Hari 2.
- `study/` — dataset studi, rubrik penilaian, dan catatan etika.
- `LOG.md` — catatan eksperimen harian.
