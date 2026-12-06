# Handoff Proyek: Mobile-VTON On-Device + Studi Pakaian Indonesia (Proyek Mata Kuliah Visi Komputer & Portofolio)

> Dokumen handoff versi 5 (diperbarui Sabtu, 5 Desember 2026 — setelah penyiapan file kerja di Antigravity).
> Unggah file ini (`my_work/HANDOFF_PROYEK.md`) ke sesi AI/Claude berikutnya agar bisa langsung melanjutkan tanpa mengulang.

---

## 0. Status & Checklist Progres Terkini

**Sudah selesai dikerjakan (sampai 7 Des 2026):**
- [x] Setup repo fork (`dinaamelia10/2026_CVPR_Mobile-VTON`) & struktur `my_work/`.
- [x] **Run Hari 1 SUKSES di Kaggle:** 8 gambar try-on VITON-HD (`paired`, `1024x768`, `fp16`, Tesla T4) berhasil dibuat dalam `268.9 detik` (termasuk load model) memakai `.venv_mobile_vton` (Python 3.10 + `torch==2.1.2+cu118` + `diffusers==0.32.2` + patch `torchao_quantizer.py` + `matplotlib`).
- [x] Skrip bantuan di `my_work/scripts/`:
  - `install_kaggle.sh` (sinkron dengan `torch==2.1.2+cu118` yang terverifikasi jalan).
  - `check_env.py` (cek GPU & import modul).
  - `eval_metrics.py` (profil parameter/ukuran per komponen + SSIM, LPIPS, FID).
  - `prepare_study_data.py` (konversi foto studi ke `768x1024` RGB `.jpg` + auto-generate `test_pairs.txt` & `image_descriptions.txt`).
- [x] Template studi domain lokal di `my_work/study/` (`README.md`, `rubrik_penilaian.csv`, `izin_dan_daftar_foto.md`).

**Rencana Sprint 3 Hari Terakhir (7–9 Des 2026):**
- **Sisa Hari 1 (7 Des):**
  1. Siapkan 8 foto studi Indonesia (`3` orang di `my_work/study/raw_person/`, `5` baju di `my_work/study/raw_cloth/`), jalankan `prepare_study_data.py`, lalu `git push`.
  2. Di Kaggle: jalankan subset evaluasi VITON-HD (~50 gambar dengan menghapus/mengubah batas `if i >= 4` di `inference.py`) + `eval_metrics.py` untuk mendapat angka SSIM, LPIPS, FID, ukuran parameter model, dan waktu/gambar.
- **Hari 2 (8 Des):**
  1. Di Kaggle: `git pull` untuk menarik `my_work/study/study_dataset`, lalu jalankan inferensi pada 15 kombinasi pakaian Indonesia (`--order unpaired`) + sampel kontrol.
  2. Minta 2–3 penilai mengisi `rubrik_penilaian.csv` (skor 1–5 + label `P`/`M`/`I`/`O`).
  3. Uji ekspor komponen ringan (mis. `vae_decoder` / `denoiser_garment`) ke ONNX / TorchScript (catat ukuran atau error operasi yang tidak didukung sebagai temuan teknis).
- **Hari 3 (9 Des):**
  1. Simpan gambar hasil terbaik & contoh gagal ke `my_work/results_small/`, buat grid perbandingan & grafik ringkasan.
  2. Rapikan `LOG.md`, laporan mata kuliah, dan postingan LinkedIn (cantumkan kredit Wan et al. CVPR 2026 & lisensi CC BY-NC-SA 4.0).

**Temuan penting dari pemeriksaan repo lokal & run Kaggle pertama (6 Des 2026):**
1. **Runtime Kaggle terbaru memakai Python 3.13.16 + `diffusers 0.42.0`**, yang menghapus `MultiControlNetModel` dan gagal build `tokenizers` untuk `transformers==4.42.0`. Solusi terverifikasi: `uv` Python 3.10 (`/kaggle/working/.venv_mobile_vton`) + `torch==2.0.1+cu118` + `numpy==1.26.4` + `diffusers==0.32.2` + `transformers==4.42.0` + `matplotlib` + patch `torchao_quantizer.py`. Sudah diotomatiskan di `my_work/scripts/install_kaggle.sh` dan `my_work/notebooks/mobile_vton_kaggle_hari1.ipynb`.
2. **Fork GitHub pengguna:** `dinaamelia10` (sudah terlihat ter-clone di notebook Kaggle).
3. **`inference.py` ada di root repo** (`python inference.py`, bukan `Mobile_VTON_repo/inference.py`), dan pada Kaggle harus dipanggil lewat `/kaggle/working/.venv_mobile_vton/bin/python inference.py`.
4. **Lokasi `test_pairs.txt` terverifikasi di `inference.py:74`:** `inference.py` membaca `<data_dir>/test_pairs.txt`, sedangkan gambar dan deskripsi dibaca dari `<data_dir>/test/image/`, `<data_dir>/test/cloth/`, dan `<data_dir>/test/image_descriptions.txt`. Dataset VITON-HD pengguna di Kaggle (`dinaamel/viton-hd-mobile-vton`) terverifikasi memiliki 2032 pasang.
5. **File ` environment.yaml` memiliki spasi di awal nama file** (bawaan repo resmi; biarkan apa adanya agar tidak konflik dengan `upstream`).

**Belum dikerjakan (aksi pengguna berikutnya):**
- [ ] Pastikan sudah Fork repo di GitHub -> perbaiki `origin` -> `git add .`, `git commit`, `git push -u origin main`.
- [ ] Verifikasi nomor HP di Kaggle Settings.
- [ ] Buat notebook Kaggle baru, aktifkan GPU (T4 x2 / P100) + Internet (atau jalankan Sel 4 dulu di sesi CPU untuk download checkpoint Hugging Face 3.76 GB).
- [ ] Siapkan dataset VITON-HD test di Kaggle (`/kaggle/input/...`).
- [ ] Jalankan Hari 1 (`mobile_vton_kaggle_hari1.ipynb`) lalu catat waktu/gambar & VRAM puncak di `my_work/LOG.md`.
- [ ] Paralel (Hari 0-3): kumpulkan izin tertulis & foto flat-lay baju + foto orang 3:4.

**Info terkonfirmasi dari pemilik proyek:**
- **Laptop:** Tidak ada GPU Nvidia (hanya `Intel(R) UHD Graphics`, ~8 GB RAM sistem / 3,9 GB shared GPU memory) -> **100% mengandalkan Kaggle** untuk semua eksekusi GPU.

**Info dari pemilik proyek yang masih ditunggu:**
- Merek, chipset, RAM HP (menentukan target deployment: Android Snapdragon / iPhone / lainnya).
- Pengalaman PyTorch / Android / iOS development.
- Siapa saja yang bersedia difoto & menjadi penilai (2-3 orang).

---

## 1. Pembagian Tugas: Antigravity vs Kaggle

| Alat | Fungsi | Apa yang Dikerjakan di Sini |
|---|---|---|
| **Antigravity (di laptop)** | Editor kode + Git + dokumentasi (tanpa GPU) | Edit skrip di `my_work/`, tulis `LOG.md`, susun CSV/rubrik studi, kelola `git commit`/`push`/`pull`, dan pada Hari 2 edit `inference.py` (hapus `if i >= 4: break`). |
| **GitHub (fork publik)** | Jembatan antara Antigravity & Kaggle | Menyimpan kode terbaru kamu agar bisa di-`git clone` / `git pull` langsung dari notebook Kaggle tanpa token. |
| **Kaggle (di browser)** | Mesin eksekusi GPU gratis (~30 jam/minggu) | Install paket via `install_kaggle.sh`, download bobot Hugging Face, menyimpan dataset berat di `/kaggle/input`, menjalankan inferensi PyTorch + evaluasi SSIM/LPIPS/FID, menyimpan output gambar ke `/kaggle/working`. |

---

## 2. Fakta Teknis Terverifikasi dari Source Code (`inference.py`, `inference_dc.py`, ` environment.yaml`)

1. **`inference.py` & `inference_dc.py` TIDAK memakai `image-densepose` atau `agnostic-mask`** pada saat inferensi — input yang dibaca hanyalah `test_pairs.txt`, `test/image/`, `test/cloth/`, dan `test/image_descriptions.txt` (diindeks berdasarkan nama file baju). Jadi `detectron2`/`DensePose` tidak perlu di-install untuk inferensi dasar.
2. **Hardcode `if i >= 4: break`** ada di `inference.py:261` dan `inference_dc.py:264`.
   - Hari 1: dibiarkan saja (dengan `test_batch_size 2` akan menghasilkan maksimal 8 gambar — cukup untuk sanity check).
   - Hari 2: **wajib dihapus/diubah** di fork sebelum menjalankan evaluasi test set penuh.
3. **Jalankan langsung dengan `python inference.py`** (bukan `accelerate launch --num_processes 4`), karena Kaggle hanya menyediakan 1 P100 atau 2 T4.
4. **Gunakan `--mixed_precision fp16`** di Kaggle (T4/P100 tidak punya tensor core `bf16`; fallback ke `no` jika muncul error).
5. **Struktur `--checkpoint_path`** harus berisi: `tokenizer/`, `tokenizer_2/`, `text_encoder/`, `text_encoder_2/`, `vae/`, `vae_decoder/` (`decoder.json` + `decoder.pt`), `image_encoder/`, `denoiser/`, `denoiser_garment/`. Bobot resmi ada di `https://huggingface.co/FlashStight/Mobile-VTON` (3.76 GB). Jangan ikuti contoh generik `DiffusionPipeline` di halaman model card Hugging Face.
6. **Trik studi domain lokal:** pakai `--person_image_name <nama_file>` + `--order unpaired` + file pairs custom untuk menguji 1 orang terhadap banyak baju sekaligus.
7. **DressCode & Kategori E (gamis/kebaya):** `inference_dc.py` hardcode `category="upper_body"`; jika ingin mencoba `dresses`, perlu sedikit edit argumen CLI di `inference_dc.py`.

---

## 3. Ringkasan Rencana 7 Hari & Target Penilaian Mata Kuliah

- **Hari 0 (sekarang - finalisasi):** Push repo ke fork pribadi, verifikasi HP Kaggle, mulai izin & foto baju.
- **Hari 1:** Jalankan inferensi pertama (`paired`, 5-8 sampel) di Kaggle, catat waktu/gambar & VRAM puncak di `LOG.md`.
- **Hari 2:** Hapus `if i >= 4: break`, jalankan test set lebih besar (`paired` & `unpaired`), ukur metrik (SSIM, LPIPS, FID) dan jumlah parameter/ukuran bobot per komponen.
- **Hari 3 (Titik Keputusan):** Uji foto sendiri (rasio 3:4, 1024x768) + kontrol + Kategori D (kaos bertulisan). Jika hasil layak -> lanjut penuh (studi domain A-C + eksplorasi ekspor HP). Jika belum layak -> fokus perbaiki input/pra-proses & selesaikan studi dari data yang ada.
- **Hari 4-5:** Batch studi kategori A (batik), B (pria), C (berhijab) + penilaian rubrik oleh 2-3 penilai + uji ekspor komponen (Qualcomm AI Hub / CoreML / ONNX/ExecuTorch).
- **Hari 6-7:** Demo aplikasi/hasil on-device (jika ekspor berhasil) atau analisis kegagalan ekspor yang terukur, rapikan repo (`my_work/`), susun laporan/presentasi mata kuliah & postingan LinkedIn (ingat lisensi **CC BY-NC-SA 4.0**, kredit ke Wan et al. CVPR 2026, jangan klaim real-time, jaga etika privasi wajah).

---

## 4. Instruksi untuk Claude / AI Lanjutan

- Bahasa: Indonesia, santai, jelas, step-by-step.
- Jangan mengarang isi file atau argumen CLI di luar yang sudah diverifikasi di repo.
- Saat pengguna menemui error di Kaggle, minta pengguna menempelkan log error lengkap dan sesuaikan dengan `inference.py` / `my_work/scripts/install_kaggle.sh`.
- Pertahankan titik keputusan Hari 3 dan integritas studi domain (kontrol, rubrik 1-5, label penyebab gagal `P`/`M`/`I`/`O`, klaim jujur sesuai lisensi CC BY-NC-SA 4.0).
