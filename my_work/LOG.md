# LOG Proyek Mobile-VTON

## Hari 0 - 5 Desember 2026
- Tujuan hari ini: setup repo, struktur folder, akun Kaggle, mulai kumpulkan bahan studi
- Perintah yang dijalankan:
  - `git clone` repo & pembuatan struktur folder `my_work/{scripts,notebooks,study,results_small}`
  - Commit awal `f4d6206` (`.gitignore` + `my_work/LOG.md`)
  - Perbaikan typo URL `upstream` (`git remote set-url upstream https://github.com/tmllab/2026_CVPR_Mobile-VTON.git`)
  - Penyiapan file kerja Hari 0-1 di Antigravity:
    - `.gitignore` diperbarui (tambah `checkpoint/`, `output/`, `*.pt`, `__pycache__/`, `.ipynb_checkpoints/`)
    - `my_work/scripts/install_kaggle.sh`
    - `my_work/scripts/check_env.py`
    - `my_work/study/README.md`, `my_work/study/rubrik_penilaian.csv`, `my_work/study/izin_dan_daftar_foto.md`
    - `my_work/notebooks/mobile_vton_kaggle_hari1.ipynb`
    - `my_work/HANDOFF_PROYEK.md`
- Temuan penting saat pengecekan lokal:
  - `git remote -v` menunjukkan `origin` masih mengarah ke `https://github.com/tmllab/2026_CVPR_Mobile-VTON.git` (repo resmi), bukan ke fork pribadi pengguna. Wajib ubah `origin` ke fork GitHub pribadi sebelum `git push`.
  - File ` environment.yaml` dari repo resmi memang memiliki spasi di awal nama file.
  - Template notebook sebelumnya memakai `python Mobile_VTON_repo/inference.py`; di repo aktual perintah yang benar dari root repo adalah `python inference.py`, dan `test_pairs.txt` dibaca dari `--data_dir/test_pairs.txt` (sementara `image/`, `cloth/`, `image_descriptions.txt` dibaca dari `--data_dir/test/`).
- Hasil / error (tempel lengkap):
  - Setup lokal Antigravity selesai tanpa error. Belum ada eksekusi GPU Kaggle.
- Angka penting (waktu/gambar, VRAM, metrik):
  - Belum diukur (menunggu run Kaggle Hari 1).
- Keputusan / langkah berikutnya:
  - Di Antigravity: pastikan sudah fork di GitHub -> ubah `origin` ke fork pribadi -> `git add` & `git commit` & `git push -u origin main`.
  - Di Kaggle: verifikasi nomor HP -> buat notebook/impor `mobile_vton_kaggle_hari1.ipynb` -> nyalakan GPU + Internet -> unduh bobot & siapkan VITON-HD -> jalankan Sel 1 s.d. Sel 7.
  - Paralel (non-coding): kumpulkan izin tertulis & foto flat-lay baju untuk studi domain lokal.

## Hari 1 - 6 Desember 2026 (Diagnosa Run Kaggle Pertama)
- Tujuan hari ini: debug environment Kaggle & hasilkan 5-8 gambar pertama VITON-HD.
- Temuan dari notebook Kaggle (`ini_viskom.ipynb`):
  - Kaggle memakai Python 3.13.16, PyTorch 2.11.0+cu130, `diffusers 0.42.0`, GPU Tesla T4 x2 (14.56 GB VRAM/GPU).
  - `pip install` pada Python 3.13 gagal build `tokenizers` -> `diffusers 0.42.0` tetap aktif -> `inference.py` crash dengan `ImportError: cannot import name 'MultiControlNetModel' from 'diffusers.pipelines.controlnet'`, sehingga Sel 6 keluar 0 gambar.
  - Solusi yang sudah terverifikasi di Kaggle via `uv`: buat venv Python 3.10.22 (`/kaggle/working/.venv_mobile_vton`), install `torch==2.0.1+cu118`, `torchvision==0.15.2+cu118`, `numpy==1.26.4`, `diffusers==0.32.2`, `transformers==4.42.0`, `accelerate==1.12.0`, `peft==0.9.0`, plus patch `torchao_quantizer.py` (`torch.float8_e4m3fn` dihapus di cabang else < 2.5).
  - Satu-satunya package yang tersisa kurang saat tes `import inference` di `.venv_mobile_vton` adalah `matplotlib` (di-import oleh `Mobile_VTON/utils/misc.py:16`), dan Sel 6 sebelumnya masih memanggil `!python inference.py` (Python 3.13 sistem) alih-alih `.venv_mobile_vton/bin/python`.
  - Dataset VITON-HD (`2032` pasang) dan checkpoint (`FlashStight/Mobile-VTON`) sudah terdeteksi `[OK]`.
- Perbaikan di repo (`my_work/scripts/install_kaggle.sh` & `my_work/notebooks/mobile_vton_kaggle_hari1.ipynb`):
  - Diperbarui agar otomatis setup `.venv_mobile_vton` (Python 3.10 via `uv`), install `matplotlib` + paket inferensi, patch `torchao_quantizer.py`, dan jalankan `inference.py` memakai `/kaggle/working/.venv_mobile_vton/bin/python`.
- Keputusan / langkah berikutnya:
  - Install `matplotlib` di `.venv_mobile_vton` dan jalankan `inference.py` dengan `/kaggle/working/.venv_mobile_vton/bin/python`, lalu catat waktu & VRAM aktual.

## Hari 1 (Run Sukses) - 6 Desember 2026
- Tujuan: menjalankan inferensi pertama Mobile-VTON di Kaggle dengan `.venv_mobile_vton` (Python 3.10).
- Perintah yang dijalankan:
  - Upgrade venv ke `torch==2.1.2+cu118` + `torchvision==0.16.2+cu118` + `matplotlib==3.10.9` + `diffusers==0.32.2` + `transformers==4.42.0` + patch `torchao_quantizer.py`.
  - `/kaggle/working/.venv_mobile_vton/bin/python inference.py --data_dir /kaggle/working/VITON-HD --output_dir /kaggle/working/output/VITON/paired_hari1 --order paired --height 1024 --width 768 --test_batch_size 2 --num_inference_steps 28 --guidance_scale 2.5 --mixed_precision fp16 --checkpoint_path /kaggle/working/Mobile-VTON-ckpt/checkpoint`
- Hasil:
  - Exit code `0`, `Done. Saved to: /kaggle/working/output/VITON/paired_hari1`.
  - **Jumlah gambar dihasilkan:** `8` gambar (4 batch x `test_batch_size=2`).
  - Catatan warning: beberapa caption VITON-HD > 77 token otomatis terpotong oleh CLIP (`94 > 77`).
- Angka penting:
  - **GPU:** Tesla T4 (`15360 MiB`)
  - **Total waktu inferensi (termasuk load model):** `268.9 detik`
- Keputusan / langkah berikutnya (Sprint 3 Hari Terakhir):
  - Kompresi sisa rencana: (1) Evaluasi metrik subset + profiling ukuran parameter model di Kaggle, (2) Jalankan 15 kombinasi studi pakaian Indonesia + kontrol + penilaian rubrik, (3) Uji ekspor ONNX/TorchScript komponen ringan + rapikan laporan mata kuliah.

  - Di Antigravity: pastikan sudah fork di GitHub -> ubah `origin` ke fork pribadi -> `git add` & `git commit` & `git push -u origin main`.
  - Di Kaggle: verifikasi nomor HP -> buat notebook/impor `mobile_vton_kaggle_hari1.ipynb` -> nyalakan GPU + Internet -> unduh bobot & siapkan VITON-HD -> jalankan Sel 1 s.d. Sel 7.
  - Paralel (non-coding): kumpulkan izin tertulis & foto flat-lay baju untuk studi domain lokal.