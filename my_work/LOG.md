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

  - Di Antigravity: pastikan sudah fork di GitHub -> ubah `origin` ke fork pribadi -> `git add` & `git commit` & `git push -u origin main`.
  - Di Kaggle: verifikasi nomor HP -> buat notebook/impor `mobile_vton_kaggle_hari1.ipynb` -> nyalakan GPU + Internet -> unduh bobot & siapkan VITON-HD -> jalankan Sel 1 s.d. Sel 7.
  - Paralel (non-coding): kumpulkan izin tertulis & foto flat-lay baju untuk studi domain lokal.