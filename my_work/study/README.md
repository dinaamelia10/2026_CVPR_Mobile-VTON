# Studi Domain Lokal: Ketahanan Mobile-VTON pada Pakaian Indonesia

## Pertanyaan Studi
Seberapa tahan model virtual try-on ringan **Mobile-VTON** (dilatih dari nol pada dataset fesyen Barat/standar) terhadap pakaian dan pengguna di luar distribusi dataset aslinya (pakaian Indonesia)?

> Catatan penting: Ini adalah **studi kecil eksploratif** sebagai tugas mata kuliah Visi Komputer, bukan benchmark skala besar. Metode inti milik Wan et al. (CVPR 2026); kontribusi proyek ini adalah evaluasi domain lokal dan pipeline deployment.

## Kategori Uji
| Kode | Kategori | Tujuan Pengujian |
|---|---|---|
| `Kontrol` | Sampel VITON-HD / DressCode | Pembanding baseline pada pipeline yang sama |
| `A` | Batik | Ketahanan model terhadap motif halus & kompleks |
| `B` | Kemeja / kaos pria | Pergeseran gender dan bentuk tubuh |
| `C` | Pengguna berhijab | Ketahanan area kepala-leher & cakupan data |
| `D` | Kaos bertulisan (logo/teks) | Sanity check keterbatasan yang diakui paper |
| `E` (opsional) | Baju panjang (gamis/kebaya) | Eksplorasi di luar cakupan atasan (`upper_body`) |

Target sampel awal: 3-5 orang x 5-8 baju per kategori (jika waktu terbatas, kurangi jumlah sampel, pertahankan kategorinya).

## Standar Pengambilan Foto (Pengendalian Pengacau)
1. **Foto orang (`image/`):** berdiri tegak menghadap depan, pencahayaan rata, latar polos, rasio potret 3:4 (target resolusi `1024` tinggi x `768` lebar).
2. **Foto baju (`cloth/`):** flat-lay (dibentangkan rata), latar putih/polos bersih, bingkai seragam.
3. **Deskripsi teks (`image_descriptions.txt`):** bahasa Inggris singkat mengikuti format dataset VITON-HD (`nama_file_baju.jpg: <deskripsi>`).

## Rubrik Penilaian (Skala 1-5, oleh 2-3 Penilai Independen)
- **Kesetiaan baju (`skor_baju`):** `1` = warna/pola/bentuk salah total; `3` = warna benar tapi pola kabur atau lengan salah; `5` = hampir identik dengan foto baju.
- **Keutuhan orang (`skor_orang`):** `1` = wajah/pose/latar rusak; `3` = perubahan kecil (kulit/tangan); `5` = tidak berubah di luar area baju.
- **Artefak (`skor_artefak`):** `1` = parah (ghosting, blur luas); `3` = artefak lokal; `5` = bersih.
- **Label penyebab gagal (`label_gagal`):**
  - `P` = pra-proses / mask / densepose
  - `M` = model (motif, teks, bentuk tubuh)
  - `I` = kualitas input foto
  - `O` = lainnya

## Etika dan Privasi
- Gunakan foto diri sendiri atau partisipan yang memberi **izin tertulis** (chat/formulir) untuk dua hal terpisah: (1) penggunaan dalam studi, dan (2) publikasi (LinkedIn/portofolio).
- Secara default, **buramkan wajah** orang lain saat publikasi kecuali ada izin publikasi eksplisit.
- Jangan menggunakan foto anak di bawah 18 tahun.
- Kategori pengguna berhijab dibingkai secara netral sebagai evaluasi cakupan distribusi data latih.
