"""Rekap otomatis rubrik_penilaian.csv: rata-rata per kategori, grafik batang, dan kolase hasil."""

import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


def summarize_csv(csv_path: str, out_dir: str) -> None:
    df = pd.read_csv(csv_path)
    score_cols = ["skor_baju", "skor_orang", "skor_artefak"]
    for col in score_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid = df.dropna(subset=score_cols, how="all")
    if valid.empty:
        print("Belum ada skor terisi di rubrik_penilaian.csv. Isi kolom skor_baju, skor_orang, skor_artefak dulu ya!")
        return

    os.makedirs(out_dir, exist_ok=True)

    summary = valid.groupby("kategori")[score_cols].agg(["count", "mean", "min", "max"])
    print("\n=== RINGKASAN SKOR PER KATEGORI ===")
    print(summary.round(2).to_string())

    if "label_gagal" in valid.columns and valid["label_gagal"].notna().any():
        print("\n=== DISTRIBUSI LABEL PENYEBAB GAGAL (P/M/I/O) ===")
        print(valid["label_gagal"].value_counts().to_string())

    # Simpan ringkasan CSV
    mean_df = valid.groupby("kategori")[score_cols].mean().round(2)
    mean_csv = os.path.join(out_dir, "ringkasan_skor_kategori.csv")
    mean_df.to_csv(mean_csv)
    print(f"\nTabel ringkasan disimpan ke: {mean_csv}")

    # Buat grafik batang untuk laporan / presentasi
    ax = mean_df.plot(kind="bar", figsize=(10, 5), ylim=(0, 5.5), rot=25)
    ax.set_title("Evaluasi Kualitatif Mobile-VTON pada Studi Pakaian Indonesia (Skala 1-5)")
    ax.set_ylabel("Rata-rata Skor")
    ax.set_xlabel("Kategori Uji")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    chart_path = os.path.join(out_dir, "grafik_skor_studi.png")
    plt.savefig(chart_path, dpi=200)
    plt.close()
    print(f"Grafik disimpan ke: {chart_path}")


def make_collage(study_dataset_dir: str, pred_dir: str, out_path: str) -> None:
    """Buat kolase perbandingan: Orang Asli | Baju Asli | Hasil Try-On."""
    if not os.path.isdir(pred_dir):
        print(f"Folder hasil prediksi '{pred_dir}' belum ada, melewati pembuatan kolase.")
        return

    img_dir = os.path.join(study_dataset_dir, "test", "image")
    cloth_dir = os.path.join(study_dataset_dir, "test", "cloth")
    pairs_file = os.path.join(study_dataset_dir, "test_pairs.txt")
    if not os.path.exists(pairs_file):
        return

    rows = []
    with open(pairs_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                p_name, c_name = parts
                out_name = f"{p_name[:-4]}_{c_name}"
                pred_path = os.path.join(pred_dir, out_name)
                if os.path.exists(pred_path):
                    rows.append((
                        os.path.join(img_dir, p_name),
                        os.path.join(cloth_dir, c_name),
                        pred_path,
                        f"{p_name[:-4]} x {c_name[:-4]}",
                    ))

    if not rows:
        print("Belum ada pasangan gambar hasil yang cocok untuk kolase.")
        return

    thumb_w, thumb_h = 256, 341
    cols = 3
    canvas = Image.new("RGB", (cols * thumb_w, len(rows) * thumb_h), (255, 255, 255))
    for r_idx, (p_path, c_path, o_path, _) in enumerate(rows):
        for c_idx, fp in enumerate((p_path, c_path, o_path)):
            im = Image.open(fp).convert("RGB").resize((thumb_w, thumb_h), Image.BICUBIC)
            canvas.paste(im, (c_idx * thumb_w, r_idx * thumb_h))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, quality=92)
    print(f"Kolase {len(rows)} baris disimpan ke: {out_path}")


def main():
    parser = argparse.ArgumentParser("Analisis hasil studi domain lokal")
    parser.add_argument("--csv", type=str, default="my_work/study/rubrik_penilaian.csv")
    parser.add_argument("--study_dataset", type=str, default="my_work/study/study_dataset")
    parser.add_argument("--pred_dir", type=str, default="my_work/results_small/study_indonesia")
    parser.add_argument("--out_dir", type=str, default="my_work/results_small")
    args = parser.parse_args()

    summarize_csv(args.csv, args.out_dir)
    make_collage(args.study_dataset, args.pred_dir, os.path.join(args.out_dir, "kolase_studi_indonesia.jpg"))


if __name__ == "__main__":
    main()
