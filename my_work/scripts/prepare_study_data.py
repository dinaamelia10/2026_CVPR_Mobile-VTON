"""Siapkan dataset studi domain Indonesia format VITON-HD (768x1024 RGB .jpg)."""

import argparse
import itertools
import os
from PIL import Image, ImageOps

TARGET_SIZE = (768, 1024)  # (width, height)
VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

DEFAULT_DESCRIPTIONS = {
    "batik_01": "a short-sleeve brown and cream traditional Indonesian batik button-up shirt",
    "batik_02": "a long-sleeve navy blue and gold traditional batik blouse",
    "pria_01": "a short-sleeve dark green cotton polo shirt",
    "teks_01": "a white short-sleeve t-shirt with bold black text reading JAKARTA STUDIO 2026 on the chest",
    "tunik_01": "a long-sleeve sage green modest tunic top",
}


def convert_and_resize(src_path: str, dst_path: str, mode: str) -> None:
    """Konversi gambar ke RGB .jpg ukuran tepat 768x1024."""
    img = Image.open(src_path)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[3])
        img = bg.convert("RGB")
    else:
        img = img.convert("RGB")

    if mode == "cloth":
        # Pertahankan seluruh baju utuh di atas latar putih (tanpa memotong lengan/ujung baju)
        out = ImageOps.pad(img, TARGET_SIZE, method=Image.BICUBIC, color=(255, 255, 255))
    else:
        # Untuk foto orang: center-crop mengikuti rasio 3:4
        out = ImageOps.fit(img, TARGET_SIZE, method=Image.BICUBIC)

    out.save(dst_path, format="JPEG", quality=95)


def main():
    parser = argparse.ArgumentParser("Siapkan dataset studi lokal untuk Mobile-VTON")
    parser.add_argument("--raw_person_dir", type=str, default="my_work/study/raw_person")
    parser.add_argument("--raw_cloth_dir", type=str, default="my_work/study/raw_cloth")
    parser.add_argument("--out_dir", type=str, default="my_work/study/study_dataset")
    args = parser.parse_args()

    os.makedirs(args.raw_person_dir, exist_ok=True)
    os.makedirs(args.raw_cloth_dir, exist_ok=True)

    person_files = sorted(
        f for f in os.listdir(args.raw_person_dir) if f.lower().endswith(VALID_EXTS)
    )
    cloth_files = sorted(
        f for f in os.listdir(args.raw_cloth_dir) if f.lower().endswith(VALID_EXTS)
    )

    if not person_files or not cloth_files:
        print(
            f"Folder kosong! Taruh foto orang di '{args.raw_person_dir}' "
            f"({len(person_files)} file) dan foto baju di '{args.raw_cloth_dir}' "
            f"({len(cloth_files)} file)."
        )
        return

    test_dir = os.path.join(args.out_dir, "test")
    img_out_dir = os.path.join(test_dir, "image")
    cloth_out_dir = os.path.join(test_dir, "cloth")
    os.makedirs(img_out_dir, exist_ok=True)
    os.makedirs(cloth_out_dir, exist_ok=True)

    saved_persons = []
    for fname in person_files:
        stem = os.path.splitext(fname)[0]
        out_name = f"{stem}.jpg"
        convert_and_resize(
            os.path.join(args.raw_person_dir, fname),
            os.path.join(img_out_dir, out_name),
            mode="person",
        )
        saved_persons.append(out_name)

    saved_cloths = []
    desc_lines = []
    for fname in cloth_files:
        stem = os.path.splitext(fname)[0]
        out_name = f"{stem}.jpg"
        convert_and_resize(
            os.path.join(args.raw_cloth_dir, fname),
            os.path.join(cloth_out_dir, out_name),
            mode="cloth",
        )
        saved_cloths.append(out_name)
        desc = DEFAULT_DESCRIPTIONS.get(
            stem, f"a {stem.replace('_', ' ')} upper-body garment"
        )
        desc_lines.append(f"{out_name}: {desc}")

    pairs_path = os.path.join(args.out_dir, "test_pairs.txt")
    with open(pairs_path, "w", encoding="utf-8") as f:
        for p_name, c_name in itertools.product(saved_persons, saved_cloths):
            f.write(f"{p_name} {c_name}\n")

    desc_path = os.path.join(test_dir, "image_descriptions.txt")
    with open(desc_path, "w", encoding="utf-8") as f:
        for line in desc_lines:
            f.write(line + "\n")

    print(f"Selesai! Dataset siap di: {args.out_dir}")
    print(f"  - Orang ({len(saved_persons)}): {saved_persons}")
    print(f"  - Baju  ({len(saved_cloths)}): {saved_cloths}")
    print(f"  - Total kombinasi di test_pairs.txt: {len(saved_persons) * len(saved_cloths)}")
    print("Periksa isi test/image_descriptions.txt jika perlu menyesuaikan deskripsi baju.")


if __name__ == "__main__":
    main()
