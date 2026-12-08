"""Create a polished, silent 4:5 LinkedIn MP4 from VTON input/output images."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


WIDTH, HEIGHT, FPS = 1080, 1350, 24
BACKGROUND = (12, 19, 30)
PANEL = (22, 32, 47)
WHITE = (244, 247, 250)
MUTED = (167, 180, 196)
GREEN = (83, 230, 160)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"]
    )
    for candidate in candidates:
        if os.path.exists(candidate):
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _garment_label(description: str | None) -> str:
    """Use the user's garment description in the video, never a hard-coded garment."""
    label = " ".join((description or "").strip().rstrip(".,;:").split())
    for article in ("a ", "an ", "the "):
        if label.lower().startswith(article):
            label = label[len(article):]
            break
    return label or "uploaded garment"


def _paste_image(canvas: Image.Image, image: Image.Image, box: tuple[int, int, int, int], *, contain: bool) -> None:
    x, y, width, height = box
    source = image.convert("RGB")
    if contain:
        fitted = ImageOps.contain(source, (width, height), method=Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (width, height), (245, 246, 248))
        tile.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
    else:
        tile = ImageOps.fit(source, (width, height), method=Image.Resampling.LANCZOS)
    canvas.paste(tile, (x, y))


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str) -> None:
    x, y = xy
    font = _font(23, bold=True)
    bounds = draw.textbbox((x, y), text, font=font)
    draw.rounded_rectangle((x - 14, y - 8, bounds[2] + 14, bounds[3] + 9), radius=13, fill=GREEN)
    draw.text((x, y), text, font=font, fill=BACKGROUND)


def _header(draw: ImageDraw.ImageDraw, kicker: str, title: str, subtitle: str) -> None:
    draw.text((64, 54), kicker.upper(), font=_font(23, bold=True), fill=GREEN)
    draw.text((64, 105), title, font=_font(48, bold=True), fill=WHITE)
    draw.text((64, 174), subtitle, font=_font(25), fill=MUTED)
    draw.rounded_rectangle((64, 225, 1016, 231), radius=3, fill=(47, 64, 82))


def _make_scenes(
    person: Image.Image,
    garment: Image.Image,
    result: Image.Image,
    garment_description: str | None,
) -> list[Image.Image]:
    # The green is a visual design accent, not a model mask or ground-truth annotation.
    garment_name = _garment_label(garment_description)

    inputs = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(inputs)
    _header(draw, "Mobile-VTON | Image-based demo", "Uploaded inputs", f"Person photo + garment: {garment_name}")
    card_y, card_h, card_w = 275, 900, 458
    for x in (64, 558):
        draw.rounded_rectangle((x, card_y, x + card_w, card_y + card_h), radius=24, fill=PANEL)
    _label(draw, (94, 300), "PERSON PHOTO")
    _label(draw, (588, 300), "UPLOADED GARMENT")
    _paste_image(inputs, person, (88, 365, 410, 770), contain=False)
    _paste_image(inputs, garment, (582, 365, 410, 770), contain=True)
    draw.text((64, 1210), "Image-based virtual try-on", font=_font(25, bold=True), fill=WHITE)
    draw.text((64, 1253), "Garment label follows the description entered in the demo", font=_font(21), fill=MUTED)

    output = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(output)
    _header(draw, "Mobile-VTON | Generated result", "Virtual try-on", f"Generated result | {garment_name}")
    draw.rounded_rectangle((64, 275, 1016, 1190), radius=24, fill=PANEL)
    _paste_image(output, result, (84, 295, 912, 875), contain=True)
    _label(draw, (84, 1207), "GENERATED RESULT")
    draw.text((84, 1260), f"Mobile-VTON | {garment_name}", font=_font(22), fill=MUTED)

    opening = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(opening)
    draw.rounded_rectangle((64, 70, 1016, 1280), radius=38, fill=PANEL)
    draw.rounded_rectangle((64, 70, 1016, 83), radius=6, fill=GREEN)
    draw.text((112, 290), "VIRTUAL", font=_font(34, bold=True), fill=GREEN)
    draw.text((105, 350), "TRY-ON", font=_font(100, bold=True), fill=WHITE)
    draw.text((112, 490), garment_name[:48].title(), font=_font(34), fill=MUTED)
    _paste_image(opening, result, (220, 590, 640, 570), contain=True)
    draw.text((112, 1215), "Mobile-VTON | Image-based demo", font=_font(25, bold=True), fill=WHITE)
    return [opening, inputs, output]


def _fade(frame: Image.Image, amount: float) -> Image.Image:
    if amount >= 0.999:
        return frame
    overlay = Image.new("RGB", frame.size, BACKGROUND)
    return Image.blend(overlay, frame, max(0.0, min(1.0, amount)))


def create_linkedin_video(
    person_image: Image.Image,
    garment_image: Image.Image,
    result_image: Image.Image,
    output_path: str | os.PathLike[str],
    garment_description: str | None = None,
) -> str:
    """Export a 12-second, 1080x1350 H.264 MP4; requires the ffmpeg executable."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg tidak ditemukan. Pasang ffmpeg, lalu jalankan demo lagi untuk membuat MP4.")

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    scenes = _make_scenes(person_image, garment_image, result_image, garment_description)
    scene_frames = [36, 60, 192]  # 1.5 s intro, 2.5 s inputs, 8 s result/closing.
    command = [
        ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        assert process.stdin is not None
        for scene, frame_count in zip(scenes, scene_frames):
            for frame_index in range(frame_count):
                fade_frames = min(8, frame_count // 4)
                alpha = min(1.0, (frame_index + 1) / fade_frames, (frame_count - frame_index) / fade_frames)
                process.stdin.write(_fade(scene, alpha).tobytes())
        process.stdin.close()
        error = process.stderr.read() if process.stderr else b""
        code = process.wait()
        if code:
            raise RuntimeError(f"ffmpeg gagal membuat video: {error.decode('utf-8', errors='replace')[-1200:]}")
    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait()
        raise
    finally:
        if process.stderr:
            process.stderr.close()
    return str(output)
