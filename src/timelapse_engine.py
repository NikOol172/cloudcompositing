#!/usr/bin/env python3
"""
AI Photo Timelapse Engine for CloudCompositing.com
Turns a folder of chronological photos (e.g. 30-100 family photos for an 80th birthday)
into a seamless 16:9 (or 9:16) AI-animated movie using ComfyUI + LTX-Video + FFmpeg.

Modes:
  - transition : LTX-Video First-to-Last Frame (Photo A -> Photo B seamless morph)
  - animate    : LTX-Video Image-to-Video per photo + smooth crossfade
  - kenburns   : Fast CPU FFmpeg Ken Burns zoom + crossfade (ideal for quick timing/music preview)

Supports:
  - Automatic resume (skips already generated clips)
  - Targeted clip regeneration (--regen-clips 3,12) with new seeds or per-clip prompts
  - Re-assembly only (--assemble-only) after swapping music or title cards
  - Smart 16:9 framing (blur_pad, smart_crop with face detection, or pad_black)
  - Optional year badge extracted from filename (e.g. 01_1946.jpg -> 1946)
  - Title & end cards with full UTF-8/French accent support
  - Background music with fade-in / fade-out and optional 1080p TV upscale
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

DEFAULT_TRANSITION_PROMPT = (
    "Smooth cinematic transition between cherished family photographs, "
    "gentle natural movement, warm nostalgic lighting, seamless organic morphing, "
    "preserve facial features clearly, subtle film grain, heartfelt documentary style"
)

DEFAULT_ANIMATE_PROMPT = (
    "Cherished family photograph coming gently to life, subtle natural smile and eye blink, "
    "very slow cinematic camera push-in, warm nostalgic lighting, sharp facial details, "
    "authentic film look, no distortion"
)


def log_progress(step: int, total: int, message: str) -> None:
    print(f"[PROGRESS] {step}/{total} | {message}", flush=True)


def natural_sort_key(text: str):
    """Sort by stem first so '2024-Nouvel-an.jpg' always precedes '2024-Nouvel-An-2.jpg'."""
    p = Path(text)
    stem = p.stem
    ext = p.suffix.lower()
    return (
        [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", stem)],
        ext,
    )


def find_ffmpeg_binary() -> str:
    """Resolve ffmpeg binary from PATH, imageio_ffmpeg, or common Windows install paths."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    win_candidates = [
        r"D:\Program Files (x86)\ScreenToGif\ffmpeg.exe",
        r"D:\Program Files (x86)\FFmpeg for Audacity\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ]
    for cand in win_candidates:
        if os.path.exists(cand):
            return cand
    return "ffmpeg"


def find_ffprobe_binary() -> Optional[str]:
    found = shutil.which("ffprobe")
    if found:
        return found
    ffmpeg_bin = find_ffmpeg_binary()
    sibling = Path(ffmpeg_bin).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if sibling.exists():
        return str(sibling)
    return None


def strip_sequence_suffix(filename: str) -> Tuple[str, Optional[int]]:
    """Return (base_event_name, seq_num) for filenames like '2024-Nouvel-An-2.jpg' -> ('2024-nouvel-an', 2)."""
    stem = Path(filename).stem.strip().lower()
    m = re.match(r"^(.*?)[-_ ]+(\d{1,2})$", stem)
    if m and len(m.group(1)) >= 4:
        return m.group(1), int(m.group(2))
    return stem, None


FFMPEG_BIN = find_ffmpeg_binary()
FFPROBE_BIN = find_ffprobe_binary()


def extract_exif_datetime(path: Path) -> Optional[str]:
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if exif:
                # 36867 = DateTimeOriginal, 306 = DateTime
                for tag in (36867, 36868, 306):
                    val = exif.get(tag)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
    except Exception:
        pass
    return None


def extract_year_from_name(filename: str) -> Optional[str]:
    m = re.search(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", filename)
    return m.group(1) if m else None


def find_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ])
    else:
        candidates.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ])
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def detect_face_center(img: Image.Image) -> Optional[Tuple[float, float]]:
    """Return normalized (cx, cy) of the largest face using OpenCV Haar cascade, if available."""
    try:
        import cv2
        import numpy as np

        rgb = np.array(img.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if not os.path.exists(cascade_path):
            return None
        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36))
        if len(faces) == 0:
            return None
        # Pick largest face
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        ih, iw = gray.shape
        return (x + w * 0.5) / iw, (y + h * 0.45) / ih
    except Exception:
        return None


def prepare_photo(
    src_path: Path,
    dst_path: Path,
    width: int,
    height: int,
    fit_mode: str = "blur_pad",
    label: Optional[str] = None,
) -> None:
    """Normalize any photo (portrait/landscape/EXIF-rotated) to exact WxH PNG."""
    with Image.open(src_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")

    iw, ih = img.size
    target_ratio = width / height
    src_ratio = iw / ih

    if fit_mode == "smart_crop":
        face_center = detect_face_center(img)
        cx, cy = face_center if face_center else (0.5, 0.42)
        if src_ratio > target_ratio:
            # Source is wider -> crop horizontally around cx
            new_w = int(round(ih * target_ratio))
            left = int(round(cx * iw - new_w / 2))
            left = max(0, min(iw - new_w, left))
            cropped = img.crop((left, 0, left + new_w, ih))
        else:
            # Source is taller -> crop vertically around cy
            new_h = int(round(iw / target_ratio))
            top = int(round(cy * ih - new_h / 2))
            top = max(0, min(ih - new_h, top))
            cropped = img.crop((0, top, iw, top + new_h))
        canvas = cropped.resize((width, height), Image.Resampling.LANCZOS)

    elif fit_mode == "pad_black":
        canvas = Image.new("RGB", (width, height), (12, 12, 16))
        scale = min(width / iw, height / ih)
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        fg = img.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas.paste(fg, ((width - nw) // 2, (height - nh) // 2))

    else:
        # blur_pad: warm dimmed blurred background + crisp full foreground photo
        # 1. Cover background
        bg_scale = max(width / iw, height / ih)
        bg_w, bg_h = int(round(iw * bg_scale)), int(round(ih * bg_scale))
        bg = img.resize((bg_w, bg_h), Image.Resampling.BILINEAR)
        bx, by = (bg_w - width) // 2, (bg_h - height) // 2
        bg = bg.crop((bx, by, bx + width, by + height))
        bg = bg.filter(ImageFilter.GaussianBlur(radius=max(18, width // 36)))
        # Darken background slightly so foreground pops
        overlay = Image.new("RGB", (width, height), (10, 10, 14))
        canvas = Image.blend(bg, overlay, alpha=0.45)

        # 2. Fit foreground cleanly
        fg_scale = min(width / iw, height / ih)
        nw, nh = max(1, int(round(iw * fg_scale))), max(1, int(round(ih * fg_scale)))
        fg = img.resize((nw, nh), Image.Resampling.LANCZOS)
        px, py = (width - nw) // 2, (height - nh) // 2

        # Subtle soft drop shadow behind portrait photos
        if nw < width - 8 or nh < height - 8:
            shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            sdraw = ImageDraw.Draw(shadow)
            sdraw.rectangle([px - 4, py - 4, px + nw + 4, py + nh + 4], fill=(0, 0, 0, 130))
            shadow = shadow.filter(ImageFilter.GaussianBlur(radius=12))
            canvas = Image.alpha_composite(canvas.convert("RGBA"), shadow).convert("RGB")

        canvas.paste(fg, (px, py))

    # Optional subtle year / caption badge in bottom-right
    if label:
        draw = ImageDraw.Draw(canvas, "RGBA")
        font_size = max(18, int(height * 0.048))
        font = find_font(font_size, bold=True)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = int(font_size * 0.6), int(font_size * 0.35)
        margin = int(height * 0.04)
        rx2 = width - margin
        ry2 = height - margin
        rx1 = rx2 - tw - pad_x * 2
        ry1 = ry2 - th - pad_y * 2
        draw.rounded_rectangle([rx1, ry1, rx2, ry2], radius=10, fill=(10, 10, 16, 155))
        draw.text((rx1 + pad_x - bbox[0], ry1 + pad_y - bbox[1]), label, font=font, fill=(255, 248, 232, 245))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst_path, format="PNG")


def render_title_card_video(
    output_mp4: Path,
    width: int,
    height: int,
    fps: int,
    duration: float,
    title: str,
    subtitle: str = "",
) -> None:
    """Render an elegant warm-dark title/end card MP4 with fade in/out (UTF-8 accent safe)."""
    card_img = Image.new("RGB", (width, height), (14, 15, 22))
    draw = ImageDraw.Draw(card_img)

    # Subtle radial-like warm vignette gradient (vertical bands)
    for y in range(height):
        t = abs((y / max(1, height - 1)) - 0.5) * 2.0
        r = int(28 - 14 * t)
        g = int(24 - 12 * t)
        b = int(34 - 16 * t)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # Gold accent line
    title_font = find_font(max(28, int(height * 0.085)), bold=True)
    sub_font = find_font(max(18, int(height * 0.045)), bold=False)

    tb = draw.textbbox((0, 0), title, font=title_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]

    center_y = height // 2 - (int(th * 0.65) if subtitle else th // 2)
    draw.text(((width - tw) // 2 - tb[0], center_y - tb[1]), title, font=title_font, fill=(255, 245, 225))

    line_w = min(int(width * 0.28), max(120, tw // 2))
    line_y = center_y + th + int(height * 0.035)
    draw.rectangle(
        [(width - line_w) // 2, line_y, (width + line_w) // 2, line_y + 3],
        fill=(218, 175, 92),
    )

    if subtitle:
        sb = draw.textbbox((0, 0), subtitle, font=sub_font)
        sw = sb[2] - sb[0]
        draw.text(
            ((width - sw) // 2 - sb[0], line_y + int(height * 0.04) - sb[1]),
            subtitle,
            font=sub_font,
            fill=(215, 210, 200),
        )

    tmp_png = output_mp4.with_suffix(".png")
    card_img.save(tmp_png, format="PNG")

    fade_in = min(0.8, duration * 0.3)
    fade_out = min(0.8, duration * 0.3)
    fade_out_start = max(0.0, duration - fade_out)

    cmd = [
        FFMPEG_BIN, "-y",
        "-loop", "1",
        "-i", str(tmp_png),
        "-t", f"{duration:.3f}",
        "-vf", f"fps={fps},format=yuv420p,fade=t=in:st=0:d={fade_in:.2f},fade=t=out:st={fade_out_start:.2f}:d={fade_out:.2f}",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    tmp_png.unlink(missing_ok=True)


def snap_ltx_length(seconds: float, fps: int) -> int:
    """LTX-Video requires length = 8*k + 1 frames (minimum 25)."""
    raw = max(25, int(round(seconds * fps)))
    k = max(3, int(round((raw - 1) / 8.0)))
    return 8 * k + 1


def snap_wan_length(seconds: float, fps: int) -> int:
    """Wan 2.2 requires length = 4*k + 1 frames (minimum 17; e.g. at 16fps: 2s->33, 3s->49, 5s->81)."""
    raw = max(17, int(round(seconds * fps)))
    k = max(4, int(round((raw - 1) / 4.0)))
    return 4 * k + 1


def snap_dim(val: int, multiple: int = 32) -> int:
    return max(256, (int(val) // multiple) * multiple)


def get_video_duration(path: Path) -> float:
    if FFPROBE_BIN:
        cmd = [
            FFPROBE_BIN, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        try:
            return float(res.stdout.strip())
        except Exception:
            pass

    # Fallback: parse Duration: HH:MM:SS.xx from ffmpeg -i stderr
    res = subprocess.run([FFMPEG_BIN, "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr or "")
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return 0.0


def generate_kenburns_clip(
    photo_path: Path,
    out_mp4: Path,
    width: int,
    height: int,
    fps: int,
    duration: float,
    index: int,
) -> None:
    """Fast CPU Ken Burns clip (subtle slow zoom-in/out alternating)."""
    total_frames = max(12, int(round(duration * fps)))
    zoom_in = (index % 2 == 0)
    if zoom_in:
        z_expr = f"1.0+0.08*on/{total_frames}"
    else:
        z_expr = f"1.08-0.08*on/{total_frames}"

    vf = (
        f"scale={width * 2}:{height * 2},"
        f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={total_frames}:s={width}x{height}:fps={fps},"
        f"format=yuv420p"
    )
    cmd = [
        FFMPEG_BIN, "-y",
        "-i", str(photo_path),
        "-vf", vf,
        "-t", f"{duration:.3f}",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def generate_kenburns_pair_clip(
    start_img: Path,
    end_img: Path,
    out_mp4: Path,
    width: int,
    height: int,
    fps: int,
    duration: float,
    index: int,
) -> None:
    """Fast CPU clip combining 2 photos from the same event with a smooth crossfade inside one clip."""
    cf = min(0.5, duration * 0.3)
    half_dur = (duration + cf) / 2.0
    tmp_a = out_mp4.with_name(out_mp4.stem + "_a.mp4")
    tmp_b = out_mp4.with_name(out_mp4.stem + "_b.mp4")
    generate_kenburns_clip(start_img, tmp_a, width, height, fps, half_dur, index * 2)
    generate_kenburns_clip(end_img, tmp_b, width, height, fps, half_dur, index * 2 + 1)
    offset = max(0.1, half_dur - cf)
    cmd = [
        FFMPEG_BIN, "-y",
        "-i", str(tmp_a),
        "-i", str(tmp_b),
        "-filter_complex", f"[0:v][1:v]xfade=transition=fade:duration={cf:.3f}:offset={offset:.3f}[v]",
        "-map", "[v]",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        tmp_a.unlink(missing_ok=True)
        tmp_b.unlink(missing_ok=True)


def generate_comfy_clip(
    workflow_path: Path,
    start_img: Path,
    end_img: Optional[Path],
    out_mp4: Path,
    prompt: str,
    width: int,
    height: int,
    length: int,
    fps: int,
    steps: int,
    seed: int,
    server: str,
) -> None:
    script_dir = Path(__file__).resolve().parent
    comfy_engine = script_dir / "comfyui_engine.py"
    cmd = [
        sys.executable,
        str(comfy_engine),
        "--workflow", str(workflow_path),
        "--prompt", prompt,
        "--output", str(out_mp4),
        "--width", str(width),
        "--height", str(height),
        "--length", str(length),
        "--fps", str(fps),
        "--steps", str(steps),
        "--seed", str(seed),
        "--server", server,
        "--input_image", str(start_img),
    ]
    if end_img is not None:
        cmd.extend(["--input_image2", str(end_img)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or "") + "\n" + (proc.stdout or "")
        raise RuntimeError(f"ComfyUI clip generation failed for {out_mp4.name}:\n{err.strip()[-1200:]}")
    if not out_mp4.exists() or out_mp4.stat().st_size < 1024:
        raise RuntimeError(f"ComfyUI produced empty output for {out_mp4.name}")


def assemble_video(
    clips: List[Path],
    output_path: Path,
    mode: str,
    width: int,
    height: int,
    fps: int,
    crossfade: float = 0.45,
    upscale_1080p: bool = True,
    music_path: Optional[Path] = None,
    title: str = "",
    subtitle: str = "",
    end_title: str = "",
    end_subtitle: str = "",
    work_dir: Optional[Path] = None,
) -> None:
    """Assemble clips seamlessly with optional title/end cards, 1080p upscale, and music."""
    if not clips:
        raise RuntimeError("No clips available to assemble.")

    tmp_dir = (work_dir or output_path.parent) / "_assemble_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    target_w, target_h = width, height
    if upscale_1080p:
        if width >= height:
            target_w, target_h = 1920, 1080
        else:
            target_w, target_h = 1080, 1920

    norm_clips: List[Path] = []

    # Optional opening title card
    if title.strip():
        intro_mp4 = tmp_dir / "0000_intro.mp4"
        render_title_card_video(intro_mp4, target_w, target_h, fps, 3.5, title.strip(), subtitle.strip())
        norm_clips.append(intro_mp4)

    # Normalize every clip to identical codec/fps/resolution;
    # in 'transition' mode, trim 1st frame of clip 2..N so joined A->B + B->C has zero duplicate frame
    scale_vf = f"scale={target_w}:{target_h}:flags=lanczos,fps={fps},format=yuv420p"
    for idx, clip in enumerate(clips):
        norm_mp4 = tmp_dir / f"norm_{idx + 1:04d}.mp4"
        vf = scale_vf
        if mode == "transition" and idx > 0:
            vf = f"trim=start_frame=1,setpts=PTS-STARTPTS,{scale_vf}"
        cmd = [
            FFMPEG_BIN, "-y",
            "-i", str(clip),
            "-an",
            "-vf", vf,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "17",
            "-pix_fmt", "yuv420p",
            str(norm_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        norm_clips.append(norm_mp4)

    # Optional ending title card
    if end_title.strip():
        outro_mp4 = tmp_dir / "9999_outro.mp4"
        render_title_card_video(outro_mp4, target_w, target_h, fps, 4.0, end_title.strip(), end_subtitle.strip())
        norm_clips.append(outro_mp4)

    joined_video = tmp_dir / "joined_no_audio.mp4"

    use_xfade = (mode in ("smart", "animate", "kenburns")) and crossfade > 0.05 and len(norm_clips) > 1
    if use_xfade:
        # Pairwise / chunked xfade to support 30-100+ clips without hitting FFmpeg filtergraph limits
        chunk_size = 12
        current_list = list(norm_clips)
        pass_idx = 0
        while len(current_list) > 1:
            next_list = []
            for start_i in range(0, len(current_list), chunk_size):
                batch = current_list[start_i:start_i + chunk_size]
                if len(batch) == 1:
                    next_list.append(batch[0])
                    continue
                out_chunk = tmp_dir / f"xfade_p{pass_idx}_{start_i:04d}.mp4"
                inputs = []
                durations = []
                for b in batch:
                    inputs.extend(["-i", str(b)])
                    durations.append(max(0.5, get_video_duration(b)))

                filters = []
                prev_label = "[0:v]"
                offset = durations[0]
                for j in range(1, len(batch)):
                    cf = min(crossfade, durations[j - 1] * 0.4, durations[j] * 0.4)
                    offset = max(0.1, offset - cf)
                    out_label = f"[v{j}]"
                    filters.append(f"{prev_label}[{j}:v]xfade=transition=fade:duration={cf:.3f}:offset={offset:.3f}{out_label}")
                    prev_label = out_label
                    offset += durations[j]

                cmd = [
                    FFMPEG_BIN, "-y",
                    *inputs,
                    "-filter_complex", ";".join(filters),
                    "-map", prev_label,
                    "-c:v", "libx264",
                    "-preset", "fast",
                    "-crf", "17",
                    "-pix_fmt", "yuv420p",
                    str(out_chunk),
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                next_list.append(out_chunk)
            current_list = next_list
            pass_idx += 1
        shutil.copy2(current_list[0], joined_video)
    else:
        # Fast lossless concat demuxer (seamless for A->B transitions!)
        concat_txt = tmp_dir / "concat.txt"
        with open(concat_txt, "w", encoding="utf-8") as f:
            for c in norm_clips:
                safe_path = str(c.resolve()).replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{safe_path}'\n")

        cmd = [
            FFMPEG_BIN, "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_txt),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "17",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(joined_video),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Mix background music if provided
    if music_path and music_path.exists():
        total_dur = max(1.0, get_video_duration(joined_video))
        fade_in = min(2.0, total_dur * 0.15)
        fade_out = min(3.0, total_dur * 0.2)
        fade_out_st = max(0.0, total_dur - fade_out)

        cmd = [
            FFMPEG_BIN, "-y",
            "-i", str(joined_video),
            "-stream_loop", "-1",
            "-i", str(music_path),
            "-t", f"{total_dur:.3f}",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-af", f"afade=t=in:st=0:d={fade_in:.2f},afade=t=out:st={fade_out_st:.2f}:d={fade_out:.2f}",
            "-movflags", "+faststart",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    else:
        shutil.copy2(joined_video, output_path)

    shutil.rmtree(tmp_dir, ignore_errors=True)


def discover_photos(photos_dir: Path, work_dir: Path, sort_mode: str = "natural") -> List[Dict]:
    """Load photo list respecting optional order.json in work_dir."""
    available = {
        p.name: p
        for p in photos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    if not available:
        return []

    order_file = work_dir / "order.json"
    ordered_entries: List[Dict] = []

    if order_file.exists():
        try:
            saved = json.loads(order_file.read_text(encoding="utf-8"))
            seen = set()
            for item in saved:
                fname = item.get("filename") if isinstance(item, dict) else str(item)
                if fname in available and fname not in seen:
                    seen.add(fname)
                    ordered_entries.append({
                        "filename": fname,
                        "path": available[fname],
                        "label": item.get("label", "") if isinstance(item, dict) else "",
                        "prompt": item.get("prompt", "") if isinstance(item, dict) else "",
                        "group_with_prev": bool(item.get("group_with_prev", False)) if isinstance(item, dict) else False,
                        "skip_ai": bool(item.get("skip_ai", False)) if isinstance(item, dict) else False,
                        "exclude_clip": bool(item.get("exclude_clip", False)) if isinstance(item, dict) else False,
                    })
            # Append any newly added photos not yet in order.json
            remaining = [p for name, p in available.items() if name not in seen]
            remaining.sort(key=lambda p: natural_sort_key(p.name))
            for p in remaining:
                ordered_entries.append({
                    "filename": p.name,
                    "path": p,
                    "label": "",
                    "prompt": "",
                    "group_with_prev": False,
                    "skip_ai": False,
                    "exclude_clip": False,
                })
            return ordered_entries
        except Exception as e:
            print(f"[WARN] Could not parse order.json, falling back to directory sort: {e}", flush=True)

    paths = list(available.values())
    if sort_mode == "exif":
        paths.sort(key=lambda p: (extract_exif_datetime(p) or "9999:99:99 99:99:99", natural_sort_key(p.name)))
    else:
        paths.sort(key=lambda p: natural_sort_key(p.name))

    entries = []
    prev_base = None
    for p in paths:
        base, seq = strip_sequence_suffix(p.name)
        auto_group = (prev_base is not None and base == prev_base and seq is not None)
        entries.append({
            "filename": p.name,
            "path": p,
            "label": "",
            "prompt": "",
            "group_with_prev": auto_group,
            "skip_ai": False,
            "exclude_clip": False,
        })
        prev_base = base
    return entries


def parse_regen_indices(spec: Optional[str]) -> set:
    if not spec:
        return set()
    indices = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            indices.update(range(int(a), int(b) + 1))
        else:
            indices.add(int(part))
    return indices


def _clip_cache_key(item: Dict, default_mode: str) -> Tuple:
    return (
        item.get("kind") or default_mode,
        item.get("from_photo"),
        item.get("to_photo"),
        item.get("prompt", ""),
        item.get("label", ""),
    )


def remap_cached_clips(
    clip_plan: List[Dict],
    prev_clips: List[Dict],
    clips_dir: Path,
    default_mode: str,
    same_settings: bool,
    force: bool,
    regen_set: Set[int],
) -> Tuple[Dict[int, Dict], int]:
    """Match existing clips to the new clip plan by photo key and atomically rename them to their new slots."""
    if force or not same_settings or not prev_clips:
        return ({int(item["index"]): item for item in prev_clips}, 0)

    prev_by_filename: Dict[str, Dict] = {}
    pool_by_key: Dict[Tuple, List[Tuple[Path, Dict]]] = {}
    for prev in prev_clips:
        fname = prev.get("filename") or f"clip_{int(prev['index']):04d}.mp4"
        prev_by_filename[fname] = prev
        src_file = clips_dir / fname
        if src_file.exists() and src_file.stat().st_size > 1024:
            key = _clip_cache_key(prev, default_mode)
            pool_by_key.setdefault(key, []).append((src_file, prev))

    matched: Dict[int, Tuple[Path, Dict]] = {}
    claimed_paths: Set[Path] = set()

    for c in clip_plan:
        key = _clip_cache_key(c, default_mode)
        candidates = pool_by_key.get(key)
        if not candidates:
            continue

        from_path = c.get("from_path")
        to_path = c.get("to_path")
        from_mtime = from_path.stat().st_mtime if (from_path and from_path.exists()) else None
        to_mtime = to_path.stat().st_mtime if (to_path and to_path.exists()) else None
        dst_resolved = c["file"].resolve()

        chosen_pos: Optional[int] = None
        for pos, (src_file, _prev) in enumerate(candidates):
            clip_mtime = src_file.stat().st_mtime
            if from_mtime is not None and from_mtime > clip_mtime:
                continue
            if to_mtime is not None and to_mtime > clip_mtime:
                continue
            if src_file.resolve() == dst_resolved:
                chosen_pos = pos
                break
            if chosen_pos is None:
                chosen_pos = pos

        if chosen_pos is not None:
            src_file, prev = candidates.pop(chosen_pos)
            matched[c["index"]] = (src_file, prev)
            claimed_paths.add(src_file.resolve())

    # Two-phase atomic rename prevents clobbering during shifts or swaps
    pending_moves: List[Tuple[Path, Path]] = []
    for c in clip_plan:
        idx = c["index"]
        if idx not in matched:
            continue
        src_file, _prev = matched[idx]
        if src_file.resolve() != c["file"].resolve():
            tmp_path = clips_dir / f".remap_tmp_{idx:04d}.mp4"
            src_file.replace(tmp_path)
            pending_moves.append((tmp_path, c["file"]))

    for tmp_path, dst_path in pending_moves:
        tmp_path.replace(dst_path)

    # Guard unmatched slots so deleted/shifted clips cannot masquerade as a different photo
    for c in clip_plan:
        if c["index"] in matched:
            continue
        dst_file = c["file"]
        if dst_file.exists() and dst_file.resolve() not in claimed_paths:
            old = prev_by_filename.get(dst_file.name)
            if old and (old.get("from_photo"), old.get("to_photo")) != (c.get("from_photo"), c.get("to_photo")):
                dst_file.unlink(missing_ok=True)

    remapped_prev_by_idx: Dict[int, Dict] = {}
    for c in clip_plan:
        idx = c["index"]
        if idx in matched:
            _src_file, prev = matched[idx]
            entry = dict(prev)
            entry["index"] = idx
            entry["filename"] = c["file"].name
            remapped_prev_by_idx[idx] = entry
            if idx not in regen_set and "seed" in prev:
                c["seed"] = prev["seed"]

    return (remapped_prev_by_idx, len(pending_moves))


def main():
    parser = argparse.ArgumentParser(description="CloudCompositing AI Photo Timelapse Engine")
    parser.add_argument("--photos-dir", type=str, required=True, help="Directory containing source photos")
    parser.add_argument("--work-dir", type=str, required=True, help="Working directory for prepared frames, clips, and manifest")
    parser.add_argument("--output", type=str, required=True, help="Final MP4 output file path")
    parser.add_argument("--mode", choices=["smart", "transition", "animate", "kenburns"], default="smart",
                        help="smart (grouped photos -> A->B clip, solo photo -> animated I2V + crossfade), transition (all A->B), animate (all I2V), kenburns (fast CPU preview)")
    parser.add_argument("--fit-mode", choices=["blur_pad", "smart_crop", "pad_black"], default="blur_pad",
                        help="How to adapt mixed portrait/landscape photos to the target aspect ratio")
    parser.add_argument("--sort", choices=["natural", "exif"], default="natural", help="Default photo sorting when order.json is absent")
    parser.add_argument("--engine", choices=["wan22", "ltx"], default="wan22",
                        help="AI video engine: wan22 (Wan 2.2 14B FP8 + LightX2V 4-step LoRA, default) or ltx (LTX-Video 2B)")
    parser.add_argument("--width", type=int, default=832, help="Generation width (multiple of 16 for wan22 / 32 for ltx, default 832)")
    parser.add_argument("--height", type=int, default=480, help="Generation height (multiple of 16 for wan22 / 32 for ltx, default 480)")
    parser.add_argument("--fps", type=int, default=None, help="Frame rate (default: 16 for wan22, 24 for ltx)")
    parser.add_argument("--clip-seconds", type=float, default=3.0, help="Duration of each transition/clip in seconds (default 3.0)")
    parser.add_argument("--crossfade", type=float, default=0.45, help="Crossfade seconds for animate/kenburns modes")
    parser.add_argument("--steps", type=int, default=None, help="Diffusion steps (default: 4 for wan22 LightX2V, 28 for ltx)")
    parser.add_argument("--allow-high-steps", action="store_true", help="Allow steps > 12 with wan22 LightX2V 4-step LoRA")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (incremented per clip)")
    parser.add_argument("--prompt", type=str, default="", help="Global positive prompt for AI video transitions")
    parser.add_argument("--music", type=str, default="", help="Optional background music file (mp3/wav/m4a)")
    parser.add_argument("--title", type=str, default="", help="Optional opening title card text")
    parser.add_argument("--subtitle", type=str, default="", help="Optional opening subtitle (e.g. 1946 - 2026)")
    parser.add_argument("--end-title", type=str, default="", help="Optional ending card title")
    parser.add_argument("--end-subtitle", type=str, default="", help="Optional ending card subtitle")
    parser.add_argument("--show-year", action="store_true", help="Overlay year badge extracted from filename or photo label")
    parser.add_argument("--no-upscale", action="store_true", help="Keep native generation resolution instead of 1080p upscale")
    parser.add_argument("--server", type=str, default="127.0.0.1:8188", help="ComfyUI server address")
    parser.add_argument("--regen-clips", type=str, default="", help="Comma-separated 1-based clip indices to regenerate (e.g. 3,12 or 5-8)")
    parser.add_argument("--force", action="store_true", help="Regenerate all clips even if already cached")
    parser.add_argument("--assemble-only", action="store_true", help="Skip clip generation and re-assemble existing clips")
    parser.add_argument("--no-assemble", action="store_true", help="Generate clip(s) only without running final FFmpeg assembly")
    args = parser.parse_args()

    photos_dir = Path(args.photos_dir)
    work_dir = Path(args.work_dir)
    output_path = Path(args.output)
    prepared_dir = work_dir / "prepared"
    clips_dir = work_dir / "clips"
    work_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    if args.engine == "wan22":
        fps = 16 if (args.fps is None or args.fps == 24) else args.fps
        if args.steps is None:
            steps = 4
        elif args.steps > 12 and not args.allow_high_steps:
            print(f"[WARN] Clamping steps {args.steps} -> 4 for wan22 LightX2V 4-step LoRA (pass --allow-high-steps to override).", flush=True)
            steps = 4
        else:
            steps = args.steps
        width = snap_dim(args.width, 16)
        height = snap_dim(args.height, 16)
        clip_length = snap_wan_length(args.clip_seconds, fps)
    else:
        fps = args.fps if args.fps is not None else 24
        steps = args.steps if args.steps is not None else 28
        width = snap_dim(args.width, 32)
        height = snap_dim(args.height, 32)
        clip_length = snap_ltx_length(args.clip_seconds, fps)

    photos = discover_photos(photos_dir, work_dir, sort_mode=args.sort)
    if len(photos) < 2 and args.mode == "transition":
        print("[ERROR] Transition mode requires at least 2 photos.", flush=True)
        sys.exit(1)
    if len(photos) < 1:
        print(f"[ERROR] No photos found in {photos_dir}", flush=True)
        sys.exit(1)

    global_prompt = args.prompt.strip() or (
        DEFAULT_TRANSITION_PROMPT if args.mode == "transition" else DEFAULT_ANIMATE_PROMPT
    )

    print(f"=== CloudCompositing Photo Timelapse ===", flush=True)
    print(f"Engine     : {args.engine} | steps={steps}", flush=True)
    print(f"Photos     : {len(photos)} ({photos_dir})", flush=True)
    print(f"Mode       : {args.mode} | {width}x{height} @ {fps}fps (frames={clip_length})", flush=True)
    print(f"Fit Mode   : {args.fit_mode} | Upscale 1080p: {not args.no_upscale}", flush=True)

    # 1. Prepare all photos cleanly to WxH PNG
    prepared_paths: List[Path] = []
    if not args.assemble_only:
        log_progress(0, len(photos), f"Preparing {len(photos)} photos ({width}x{height}, {args.fit_mode})...")
        for idx, entry in enumerate(photos):
            label = entry.get("label", "").strip()
            if not label and args.show_year:
                label = extract_year_from_name(entry["filename"]) or ""
            dst = prepared_dir / f"frame_{idx + 1:04d}.png"
            prepare_photo(entry["path"], dst, width, height, fit_mode=args.fit_mode, label=label or None)
            prepared_paths.append(dst)
    else:
        for idx in range(len(photos)):
            prepared_paths.append(prepared_dir / f"frame_{idx + 1:04d}.png")

    # 2. Build clip plan
    regen_set = parse_regen_indices(args.regen_clips)
    script_dir = Path(__file__).resolve().parent
    if args.engine == "wan22":
        workflow_transition = script_dir / "comfy_workflows" / "wan22_flf2v.json"
        workflow_animate = script_dir / "comfy_workflows" / "wan22_i2v.json"
    else:
        workflow_transition = script_dir / "comfy_workflows" / "ltx_transition.json"
        workflow_animate = script_dir / "comfy_workflows" / "ltx_i2v.json"

    clip_plan = []
    if args.mode == "transition":
        for i in range(len(photos) - 1):
            clip_num = i + 1
            clip_prompt = photos[i].get("prompt", "").strip() or global_prompt
            clip_label = photos[i].get("label", "").strip()
            if not clip_label and args.show_year:
                clip_label = extract_year_from_name(photos[i]["filename"]) or ""
            clip_label_to = photos[i + 1].get("label", "").strip()
            if not clip_label_to and args.show_year:
                clip_label_to = extract_year_from_name(photos[i + 1]["filename"]) or ""
            # In chained transition mode (i -> i+1), each transition is uniquely owned by photos[i]
            # so toggling skip_ai / exclude_clip on one transition does not affect neighboring clips.
            clip_skip_ai = bool(photos[i].get("skip_ai", False))
            clip_excluded = bool(photos[i].get("exclude_clip", False))
            clip_plan.append({
                "index": clip_num,
                "kind": "kenburns_pair" if clip_skip_ai else "transition",
                "skip_ai": clip_skip_ai,
                "excluded": clip_excluded,
                "file": clips_dir / f"clip_{clip_num:04d}.mp4",
                "from_photo": photos[i]["filename"],
                "to_photo": photos[i + 1]["filename"],
                "from_path": photos[i]["path"],
                "to_path": photos[i + 1]["path"],
                "label": f"{clip_label}|{clip_label_to}",
                "start_img": prepared_paths[i],
                "end_img": prepared_paths[i + 1],
                "prompt": clip_prompt,
                "seed": args.seed + clip_num * 101 + (int(time.time()) % 10000 if clip_num in regen_set else 0),
            })
    elif args.mode in ("smart", "kenburns"):
        # Group consecutive photos linked via group_with_prev into the same scene/clip!
        groups: List[List[int]] = []
        for i, entry in enumerate(photos):
            if i > 0 and entry.get("group_with_prev", False) and groups:
                groups[-1].append(i)
            else:
                groups.append([i])

        clip_num = 0
        for grp in groups:
            if len(grp) == 1:
                i = grp[0]
                clip_num += 1
                clip_prompt = photos[i].get("prompt", "").strip() or (
                    args.prompt.strip() or DEFAULT_ANIMATE_PROMPT
                )
                clip_label = photos[i].get("label", "").strip()
                if not clip_label and args.show_year:
                    clip_label = extract_year_from_name(photos[i]["filename"]) or ""
                clip_skip_ai = bool(photos[i].get("skip_ai", False))
                clip_excluded = bool(photos[i].get("exclude_clip", False))
                base_kind = "kenburns" if (args.mode == "kenburns" or clip_skip_ai) else "animate"
                clip_plan.append({
                    "index": clip_num,
                    "kind": base_kind,
                    "skip_ai": clip_skip_ai,
                    "excluded": clip_excluded,
                    "file": clips_dir / f"clip_{clip_num:04d}.mp4",
                    "from_photo": photos[i]["filename"],
                    "to_photo": None,
                    "from_path": photos[i]["path"],
                    "to_path": None,
                    "label": clip_label,
                    "start_img": prepared_paths[i],
                    "end_img": None,
                    "prompt": clip_prompt,
                    "seed": args.seed + clip_num * 101 + (int(time.time()) % 10000 if clip_num in regen_set else 0),
                })
            else:
                # Pair consecutive photos in the same group into First-to-Last Frame transition clip(s)
                for k in range(len(grp) - 1):
                    ia, ib = grp[k], grp[k + 1]
                    clip_num += 1
                    clip_prompt = (
                        photos[ia].get("prompt", "").strip()
                        or photos[ib].get("prompt", "").strip()
                        or args.prompt.strip()
                        or DEFAULT_TRANSITION_PROMPT
                    )
                    clip_label_a = photos[ia].get("label", "").strip()
                    if not clip_label_a and args.show_year:
                        clip_label_a = extract_year_from_name(photos[ia]["filename"]) or ""
                    clip_label_b = photos[ib].get("label", "").strip()
                    if not clip_label_b and args.show_year:
                        clip_label_b = extract_year_from_name(photos[ib]["filename"]) or ""
                    clip_skip_ai = bool(photos[ia].get("skip_ai", False)) or bool(photos[ib].get("skip_ai", False))
                    clip_excluded = bool(photos[ia].get("exclude_clip", False)) or bool(photos[ib].get("exclude_clip", False))
                    pair_kind = "kenburns_pair" if (args.mode == "kenburns" or clip_skip_ai) else "transition"
                    clip_plan.append({
                        "index": clip_num,
                        "kind": pair_kind,
                        "skip_ai": clip_skip_ai,
                        "excluded": clip_excluded,
                        "file": clips_dir / f"clip_{clip_num:04d}.mp4",
                        "from_photo": photos[ia]["filename"],
                        "to_photo": photos[ib]["filename"],
                        "from_path": photos[ia]["path"],
                        "to_path": photos[ib]["path"],
                        "label": f"{clip_label_a}|{clip_label_b}",
                        "start_img": prepared_paths[ia],
                        "end_img": prepared_paths[ib],
                        "prompt": clip_prompt,
                        "seed": args.seed + clip_num * 101 + (int(time.time()) % 10000 if clip_num in regen_set else 0),
                    })
    else:
        for i in range(len(photos)):
            clip_num = i + 1
            clip_prompt = photos[i].get("prompt", "").strip() or global_prompt
            clip_label = photos[i].get("label", "").strip()
            if not clip_label and args.show_year:
                clip_label = extract_year_from_name(photos[i]["filename"]) or ""
            clip_skip_ai = bool(photos[i].get("skip_ai", False))
            clip_excluded = bool(photos[i].get("exclude_clip", False))
            clip_plan.append({
                "index": clip_num,
                "kind": "kenburns" if clip_skip_ai else "animate",
                "skip_ai": clip_skip_ai,
                "excluded": clip_excluded,
                "file": clips_dir / f"clip_{clip_num:04d}.mp4",
                "from_photo": photos[i]["filename"],
                "to_photo": None,
                "from_path": photos[i]["path"],
                "to_path": None,
                "label": clip_label,
                "start_img": prepared_paths[i],
                "end_img": None,
                "prompt": clip_prompt,
                "seed": args.seed + clip_num * 101 + (int(time.time()) % 10000 if clip_num in regen_set else 0),
            })

    total_clips = len(clip_plan)
    manifest_path = work_dir / "manifest.json"

    # Load previous manifest so changing mode, dimensions, or photo order invalidates/remaps clips automatically
    prev_clips_list: List[Dict] = []
    prev_meta: Dict = {}
    if manifest_path.exists():
        try:
            prev_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            prev_meta = {
                "engine": prev_data.get("engine"),
                "mode": prev_data.get("mode"),
                "fit_mode": prev_data.get("fit_mode"),
                "show_year": prev_data.get("show_year"),
                "width": prev_data.get("width"),
                "height": prev_data.get("height"),
                "clip_seconds": prev_data.get("clip_seconds"),
            }
            prev_clips_list = list(prev_data.get("clips", []))
        except Exception:
            pass

    same_settings = (
        prev_meta.get("engine") == args.engine
        and prev_meta.get("mode") == args.mode
        and prev_meta.get("fit_mode") == args.fit_mode
        and bool(prev_meta.get("show_year")) == bool(args.show_year)
        and prev_meta.get("width") == width
        and prev_meta.get("height") == height
        and abs(float(prev_meta.get("clip_seconds") or 0) - float(args.clip_seconds)) < 0.01
    )

    prev_clips_by_idx, remapped_count = remap_cached_clips(
        clip_plan=clip_plan,
        prev_clips=prev_clips_list,
        clips_dir=clips_dir,
        default_mode=args.mode,
        same_settings=same_settings,
        force=args.force,
        regen_set=regen_set,
    )

    def clip_is_fresh(c: Dict) -> bool:
        out_clip = c["file"]
        if not (out_clip.exists() and out_clip.stat().st_size > 1024):
            return False
        # Invalidate clip if either source photo was edited/restored after the clip was rendered
        clip_mtime = out_clip.stat().st_mtime
        from_path = c.get("from_path")
        if from_path and from_path.exists() and from_path.stat().st_mtime > clip_mtime:
            return False
        to_path = c.get("to_path")
        if to_path and to_path.exists() and to_path.stat().st_mtime > clip_mtime:
            return False
        if not prev_clips_list:
            return True
        if not same_settings:
            return False
        prev = prev_clips_by_idx.get(c["index"])
        if not prev:
            return False
        if prev.get("kind") and prev.get("kind") != c.get("kind"):
            return False
        return (
            prev.get("from_photo") == c["from_photo"]
            and prev.get("to_photo") == c["to_photo"]
            and prev.get("prompt") == c["prompt"]
            and prev.get("label", "") == c.get("label", "")
        )

    def save_manifest(final_out: Optional[str] = None):
        data = {
            "engine": args.engine,
            "mode": args.mode,
            "fit_mode": args.fit_mode,
            "show_year": bool(args.show_year),
            "width": width,
            "height": height,
            "fps": fps,
            "steps": steps,
            "clip_seconds": args.clip_seconds,
            "photo_count": len(photos),
            "clip_count": total_clips,
            "output": final_out or str(output_path),
            "clips": [
                {
                    "index": c["index"],
                    "kind": c.get("kind", args.mode),
                    "skip_ai": bool(c.get("skip_ai", False)),
                    "excluded": bool(c.get("excluded", False)),
                    "filename": c["file"].name,
                    "ready": c["file"].exists() and c["file"].stat().st_size > 1024,
                    "from_photo": c["from_photo"],
                    "to_photo": c["to_photo"],
                    "label": c.get("label", ""),
                    "seed": c["seed"],
                    "prompt": c["prompt"],
                }
                for c in clip_plan
            ],
        }
        manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    if remapped_count > 0:
        print(f"[CACHE] Reused {remapped_count} existing clip(s) after photo reorder/insertion.", flush=True)
        save_manifest()

    # 3. Generate clips (with smart cache validation & selective regen)
    def ensure_prepared_for_clip(c: Dict) -> None:
        lbl = c.get("label", "")
        lbl_a, lbl_b = (lbl.split("|", 1) + [""])[:2] if "|" in lbl else (lbl, "")
        if c.get("from_path") and (not c["start_img"].exists() or c["from_path"].stat().st_mtime > c["start_img"].stat().st_mtime):
            prepare_photo(c["from_path"], c["start_img"], width, height, fit_mode=args.fit_mode, label=lbl_a or None)
        if c.get("end_img") is not None and c.get("to_path") and (not c["end_img"].exists() or c["to_path"].stat().st_mtime > c["end_img"].stat().st_mtime):
            prepare_photo(c["to_path"], c["end_img"], width, height, fit_mode=args.fit_mode, label=lbl_b or None)

    for c in clip_plan:
        idx = c["index"]
        out_clip = c["file"]
        is_excluded = bool(c.get("excluded", False))
        is_skip_ai = bool(c.get("skip_ai", False))
        already_done = clip_is_fresh(c)

        if args.assemble_only:
            # Even in assemble-only mode, render fast Ken Burns fallback if user marked a clip as Photo fixe
            if not is_excluded and is_skip_ai and not already_done:
                ensure_prepared_for_clip(c)
                desc = f"{c['from_photo']} -> {c['to_photo']}" if c["to_photo"] else c["from_photo"]
                log_progress(idx, total_clips, f"Rendering static Ken Burns fallback {idx}/{total_clips}: {desc}")
                if c.get("kind") == "kenburns_pair" and c["end_img"] is not None:
                    generate_kenburns_pair_clip(
                        c["start_img"], c["end_img"], out_clip, width, height, fps, args.clip_seconds, idx
                    )
                else:
                    generate_kenburns_clip(
                        c["start_img"], out_clip, width, height, fps, args.clip_seconds, idx
                    )
                save_manifest()
            continue

        if is_excluded and idx not in regen_set:
            log_progress(idx, total_clips, f"Skipped excluded clip {idx}/{total_clips}: {c['from_photo']}")
            continue

        should_run = args.force or (idx in regen_set) or (not already_done and not regen_set)

        if not should_run:
            log_progress(idx, total_clips, f"Cached clip {idx}/{total_clips}: {c['from_photo']}")
            continue

        desc = f"{c['from_photo']} -> {c['to_photo']}" if c["to_photo"] else c["from_photo"]
        log_progress(idx, total_clips, f"Generating clip {idx}/{total_clips} ({c.get('kind', args.mode)}): {desc}")

        t0 = time.time()
        clip_kind = c.get("kind", args.mode)
        if clip_kind == "kenburns_pair" and c["end_img"] is not None:
            generate_kenburns_pair_clip(
                c["start_img"], c["end_img"], out_clip, width, height, fps, args.clip_seconds, idx
            )
        elif clip_kind == "kenburns":
            generate_kenburns_clip(
                c["start_img"], out_clip, width, height, fps, args.clip_seconds, idx
            )
        elif clip_kind == "transition":
            generate_comfy_clip(
                workflow_transition,
                c["start_img"],
                c["end_img"],
                out_clip,
                c["prompt"],
                width,
                height,
                clip_length,
                fps,
                steps,
                c["seed"],
                args.server,
            )
        else:
            generate_comfy_clip(
                workflow_animate,
                c["start_img"],
                None,
                out_clip,
                c["prompt"],
                width,
                height,
                clip_length,
                fps,
                steps,
                c["seed"],
                args.server,
            )

        dt = time.time() - t0
        print(f"[OK] Clip {idx}/{total_clips} finished in {dt:.1f}s -> {out_clip.name}", flush=True)
        save_manifest()

    if args.no_assemble:
        save_manifest()
        print("[DONE] Clip generation complete (--no-assemble).", flush=True)
        return

    # 4. Assemble final video (skipping any excluded clips)
    excluded_count = sum(1 for c in clip_plan if c.get("excluded"))
    ready_clips = [
        c["file"]
        for c in clip_plan
        if not c.get("excluded") and c["file"].exists() and c["file"].stat().st_size > 1024
    ]
    if not ready_clips:
        print("[ERROR] No included generated clips found to assemble.", flush=True)
        sys.exit(1)

    excl_note = f" ({excluded_count} excluded)" if excluded_count else ""
    log_progress(total_clips, total_clips, f"Assembling {len(ready_clips)} clips{excl_note} with FFmpeg...")
    music_path = Path(args.music) if args.music.strip() else None

    assemble_video(
        clips=ready_clips,
        output_path=output_path,
        mode=args.mode,
        width=width,
        height=height,
        fps=fps,
        crossfade=args.crossfade,
        upscale_1080p=not args.no_upscale,
        music_path=music_path,
        title=args.title,
        subtitle=args.subtitle,
        end_title=args.end_title,
        end_subtitle=args.end_subtitle,
        work_dir=work_dir,
    )

    save_manifest(str(output_path))
    dur = get_video_duration(output_path)
    print(f"[DONE] Timelapse ready: {output_path} ({dur:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
