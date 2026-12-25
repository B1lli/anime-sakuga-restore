#!/usr/bin/env python3
"""
Generic 9:21 (1080x2520) stacked-square vertical showcase video renderer.

Outputs:
  1) Optional 1.0x real-time MP4 (--out-1x) with optional external or embedded audio.
  2) Optional 1.0x + 1.0s transition card + exact integer-repeat slow-mo MP4 (--out-slowmo),
     zero frame blending so every restored cel line can be audited frame-by-frame.
  3) Optional labeled contact sheet (--contact-sheet) for final visual QA.

Features:
  - Zero hardcoded titles, paths, fonts, or shot tables.
  - Cross-platform CJK/Latin font auto-discovery (macOS / Linux / Windows / fontconfig).
  - Automatic shot-aware salient square cropping (--shot-aware-crop) to avoid jitter.
  - Strict BT.709 tv-range H.264 output with +faststart web streaming atom placement.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_W, OUT_H = 1080, 2520
SQUARE = 1080
TOP_BAR_H = 160
MID_BAR_H = 40
MID_Y = TOP_BAR_H + SQUARE        # 1240
BOT_Y = MID_Y + MID_BAR_H         # 1280
FOOT_Y = BOT_Y + SQUARE           # 2360
BG_RGB = (11, 13, 18)             # #0B0D12
ACCENT_RGB = (52, 211, 153)       # emerald
ORIG_RGB = (255, 112, 67)         # coral

_FONT_CANDIDATES_MED = (
    # macOS
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    # Windows
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)

_FONT_CANDIDATES_LIGHT = (
    # macOS
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    # Windows
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


def _fc_match(pattern: str) -> Optional[str]:
    if not shutil.which("fc-match"):
        return None
    try:
        res = subprocess.run(["fc-match", "-f", "%{file}", pattern], capture_output=True, text=True, timeout=3)
        p = res.stdout.strip()
        if p and os.path.isfile(p):
            return p
    except Exception:
        pass
    return None


def discover_fonts() -> Tuple[Optional[str], Optional[str]]:
    """Return `(medium_font_path, light_font_path)` discovered cross-platform, or `None` if unavailable."""
    med = next((p for p in _FONT_CANDIDATES_MED if os.path.isfile(p)), None)
    if med is None:
        med = _fc_match("Noto Sans CJK SC:style=Medium") or _fc_match("sans-serif:bold")
    lgt = next((p for p in _FONT_CANDIDATES_LIGHT if os.path.isfile(p)), None)
    if lgt is None:
        lgt = _fc_match("Noto Sans CJK SC:style=Regular") or _fc_match("sans-serif:regular") or med
    if med is None:
        med = lgt
    return med, lgt


def load_font(path: Optional[str], size: int) -> ImageFont.ImageFont:
    if path and os.path.isfile(path):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def probe_media(path: str | Path) -> Dict[str, Any]:
    p = str(Path(path).resolve())
    cmd = ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", p]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v is None:
        raise RuntimeError(f"No video stream found in: {p}")
    r_fps = v.get("r_frame_rate") or v.get("avg_frame_rate") or "24/1"
    if "/" in r_fps:
        num, den = r_fps.split("/", 1)
        fps = float(num) / float(den) if float(den) else 24.0
    else:
        fps = float(r_fps)
    dur_raw = v.get("duration") or data.get("format", {}).get("duration") or "0"
    nb_raw = v.get("nb_frames")
    nb_frames = int(nb_raw) if (nb_raw and str(nb_raw).isdigit()) else None
    return {
        "path": p,
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": fps,
        "r_frame_rate": r_fps,
        "duration": float(dur_raw),
        "nb_frames": nb_frames,
        "has_audio": a is not None,
    }


def _extract_range_frames(video_path: str | Path, start_f: int, count: int) -> List[np.ndarray]:
    """Read `[start_f, start_f + count)` sequentially via OpenCV (frame-accurate)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    out: List[np.ndarray] = []
    idx = 0
    end_f = start_f + count
    while idx < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= start_f:
            out.append(frame)
        idx += 1
    cap.release()
    return out


def compute_shot_aware_crop_map(
    frames_bgr: Sequence[np.ndarray],
    start_f: int,
    hist_corr_th: float = 0.72,
    cut_mad_th: float = 28.0,
) -> Tuple[Dict[int, Tuple[int, int, str]], List[Dict[str, Any]]]:
    """
    Detect continuous camera shots within `frames_bgr` and compute one rock-steady
    horizontal square crop offset `x0` per shot (weighted by edge ink + inter-frame motion)
    so the 1:1 square window tracks action without frame-to-frame jitter.

    Returns `(crop_map, segments)` where `crop_map[frame_idx] = (x0, shot_id, seg_label)`.
    """
    n = len(frames_bgr)
    if n == 0:
        return {}, []
    h, w = frames_bgr[0].shape[:2]
    max_x0 = max(0, w - h)
    if max_x0 == 0:
        seg = [{"id": 0, "start": start_f, "end": start_f + n - 1, "x0_start": 0, "x0_end": 0, "label": "Shot 1"}]
        return {start_f + i: (0, 0, "Shot 1") for i in range(n)}, seg

    # Detect shot cuts using small HSV histogram + grayscale MAD
    small_w = min(320, w)
    small_h = max(2, int(round(h * small_w / float(w))))
    grays: List[np.ndarray] = []
    hists: List[np.ndarray] = []
    cuts = [0]
    for i, fr in enumerate(frames_bgr):
        sm = cv2.resize(fr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if i > 0:
            mad = float(np.mean(np.abs(g - grays[-1])))
            corr = float(cv2.compareHist(hists[-1], hist, cv2.HISTCMP_CORREL))
            if corr < 0.45 or (corr < hist_corr_th and mad > cut_mad_th):
                cuts.append(i)
        grays.append(g)
        hists.append(hist)
    cuts.append(n)

    # Pick one salient square center per continuous shot
    scale_x = w / float(small_w)
    crop_map: Dict[int, Tuple[int, int, str]] = {}
    segments: List[Dict[str, Any]] = []
    for sid in range(len(cuts) - 1):
        a, b = cuts[sid], cuts[sid + 1]  # [a, b)
        col_energy = np.zeros(small_w, dtype=np.float64)
        for k in range(a, b):
            gk = grays[k]
            gx = cv2.Sobel(gk, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gk, cv2.CV_32F, 0, 1, ksize=3)
            edge = np.sqrt(gx * gx + gy * gy)
            if k > a:
                mot = np.abs(gk - grays[k - 1])
                sal = edge + 2.0 * mot
            else:
                sal = edge
            # Suppress top/bottom 12% so subtitles/letterbox don't skew horizontal framing
            y0 = int(small_h * 0.12)
            y1 = max(y0 + 1, int(small_h * 0.85))
            col_energy += sal[y0:y1, :].mean(axis=0)
        total = float(col_energy.sum())
        if total > 1e-6:
            xs = np.arange(small_w, dtype=np.float64)
            cx_px = float((col_energy * xs).sum() / total) * scale_x
        else:
            cx_px = w * 0.5
        x0 = int(round(cx_px - h * 0.5))
        x0 = max(0, min(max_x0, x0))
        label = f"Shot {sid + 1}"
        segments.append({
            "id": sid,
            "start": start_f + a,
            "end": start_f + b - 1,
            "x0_start": x0,
            "x0_end": x0,
            "label": label,
        })
        for k in range(a, b):
            crop_map[start_f + k] = (x0, sid, label)
    return crop_map, segments


def build_crop_map_from_segments(
    segments: Sequence[Dict[str, Any]],
    start_f: int,
    end_f: int,
    max_x0: int,
) -> Dict[int, Tuple[int, int, str]]:
    cmap: Dict[int, Tuple[int, int, str]] = {}
    for sid, seg in enumerate(segments):
        a = int(seg["start"])
        b = int(seg["end"])
        xs = int(seg.get("x0_start", max_x0 // 2))
        xe = int(seg.get("x0_end", xs))
        label = str(seg.get("label", f"Shot {sid + 1}"))
        for fi in range(max(start_f, a), min(end_f, b) + 1):
            t = 0.0 if a == b else (fi - a) / float(b - a)
            x0 = int(round(xs + (xe - xs) * t))
            cmap[fi] = (max(0, min(max_x0, x0)), sid, label)
    for fi in range(start_f, end_f + 1):
        cmap.setdefault(fi, (max_x0 // 2, 0, "Center"))
    return cmap


def extract_square_panel(frame_bgr: np.ndarray, x0_orig: int, orig_w: int, orig_h: int) -> np.ndarray:
    """
    Extract a `1080x1080` panel aligned to `orig` horizontal crop coordinate `x0_orig`.
    Automatically scales coordinates when `enhanced` has a higher resolution (e.g., 4K vs 1080p),
    and letterboxes cleanly if the source is portrait (`h > w`).
    """
    fh, fw = frame_bgr.shape[:2]
    if orig_w >= orig_h:
        ratio_x = fw / float(max(orig_w, 1))
        sq_side = min(fh, fw)
        x0 = int(round(x0_orig * ratio_x))
        x0 = max(0, min(fw - sq_side, x0))
        y0 = (fh - sq_side) // 2
        sq = frame_bgr[y0 : y0 + sq_side, x0 : x0 + sq_side]
        interp = cv2.INTER_AREA if sq_side > SQUARE else cv2.INTER_LANCZOS4
        return cv2.resize(sq, (SQUARE, SQUARE), interpolation=interp)
    # Portrait / vertical source: fit cleanly inside square on dark background
    scale = SQUARE / float(max(fh, fw))
    nw = max(2, int(round(fw * scale)))
    nh = max(2, int(round(fh * scale)))
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    panel = np.full((SQUARE, SQUARE, 3), BG_RGB[::-1], dtype=np.uint8)
    ox = (SQUARE - nw) // 2
    oy = (SQUARE - nh) // 2
    panel[oy : oy + nh, ox : ox + nw] = resized
    return panel


def build_static_overlay(
    title: str,
    subtitle: str,
    top_label: str,
    bottom_label: str,
    mid_label: str,
    fps: float,
    font_med_path: Optional[str],
    font_lgt_path: Optional[str],
) -> Image.Image:
    ov = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    f_title = load_font(font_med_path, 40)
    f_badge = load_font(font_med_path, 24)
    f_mid = load_font(font_med_path, 23)
    f_foot = load_font(font_med_path, 25)
    f_meta = load_font(font_lgt_path, 22)

    od.rectangle([0, 0, OUT_W, 4], fill=(*ACCENT_RGB, 255))
    bb = od.textbbox((0, 0), title, font=f_title)
    od.text(((OUT_W - (bb[2] - bb[0])) // 2, 34), title, font=f_title, fill=(244, 246, 250, 255))

    od.rectangle([0, MID_Y, OUT_W, BOT_Y], fill=(*BG_RGB, 255))
    od.line([(0, TOP_BAR_H), (OUT_W, TOP_BAR_H)], fill=(45, 52, 66, 255), width=1)
    od.line([(0, MID_Y), (OUT_W, MID_Y)], fill=(52, 60, 76, 255), width=1)
    od.line([(0, BOT_Y), (OUT_W, BOT_Y)], fill=(52, 60, 76, 255), width=1)
    od.line([(0, FOOT_Y), (OUT_W, FOOT_Y)], fill=(45, 52, 66, 255), width=1)

    bb = od.textbbox((0, 0), mid_label, font=f_mid)
    od.text(
        ((OUT_W - (bb[2] - bb[0])) // 2, MID_Y + (MID_BAR_H - (bb[3] - bb[1])) // 2 - bb[1]),
        mid_label, font=f_mid, fill=(215, 222, 235, 255),
    )

    def _draw_badge(x: int, y: int, label: str, rgb: Tuple[int, int, int]) -> None:
        bb_b = od.textbbox((0, 0), label, font=f_badge)
        tw, th = bb_b[2] - bb_b[0], bb_b[3] - bb_b[1]
        px, py = 16, 9
        bw, bh = tw + px * 2 + 18, th + py * 2
        od.rounded_rectangle(
            [x, y, x + bw, y + bh], radius=11,
            fill=(11, 13, 18, 192), outline=(*rgb, 210), width=2,
        )
        od.ellipse([x + 13, y + bh // 2 - 5, x + 23, y + bh // 2 + 5], fill=(*rgb, 255))
        od.text((x + 31, y + py - bb_b[1]), label, font=f_badge, fill=(248, 250, 252, 255))

    _draw_badge(26, TOP_BAR_H + 24, top_label, ORIG_RGB)
    _draw_badge(26, BOT_Y + 24, bottom_label, ACCENT_RGB)

    bb = od.textbbox((0, 0), subtitle, font=f_foot)
    od.text(((OUT_W - (bb[2] - bb[0])) // 2, 2408), subtitle, font=f_foot, fill=(172, 185, 204, 255))
    meta = f"{OUT_W} × {OUT_H}  ·  9:21  ·  {fps:.3g} fps  ·  BT.709"
    bb = od.textbbox((0, 0), meta, font=f_meta)
    od.text(((OUT_W - (bb[2] - bb[0])) // 2, 2456), meta, font=f_meta, fill=(104, 116, 136, 255))
    return ov


def build_slowmo_card(
    start_sec: float,
    end_sec: float,
    num_frames: int,
    fps: float,
    repeat: int,
    font_med_path: Optional[str],
    font_lgt_path: Optional[str],
) -> np.ndarray:
    im = Image.new("RGB", (OUT_W, OUT_H), BG_RGB)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, OUT_W, 6], fill=ACCENT_RGB)
    f_big = load_font(font_med_path, 58)
    f_mid = load_font(font_med_path, 32)
    f_sm = load_font(font_lgt_path, 28)
    speed = 1.0 / max(1, repeat)
    rows = [
        (1140, f"{speed:.2f}× Frame-by-Frame Slow Motion", f_big, (244, 246, 250)),
        (1248, f"Exact {repeat}× frame repeat · Zero frame blending", f_mid, ACCENT_RGB),
        (1318, f"{start_sec:.2f}s – {end_sec:.2f}s  ·  {num_frames} frames  ·  {fps:.3g} fps", f_sm, (148, 160, 180)),
    ]
    for y, txt, fnt, col in rows:
        bb = d.textbbox((0, 0), txt, font=fnt)
        d.text(((OUT_W - (bb[2] - bb[0])) // 2, y), txt, font=fnt, fill=col)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _mux_audio_segment(
    silent_mp4: Path,
    audio_src: Optional[str],
    out_mp4: Path,
    start_sec: float,
    dur_1x: float,
    extra_silence_sec: float = 0.0,
) -> None:
    if not audio_src:
        shutil.move(str(silent_mp4), str(out_mp4))
        return
    with tempfile.TemporaryDirectory(prefix="showcase_aud_") as td:
        seg_aud = Path(td) / "seg.m4a"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start_sec:.6f}", "-t", f"{dur_1x:.6f}", "-i", str(audio_src),
            "-map", "0:a:0", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
            "-movflags", "+faststart", str(seg_aud),
        ], check=True)
        final_aud = seg_aud
        if extra_silence_sec > 0.0:
            full_aud = Path(td) / "full.m4a"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-i", str(seg_aud),
                "-f", "lavfi", "-t", f"{extra_silence_sec:.6f}",
                "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1[a]",
                "-map", "[a]", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                "-movflags", "+faststart", str(full_aud),
            ], check=True)
            final_aud = full_aud
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-i", str(silent_mp4), "-i", str(final_aud),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-movflags", "+faststart", "-shortest", str(out_mp4),
        ], check=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Render 9:21 (1080x2520) stacked-square before/after showcase videos.")
    ap.add_argument("--orig", required=True, help="Original source video path")
    ap.add_argument("--enhanced", required=True, help="Restored/enhanced video path")
    ap.add_argument("--start-sec", type=float, default=0.0, help="Segment start time in seconds")
    ap.add_argument("--end-sec", type=float, default=None, help="Segment end time in seconds (default: full video end)")
    ap.add_argument("--audio", default="", help="Optional external audio file (.m4a/.mp4/.wav/...); falls back to --orig audio if present")
    ap.add_argument("--out-1x", default="", help="Output path for 1.0x real-time 9:21 showcase MP4")
    ap.add_argument("--out-slowmo", default="", help="Output path for 1.0x + transition card + slow-mo MP4")
    ap.add_argument("--title", default="Anime Restoration · Before / After")
    ap.add_argument("--subtitle", default="Frame-by-frame cleanup · Temporal guards · BT.709")
    ap.add_argument("--top-label", default="ORIGINAL")
    ap.add_argument("--bottom-label", default="RESTORED")
    ap.add_argument("--mid-label", default="▲ Original    |    ▼ Restored (anime-sakuga-restore)")
    ap.add_argument("--shot-aware-crop", action="store_true", help="Auto-detect continuous shots and center each square crop on motion/ink energy")
    ap.add_argument("--crop-segments-json", default="", help="Optional JSON array of {start, end, x0_start, x0_end, label}")
    ap.add_argument("--slowmo-repeat", type=int, default=3, help="Exact integer frame repeat count for slow-mo (3 = 0.33x)")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--preset", default="slow")
    ap.add_argument("--contact-sheet", default="", help="Optional output JPG sampling up to 8 showcase frames")
    ap.add_argument("--dry-run", action="store_true", help="Inspect resolved frame range, fonts, and crop plan without encoding")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.slowmo_repeat < 1:
        raise SystemExit("ERROR: --slowmo-repeat must be >= 1")
    if not args.dry_run and not args.out_1x and not args.out_slowmo:
        raise SystemExit("ERROR: specify at least one of --out-1x or --out-slowmo (or use --dry-run).")

    font_med, font_lgt = discover_fonts()
    orig_probe = probe_media(args.orig)
    enh_probe = probe_media(args.enhanced)
    fps = float(orig_probe["fps"])
    total_orig = orig_probe["nb_frames"] or int(round(orig_probe["duration"] * fps))
    total_enh = enh_probe["nb_frames"] or int(round(enh_probe["duration"] * fps))
    total = min(total_orig, total_enh)

    start_f = max(0, int(round(args.start_sec * fps)))
    end_sec = args.end_sec if args.end_sec is not None else min(orig_probe["duration"], enh_probe["duration"])
    end_f = min(total - 1, int(round(end_sec * fps)))
    if end_f < start_f:
        raise SystemExit(f"ERROR: invalid frame range [{start_f}, {end_f}] for video with {total} frames")
    n_frames = end_f - start_f + 1

    audio_src = ""
    if args.audio:
        audio_src = str(Path(args.audio).resolve())
    elif orig_probe["has_audio"]:
        audio_src = orig_probe["path"]

    if args.dry_run:
        info = {
            "orig": orig_probe["path"],
            "enhanced": enh_probe["path"],
            "fps": round(fps, 6),
            "start_frame": start_f,
            "end_frame": end_f,
            "num_frames": n_frames,
            "audio_source": audio_src or None,
            "shot_aware_crop": bool(args.shot_aware_crop),
            "font_medium": font_med,
            "font_light": font_lgt,
            "resolution": f"{OUT_W}x{OUT_H}",
        }
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    orig_frames = _extract_range_frames(args.orig, start_f, n_frames)
    enh_frames = _extract_range_frames(args.enhanced, start_f, n_frames)
    n_actual = min(len(orig_frames), len(enh_frames))
    if n_actual == 0:
        raise RuntimeError("No frames decoded from requested range.")
    orig_frames = orig_frames[:n_actual]
    enh_frames = enh_frames[:n_actual]
    end_f = start_f + n_actual - 1

    oh, ow = orig_frames[0].shape[:2]
    max_x0 = max(0, ow - oh)
    if args.crop_segments_json:
        seg_data = json.loads(Path(args.crop_segments_json).read_text(encoding="utf-8"))
        cmap = build_crop_map_from_segments(seg_data, start_f, end_f, max_x0)
    elif args.shot_aware_crop:
        cmap, _ = compute_shot_aware_crop_map(orig_frames, start_f)
    else:
        cmap = {fi: (max_x0 // 2, 0, "Center") for fi in range(start_f, end_f + 1)}

    ov_rgba = np.array(
        build_static_overlay(
            title=args.title,
            subtitle=args.subtitle,
            top_label=args.top_label,
            bottom_label=args.bottom_label,
            mid_label=args.mid_label,
            fps=fps,
            font_med_path=font_med,
            font_lgt_path=font_lgt,
        ),
        dtype=np.uint8,
    )
    ov_bgr = ov_rgba[:, :, :3].astype(np.float32)[:, :, ::-1]
    ov_a = ov_rgba[:, :, 3:4].astype(np.float32) / 255.0
    f_sub = load_font(font_med, 26)
    base_bg = np.full((OUT_H, OUT_W, 3), BG_RGB[::-1], dtype=np.uint8)

    enc_args = [
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-c:v", "libx264", "-preset", str(args.preset), "-crf", str(args.crf),
        "-pix_fmt", "yuv420p", "-color_range", "tv",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-movflags", "+faststart",
    ]
    fps_str = orig_probe["r_frame_rate"]

    with tempfile.TemporaryDirectory(prefix="anime_showcase_") as td:
        tmp_dir = Path(td)
        tmp_1x_v = tmp_dir / "v1x.mp4"
        tmp_sl_v = tmp_dir / "vslow.mp4"
        tmp_raw = tmp_dir / "frames_1x.bin"

        p1 = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{OUT_W}x{OUT_H}", "-r", fps_str, "-i", "-", *enc_args, str(tmp_1x_v)],
            stdin=subprocess.PIPE,
        ) if args.out_1x else None
        p2 = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{OUT_W}x{OUT_H}", "-r", fps_str, "-i", "-", *enc_args, str(tmp_sl_v)],
            stdin=subprocess.PIPE,
        ) if args.out_slowmo else None

        f_bin = open(tmp_raw, "wb") if p2 is not None else None
        sheet_picks = set(np.linspace(0, n_actual - 1, min(8, n_actual), dtype=int).tolist()) if args.contact_sheet else set()
        sheet_tiles: List[Image.Image] = []

        for k in range(n_actual):
            fi = start_f + k
            x0, _sid, seg_lbl = cmap[fi]
            canvas = base_bg.copy()
            canvas[TOP_BAR_H:MID_Y, 0:OUT_W] = extract_square_panel(orig_frames[k], x0, ow, oh)
            canvas[BOT_Y:FOOT_Y, 0:OUT_W] = extract_square_panel(enh_frames[k], x0, ow, oh)
            canvas = np.clip(ov_bgr * ov_a + canvas.astype(np.float32) * (1.0 - ov_a), 0, 255).astype(np.uint8)

            pil_bar = Image.fromarray(cv2.cvtColor(canvas[90:152, 0:OUT_W], cv2.COLOR_BGR2RGB))
            bd = ImageDraw.Draw(pil_bar)
            dyn = f"{fi / fps:05.2f}s  ·  #{fi:04d}  ·  {seg_lbl}"
            bb = bd.textbbox((0, 0), dyn, font=f_sub)
            bd.text(((OUT_W - (bb[2] - bb[0])) // 2, 8), dyn, font=f_sub, fill=(154, 168, 190))
            canvas[90:152, 0:OUT_W] = cv2.cvtColor(np.array(pil_bar), cv2.COLOR_RGB2BGR)

            raw_bytes = canvas.tobytes()
            if p1 is not None and p1.stdin is not None:
                p1.stdin.write(raw_bytes)
            if p2 is not None and p2.stdin is not None:
                p2.stdin.write(raw_bytes)
            if f_bin is not None:
                f_bin.write(raw_bytes)
            if k in sheet_picks:
                sheet_tiles.append(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).resize((360, 840), Image.Resampling.LANCZOS))

        if p1 is not None and p1.stdin is not None:
            p1.stdin.close()
            if p1.wait() != 0:
                raise RuntimeError("ffmpeg 1x encode failed")
        if f_bin is not None:
            f_bin.close()
        if p2 is not None and p2.stdin is not None:
            card_bgr = build_slowmo_card(start_f / fps, end_f / fps, n_actual, fps, args.slowmo_repeat, font_med, font_lgt)
            card_frames = max(1, int(round(fps)))
            cb = card_bgr.tobytes()
            for _ in range(card_frames):
                p2.stdin.write(cb)
            fsize = OUT_W * OUT_H * 3
            with open(tmp_raw, "rb") as fb:
                for _ in range(n_actual):
                    raw_f = fb.read(fsize)
                    for _ in range(args.slowmo_repeat):
                        p2.stdin.write(raw_f)
            p2.stdin.close()
            if p2.wait() != 0:
                raise RuntimeError("ffmpeg slowmo encode failed")

        dur_1x = n_actual / fps
        if args.out_1x:
            _mux_audio_segment(tmp_1x_v, audio_src or None, Path(args.out_1x).resolve(), start_f / fps, dur_1x)
        if args.out_slowmo:
            card_frames = max(1, int(round(fps)))
            tail_silence = (card_frames + n_actual * args.slowmo_repeat) / fps
            _mux_audio_segment(tmp_sl_v, audio_src or None, Path(args.out_slowmo).resolve(), start_f / fps, dur_1x, extra_silence_sec=tail_silence)

        if args.contact_sheet and sheet_tiles:
            cols = min(4, len(sheet_tiles))
            rows = (len(sheet_tiles) + cols - 1) // cols
            qa = Image.new("RGB", (cols * 360, rows * 840), (10, 12, 16))
            for idx_t, tile in enumerate(sheet_tiles):
                qa.paste(tile, ((idx_t % cols) * 360, (idx_t // cols) * 840))
            cp = Path(args.contact_sheet).resolve()
            cp.parent.mkdir(parents=True, exist_ok=True)
            qa.save(cp, quality=90, subsampling=0)

    print(json.dumps({
        "ok": True,
        "start_frame": start_f,
        "end_frame": end_f,
        "num_frames": n_actual,
        "out_1x": str(Path(args.out_1x).resolve()) if args.out_1x else None,
        "out_slowmo": str(Path(args.out_slowmo).resolve()) if args.out_slowmo else None,
        "contact_sheet": str(Path(args.contact_sheet).resolve()) if args.contact_sheet else None,
        "audio_source": audio_src or None,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
