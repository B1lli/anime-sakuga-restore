#!/usr/bin/env python3
"""
Visual QA boards, Anime4K 1:1 4K crop comparisons, and Tier-0/1/2 side-by-side
comparison showcase video generator (1.0x real-time + 0.35x exact slow-mo).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from pipeline_core import atomic_write_json, extract_frames_single_pass, read_json, verify_temporal_invariants


TIER_STYLE = {
    "TIER2": ("TIER 2: ANATOMY DIRECTOR", (55, 200, 255)),
    "TIER1": ("TIER 1: BLUR REDRAW", (95, 240, 130)),
    "TIER0_5": ("TIER 0.5: SOFT-FOCUS SR", (255, 215, 70)),
    "TIER0_INHERIT_TIER2": ("TIER 0 -> T2 INHERITED", (130, 235, 255)),
    "TIER0_INHERIT_TIER1": ("TIER 0 -> T1 INHERITED", (140, 255, 195)),
    "TIER0": ("TIER 0: FRAME HOLD", (255, 190, 90)),
    "ORIG": ("ORIGINAL", (185, 190, 205)),
}


def build_contact_sheet(
    video_path: str | Path,
    indices: Sequence[int],
    metrics_by_idx: Dict[int, Dict[str, Any]],
    out_path: str | Path,
    title: str,
    subtitle: str = "",
    badge_map: Optional[Dict[int, Tuple[str, Tuple[int, int, int]]]] = None,
    cols: int = 4,
    tile_w: int = 560,
    tile_h: int = 315,
) -> Optional[str]:
    idxs = [int(i) for i in indices if int(i) in metrics_by_idx]
    if not idxs:
        return None
    fmap = extract_frames_single_pass(video_path, idxs)
    rows = math.ceil(len(idxs) / cols)
    header_h = 64 if subtitle else 44
    label_h = 28
    pad = 6
    W = cols * tile_w + (cols + 1) * pad
    H = header_h + rows * (tile_h + label_h + pad) + pad
    canvas = np.full((H, W, 3), (16, 18, 24), dtype=np.uint8)
    cv2.putText(canvas, title, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 222, 100), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (14, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (195, 208, 225), 1, cv2.LINE_AA)

    for k, idx in enumerate(idxs):
        r, c = divmod(k, cols)
        x = pad + c * (tile_w + pad)
        y = header_h + pad + r * (tile_h + label_h + pad)
        im = fmap.get(idx)
        if im is None:
            continue
        tile = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        canvas[y : y + tile_h, x : x + tile_w] = tile
        m = metrics_by_idx[idx]
        lbl = f"#{idx} ({m['t']:.2f}s) s{m['shot_id']} hf={m['hf_rel_loc']:.2f} mad={m['motion_mad']:.1f}"
        btext, bcol = ("", (110, 120, 135))
        if badge_map and idx in badge_map:
            btext, bcol = badge_map[idx]
            lbl = f"{lbl} | {btext}"
        cv2.rectangle(canvas, (x, y + tile_h), (x + tile_w, y + tile_h + label_h), (24, 27, 35), -1)
        cv2.putText(canvas, lbl, (x + 7, y + tile_h + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bcol, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x, y), (x + tile_w - 1, y + tile_h + label_h - 1), bcol, 2 if btext else 1)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 91])
    return str(out_p.resolve())


def build_tier0_summary_sheet(
    video_path: str | Path,
    frame_map: Sequence[int],
    metrics_by_idx: Dict[int, Dict[str, Any]],
    out_path: str | Path,
    max_pairs: int = 8,
) -> Optional[str]:
    replaced = [i for i, src in enumerate(frame_map) if src != i]
    if not replaced:
        return None
    # Spread picks evenly across replaced frames, favoring largest sharpness gain
    step = max(1, len(replaced) // max_pairs)
    chosen = replaced[::step][:max_pairs]
    needed = set(chosen) | {int(frame_map[i]) for i in chosen}
    fmap = extract_frames_single_pass(video_path, needed)

    tw, th = 440, 248
    pad = 8
    header_h = 52
    bar_h = 26
    cols = 4  # 2 pairs per row
    rows = math.ceil(len(chosen) / 2)
    W = cols * tw + (cols + 1) * pad
    H = header_h + rows * (th + bar_h + pad) + pad
    canvas = np.full((H, W, 3), (14, 16, 22), dtype=np.uint8)
    cv2.putText(canvas, f"TIER-0 FRAME-HOLD AUDIT ({len(replaced)} replaced frames sampled)", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (115, 215, 255), 2, cv2.LINE_AA)

    for k, idx in enumerate(chosen):
        src = int(frame_map[idx])
        r, pair_c = divmod(k, 2)
        y = header_h + pad + r * (th + bar_h + pad)
        for sub, (fidx, tag, col) in enumerate([(idx, f"Orig Blur #{idx}", (85, 85, 235)), (src, f"Held Anchor #{src}", (95, 235, 130))]):
            x = pad + (pair_c * 2 + sub) * (tw + pad)
            im = fmap.get(fidx)
            if im is None:
                continue
            canvas[y + bar_h : y + bar_h + th, x : x + tw] = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
            m = metrics_by_idx[fidx]
            cv2.rectangle(canvas, (x, y), (x + tw, y + bar_h), (24, 27, 35), -1)
            cv2.putText(canvas, f"{tag} | hf_ratio={m['hf_ratio']:.3f}", (x + 8, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.49, col, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x, y), (x + tw - 1, y + bar_h + th - 1), col, 2)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 91])
    return str(out_p.resolve())


def select_sharp_sample_indices(
    total_frames: int,
    metrics_frames: Optional[Sequence[Dict[str, Any]]] = None,
    explicit: Optional[Sequence[int]] = None,
    count: int = 3,
) -> List[int]:
    if explicit:
        return [max(0, min(total_frames - 1, int(i))) for i in explicit]
    anchors = [int(total_frames * f) for f in (0.18, 0.50, 0.82)][:count]
    if not metrics_frames:
        return [max(0, min(total_frames - 1, a)) for a in anchors]
    picked = []
    win = max(10, total_frames // 20)
    for a in anchors:
        lo = max(0, a - win)
        hi = min(len(metrics_frames), total_frames, a + win)
        if lo >= hi:
            picked.append(max(0, min(total_frames - 1, a)))
            continue
        best = max(
            range(lo, hi),
            key=lambda i: float(metrics_frames[i].get("lap_var", 0.0)) if float(metrics_frames[i].get("luma_std", 0.0)) >= 20.0 else -1.0,
        )
        picked.append(best)
    return picked


def build_anime4k_compare_sheet(
    orig_path: str | Path,
    up_path: str | Path,
    out_img: str | Path,
    sample_indices: Optional[Sequence[int]] = None,
    metrics_frames: Optional[Sequence[Dict[str, Any]]] = None,
    mode_label: str = "A",
) -> Optional[str]:
    cap_o = cv2.VideoCapture(str(orig_path))
    cap_u = cv2.VideoCapture(str(up_path))
    total = int(min(cap_o.get(cv2.CAP_PROP_FRAME_COUNT), cap_u.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(cap_o.get(cv2.CAP_PROP_FPS) or 24.0)
    cap_o.release()
    cap_u.release()
    if total <= 0:
        return None

    chosen = select_sharp_sample_indices(total, metrics_frames=metrics_frames, explicit=sample_indices, count=3)
    fmap_o = extract_frames_single_pass(orig_path, chosen)
    fmap_u = extract_frames_single_pass(up_path, chosen)

    rows = []
    crop_w, crop_h = 960, 540
    bar = 42
    for idx in chosen:
        fo, fu = fmap_o.get(idx), fmap_u.get(idx)
        if fo is None or fu is None:
            continue
        uh, uw = fu.shape[:2]
        cw = min(crop_w, uw)
        ch = min(crop_h, uh)
        fo_up = cv2.resize(fo, (uw, uh), interpolation=cv2.INTER_CUBIC)
        x0 = (uw - cw) // 2
        y0 = max(0, (uh - ch) // 2 - int(uh * 0.05))
        co = fo_up[y0 : y0 + ch, x0 : x0 + cw]
        cu = fu[y0 : y0 + ch, x0 : x0 + cw]

        def lap_score(im: np.ndarray) -> float:
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
            return float(cv2.Laplacian(g, cv2.CV_32F, ksize=3).var())

        so, su = lap_score(co), lap_score(cu)
        canvas = np.zeros((ch + bar, cw * 2, 3), dtype=np.uint8)
        canvas[bar:, :cw] = co
        canvas[bar:, cw:] = cu
        cv2.line(canvas, (cw, 0), (cw, ch + bar), (0, 235, 255), 2)
        cv2.putText(
            canvas,
            f"Input Bicubic -> {uw}x{uh} (1:1 Crop) | #{idx} ({idx/fps:.2f}s) | LapVar={so:.1f}",
            (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 224, 232), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Anime4K Mode {mode_label} ({uw}x{uh} 1:1 Crop) | LapVar={su:.1f} ({su/(so+1e-6):.2f}x crispness)",
            (cw + 14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (95, 255, 135), 1, cv2.LINE_AA,
        )
        rows.append(canvas)

    if not rows:
        return None
    out_p = Path(out_img)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return str(out_p.resolve())


def build_comparison_video(
    orig_video: str | Path,
    final_video: str | Path,
    splice_plan: Sequence[Dict[str, Any]],
    out_mp4: str | Path,
    preview_jpg: Optional[str | Path] = None,
    fps_str: str = "24/1",
    fps_float: float = 24.0,
    focus_frames: Optional[Sequence[int]] = None,
    radius: int = 5,
    loops_1x: int = 2,
    loops_slow: int = 2,
    slow_factor: float = 0.35,
) -> Dict[str, Any]:
    """
    Build a side-by-side Original vs Final showcase reel at 1.0x real-time + 0.35x slow-mo
    with color-coded Tier-0 / Tier-1 / Tier-2 / Inherited badges.
    """
    n = len(splice_plan)
    if focus_frames:
        events = [int(i) for i in focus_frames if 0 <= int(i) < n]
    else:
        t2 = [e["out_idx"] for e in splice_plan if e["tag"] == "TIER2"]
        t1 = [e["out_idx"] for e in splice_plan if e["tag"] == "TIER1"]
        t0 = [e["out_idx"] for e in splice_plan if e["tag"] == "TIER0"]
        t0_pick = []
        if t0:
            step = max(1, len(t0) // 2)
            t0_pick = t0[::step][:2]
        events = sorted(set(t2 + t1 + t0_pick))
    if not events:
        raise ValueError("No events selected for comparison showcase video.")

    # Compute union of frames to extract in one sequential pass per video
    windows: List[Tuple[int, int, int]] = [(ev, max(0, ev - radius), min(n - 1, ev + radius)) for ev in events]
    needed = set()
    for _, lo, hi in windows:
        needed.update(range(lo, hi + 1))

    orig_map = extract_frames_single_pass(orig_video, needed)
    final_map = extract_frames_single_pass(final_video, needed)

    pw, ph = 800, 450
    top_h = 84
    W, H = pw * 2, top_h + ph
    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", fps_str, "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-movflags", "+faststart", str(out_p),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None

    def make_panel(bgr: np.ndarray, title: str, tag: str, is_focus: bool) -> np.ndarray:
        _, col = TIER_STYLE.get(tag, TIER_STYLE["ORIG"])
        p = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.rectangle(p, (10, 10), (min(pw - 10, 14 + len(title) * 11), 40), (14, 16, 22), -1)
        cv2.putText(p, title, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 245, 250), 1, cv2.LINE_AA)
        if tag != "ORIG":
            thickness = 5 if is_focus else 2
            cv2.rectangle(p, (0, 0), (pw - 1, ph - 1), col, thickness)
        return p

    def make_frame(idx: int, ev: int, speed_txt: str, loop_txt: str) -> np.ndarray:
        entry = splice_plan[idx]
        tag = entry["tag"]
        badge_txt, badge_col = TIER_STYLE.get(tag, TIER_STYLE["ORIG"])
        is_focus = (idx == ev)
        canvas = np.full((H, W, 3), (14, 16, 22), dtype=np.uint8)
        cv2.putText(
            canvas,
            f"EVENT #{ev} ({ev/fps_float:.2f}s)  |  Frame #{idx}  |  {speed_txt} ({loop_txt})",
            (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 248), 2, cv2.LINE_AA,
        )
        if entry.get("inherited_from") is not None:
            verb = "inherited from" if tag.startswith("TIER0_INHERIT") else "held from"
            inh = f" ({verb} #{entry['inherited_from']})"
        else:
            inh = ""
        # Badge pill
        pill = f"{badge_txt}{inh}"
        cv2.rectangle(canvas, (18, 44), (min(W - 18, 38 + len(pill) * 12), 74), (28, 32, 42), -1)
        cv2.rectangle(canvas, (18, 44), (min(W - 18, 38 + len(pill) * 12), 74), badge_col, 2)
        cv2.putText(canvas, pill, (28, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.56, badge_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, "Two-Tier Pipeline: Tier 2 > Tier 1 > Tier 0 (inherit) > Orig", (W - 565, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (175, 188, 208), 1, cv2.LINE_AA)

        left = make_panel(orig_map[idx], "LEFT: Original Source", "ORIG", False)
        right = make_panel(final_map[idx], f"RIGHT: Refined [{badge_txt}]", tag, is_focus)
        canvas[top_h : top_h + ph, 0:pw] = left
        canvas[top_h : top_h + ph, pw : 2 * pw] = right
        cv2.line(canvas, (pw, top_h), (pw, H), (255, 255, 255), 2)
        return canvas

    def write_card(line1: str, line2: str, color: Tuple[int, int, int], count: int = 12) -> int:
        card = np.full((H, W, 3), (12, 14, 20), dtype=np.uint8)
        cv2.putText(card, line1, (90, H // 2 - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.05, color, 2, cv2.LINE_AA)
        cv2.putText(card, line2, (90, H // 2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (210, 220, 235), 1, cv2.LINE_AA)
        raw = card.tobytes()
        for _ in range(count):
            proc.stdin.write(raw)
        return count

    total_written = 0
    preview_tiles = []
    for ev, lo, hi in windows:
        ev_tag = splice_plan[ev]["tag"]
        ev_lbl, ev_col = TIER_STYLE.get(ev_tag, TIER_STYLE["ORIG"])
        total_written += write_card(
            f"Frame #{ev} ({ev/fps_float:.2f}s) — {ev_lbl}",
            f"Window #{lo}..#{hi}  |  1.0x Real-Time ({loops_1x}x) -> {slow_factor:.2f}x Slow-Mo ({loops_slow}x)",
            ev_col, count=12,
        )
        seq = [idx for idx in range(lo, hi + 1) if idx in orig_map and idx in final_map]
        for lp in range(1, loops_1x + 1):
            for idx in seq:
                fr = make_frame(idx, ev, f"1.0x ({fps_float:.0f}fps)", f"Loop {lp}/{loops_1x}")
                proc.stdin.write(fr.tobytes())
                total_written += 1
        for lp in range(1, loops_slow + 1):
            acc = 0.0
            for idx in seq:
                fr = make_frame(idx, ev, f"{slow_factor:.2f}x SLOW-MO", f"Loop {lp}/{loops_slow}")
                acc += 1.0 / slow_factor
                reps = max(1, int(round(acc)))
                acc -= reps
                raw = fr.tobytes()
                for _ in range(reps):
                    proc.stdin.write(raw)
                    total_written += 1
        if ev in orig_map and ev in final_map:
            snap = make_frame(ev, ev, "SNAPSHOT", ev_lbl)
            preview_tiles.append(cv2.resize(snap, (960, int(960 * H / W)), interpolation=cv2.INTER_AREA))

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg compare encode failed:\n{err[-800:]}")

    saved_preview = None
    if preview_jpg and preview_tiles:
        pp = Path(preview_jpg)
        pp.parent.mkdir(parents=True, exist_ok=True)
        # Arrange snapshots into 2 columns
        if len(preview_tiles) % 2 == 1:
            preview_tiles.append(np.full_like(preview_tiles[0], (14, 16, 22)))
        rows = [np.hstack(preview_tiles[i : i + 2]) for i in range(0, len(preview_tiles), 2)]
        cv2.imwrite(str(pp), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        saved_preview = str(pp.resolve())

    return {
        "video": str(out_p.resolve()),
        "preview_jpg": saved_preview,
        "events": [{"frame_idx": ev, "tag": splice_plan[ev]["tag"]} for ev in events],
        "output_frames": total_written,
        "duration_sec": round(total_written / fps_float, 3),
    }


def _extract_src_indices_from_plan(plan_data: Any) -> Tuple[Optional[List[int]], Optional[List[int]]]:
    """Accept splice_manifest.json, fix_report.json/tier0_report.json, or splice_v2_manifest.json."""
    if not isinstance(plan_data, dict):
        return None, None
    shot_ids = None
    if isinstance(plan_data.get("shot_ids"), list):
        shot_ids = [int(x) for x in plan_data["shot_ids"]]
    elif isinstance(plan_data.get("frames"), list) and plan_data["frames"] and "shot_id" in plan_data["frames"][0]:
        shot_ids = [int(f["shot_id"]) for f in plan_data["frames"]]

    if isinstance(plan_data.get("plan"), list) and plan_data["plan"]:
        ordered = sorted(plan_data["plan"], key=lambda e: int(e.get("out_idx", 0)))
        return [int(e["src_idx"]) for e in ordered], shot_ids
    if isinstance(plan_data.get("frame_map"), list):
        return [int(x) for x in plan_data["frame_map"]], shot_ids
    if isinstance(plan_data.get("resolved_src_idx"), list):
        out = []
        for x in plan_data["resolved_src_idx"]:
            out.append(int(x[1]) if isinstance(x, (list, tuple)) else int(x))
        return out, shot_ids
    return None, shot_ids


def scan_video_freezes(
    orig_video: str | Path,
    final_video: str | Path,
    orig_mad_th: float = 2.0,
    out_mad_th: float = 0.5,
    min_freeze_frames: int = 4,
    analyze_width: int = 480,
) -> Dict[str, Any]:
    """
    Scan output video vs original video frame-by-frame to catch pipeline-introduced freezes.

    A pipeline-introduced freeze pair satisfies:
      orig_adjacent_MAD >= orig_mad_th  AND  final_adjacent_MAD < out_mad_th.
    Any contiguous run of >= min_freeze_frames identical frames (>= min_freeze_frames - 1
    adjacent frozen pairs) fails the delivery gate with exact frame indices and timestamps.
    """
    if min_freeze_frames < 2:
        raise ValueError(f"min_freeze_frames must be >= 2, got {min_freeze_frames}")
    cap_o = cv2.VideoCapture(str(orig_video))
    cap_f = cv2.VideoCapture(str(final_video))
    if not cap_o.isOpened():
        raise RuntimeError(f"Failed to open original video: {orig_video}")
    if not cap_f.isOpened():
        cap_o.release()
        raise RuntimeError(f"Failed to open final video: {final_video}")

    fps = float(cap_o.get(cv2.CAP_PROP_FPS) or cap_f.get(cv2.CAP_PROP_FPS) or 24.0)
    prev_og: Optional[np.ndarray] = None
    prev_fg: Optional[np.ndarray] = None
    aw: Optional[int] = None
    ah: Optional[int] = None
    n_orig = 0
    n_final = 0
    min_pairs = min_freeze_frames - 1

    # Strict pipeline-introduced freeze run (every pair has orig_mad >= orig_mad_th and out_mad < out_mad_th)
    introduced_freezes: List[Dict[str, Any]] = []
    cur_pairs: List[Tuple[int, float, float]] = []

    # Advisory warning run (out_mad < out_mad_th for >= min_freeze_frames where >=1 pair had orig_mad >= orig_mad_th)
    extended_freezes: List[Dict[str, Any]] = []
    ext_pairs: List[Tuple[int, float, float]] = []

    def flush_run(buf: List[Tuple[int, float, float]], dest: List[Dict[str, Any]], require_any_orig_motion: bool = False) -> None:
        if len(buf) >= min_pairs:
            omads = [x[1] for x in buf]
            fmads = [x[2] for x in buf]
            if require_any_orig_motion and max(omads) < orig_mad_th:
                return
            start_f = buf[0][0] - 1
            end_f = buf[-1][0]
            dest.append({
                "start_frame": int(start_f),
                "end_frame": int(end_f),
                "num_frames": int(end_f - start_f + 1),
                "start_sec": round(start_f / fps, 3),
                "end_sec": round(end_f / fps, 3),
                "orig_mad_min": round(min(omads), 3),
                "orig_mad_mean": round(float(np.mean(omads)), 3),
                "orig_mad_max": round(max(omads), 3),
                "out_mad_mean": round(float(np.mean(fmads)), 3),
                "out_mad_max": round(max(fmads), 3),
            })

    idx = 0
    while True:
        ok_o, fo = cap_o.read()
        ok_f, ff = cap_f.read()
        if ok_o:
            n_orig += 1
        if ok_f:
            n_final += 1
        if not (ok_o and ok_f):
            # Finish draining counts if lengths differ
            while ok_o:
                ok_o, _ = cap_o.read()
                if ok_o:
                    n_orig += 1
            while ok_f:
                ok_f, _ = cap_f.read()
                if ok_f:
                    n_final += 1
            break

        if aw is None or ah is None:
            oh, ow = fo.shape[:2]
            if ow > analyze_width and analyze_width > 0:
                aw = int(analyze_width)
                ah = max(2, int(round(oh * (aw / float(ow)))))
            else:
                aw, ah = ow, oh

        og = cv2.cvtColor(cv2.resize(fo, (aw, ah), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        fg = cv2.cvtColor(cv2.resize(ff, (aw, ah), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_og is not None and prev_fg is not None:
            omad = float(np.mean(np.abs(og - prev_og)))
            fmad = float(np.mean(np.abs(fg - prev_fg)))
            if omad >= orig_mad_th and fmad < out_mad_th:
                cur_pairs.append((idx, omad, fmad))
            else:
                flush_run(cur_pairs, introduced_freezes)
                cur_pairs = []

            if fmad < out_mad_th:
                ext_pairs.append((idx, omad, fmad))
            else:
                flush_run(ext_pairs, extended_freezes, require_any_orig_motion=True)
                ext_pairs = []
        prev_og = og
        prev_fg = fg
        idx += 1

    flush_run(cur_pairs, introduced_freezes)
    flush_run(ext_pairs, extended_freezes, require_any_orig_motion=True)
    cap_o.release()
    cap_f.release()

    frame_count_ok = (n_orig == n_final and n_orig > 0)
    return {
        "ok": frame_count_ok and len(introduced_freezes) == 0,
        "fps": round(fps, 6),
        "orig_frames": n_orig,
        "final_frames": n_final,
        "frame_count_ok": frame_count_ok,
        "analyze_size": [aw or 0, ah or 0],
        "thresholds": {
            "orig_mad_th": float(orig_mad_th),
            "out_mad_th": float(out_mad_th),
            "min_freeze_frames": int(min_freeze_frames),
        },
        "introduced_freeze_count": len(introduced_freezes),
        "introduced_freezes": introduced_freezes,
        "extended_freeze_warnings": [
            w for w in extended_freezes
            if not any(f["start_frame"] <= w["start_frame"] and f["end_frame"] >= w["end_frame"] for f in introduced_freezes)
        ],
    }


def audit_temporal_integrity(
    orig_video: str | Path,
    final_video: str | Path,
    frame_map: Optional[Sequence[int]] = None,
    splice_plan: Optional[Sequence[Dict[str, Any]]] = None,
    shot_ids: Optional[Sequence[int]] = None,
    max_fallback_dist: int = 2,
    max_hold: int = 3,
    orig_mad_th: float = 2.0,
    out_mad_th: float = 0.5,
    min_freeze_frames: int = 4,
    analyze_width: int = 480,
    out_json: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Full post-encode temporal integrity gate combining plan invariants + orig-vs-final freeze scan."""
    src_indices: Optional[List[int]] = None
    if frame_map is not None:
        src_indices = [int(x) for x in frame_map]
    elif splice_plan is not None:
        ordered = sorted(splice_plan, key=lambda e: int(e.get("out_idx", 0)))
        src_indices = [int(e["src_idx"]) for e in ordered]

    plan_audit: Optional[Dict[str, Any]] = None
    if src_indices is not None:
        plan_audit = verify_temporal_invariants(
            src_indices, shot_ids=shot_ids, max_fallback_dist=max_fallback_dist, max_hold=max_hold
        )

    freeze_scan = scan_video_freezes(
        orig_video=orig_video,
        final_video=final_video,
        orig_mad_th=orig_mad_th,
        out_mad_th=out_mad_th,
        min_freeze_frames=min_freeze_frames,
        analyze_width=analyze_width,
    )

    failures: List[str] = []
    if not freeze_scan["frame_count_ok"]:
        failures.append(f"frame_count_mismatch(orig={freeze_scan['orig_frames']}, final={freeze_scan['final_frames']})")
    for fr in freeze_scan["introduced_freezes"]:
        failures.append(
            f"pipeline_freeze #{fr['start_frame']:04d}-#{fr['end_frame']:04d} "
            f"({fr['start_sec']:.2f}s-{fr['end_sec']:.2f}s, {fr['num_frames']}f, "
            f"orig_mad_min={fr['orig_mad_min']:.2f}, out_mad_max={fr['out_mad_max']:.2f})"
        )
    if plan_audit is not None and not plan_audit["ok"]:
        if plan_audit["out_of_range_violations"] > 0:
            failures.append(f"out_of_range={plan_audit['out_of_range_violations']} samples={plan_audit['details']['out_of_range'][:5]}")
        if plan_audit["cross_cut_violations"] > 0:
            failures.append(f"cross_cut={plan_audit['cross_cut_violations']} samples={plan_audit['details']['cross_cut'][:5]}")
        if plan_audit["max_dist_violations"] > 0:
            failures.append(
                f"max_abs_offset={plan_audit['max_abs_offset']}>{max_fallback_dist} "
                f"violations={plan_audit['max_dist_violations']} samples={plan_audit['details']['over_dist'][:5]}"
            )
        if plan_audit["mono_violations"] > 0:
            failures.append(f"mono_violations={plan_audit['mono_violations']} samples={plan_audit['details']['mono'][:5]}")
        if plan_audit["hold_violations"] > 0:
            failures.append(
                f"max_syn_run={plan_audit['max_syn_run']}>{max_hold} "
                f"violations={plan_audit['hold_violations']} samples={plan_audit['details']['hold'][:5]}"
            )

    report = {
        "ok": len(failures) == 0,
        "orig_video": str(Path(orig_video).resolve()),
        "final_video": str(Path(final_video).resolve()),
        "plan_audit": plan_audit,
        "freeze_scan": freeze_scan,
        "failures": failures,
    }
    if out_json:
        atomic_write_json(out_json, report)
    return report


def quarantine_frame_maps(
    quarantine_keys: Sequence[int],
    *maps: Dict[int, Any],
) -> Tuple[List[Dict[int, Any]], List[int]]:
    """
    Exclude suspected/leaked AI frame keys strictly at splice time without deleting
    or modifying any generated PNG files on disk.
    """
    qset = {int(k) for k in quarantine_keys}
    removed: set[int] = set()
    cleaned: List[Dict[int, Any]] = []
    for mp in maps:
        new_mp: Dict[int, Any] = {}
        for k, v in mp.items():
            ik = int(k)
            if ik in qset:
                removed.add(ik)
            else:
                new_mp[ik] = v
        cleaned.append(new_mp)
    return cleaned, sorted(removed)


def scan_cross_cut_leaks(
    orig_source: str | Path | Dict[int, np.ndarray],
    ai_frame_paths: Dict[int, str | Path | np.ndarray],
    shot_ids: Sequence[int],
    mad_vs_target_th: float = 28.0,
    mad_ratio_th: float = 0.85,
    min_cut_diff_mad: float = 18.0,
    lookahead: int = 8,
    analyze_width: int = 320,
) -> Dict[str, Any]:
    """
    Detect cross-cut `next_sharp` / `prev_sharp` leaks where an AI-redrawn frame
    resembles an adjacent shot's boundary frame much more closely than its own
    target original frame.

    Accepts either a video path (single-pass decode) or an in-memory `{idx: bgr}`
    dict for `orig_source`, and `{idx: image_path_or_bgr}` for `ai_frame_paths`.
    Never mutates or deletes any files on disk.
    """
    n = len(shot_ids)
    if not ai_frame_paths:
        return {
            "scanned_count": 0,
            "suspect_count": 0,
            "suspect_frames": [],
            "items": [],
        }

    # Precompute candidate neighbor-shot boundary frame(s) for each AI target index
    targets_sorted = sorted(int(k) for k in ai_frame_paths.keys() if 0 <= int(k) < n)
    neighbor_map: Dict[int, List[Tuple[str, int]]] = {}
    needed_orig: set[int] = set(targets_sorted)
    for i in targets_sorted:
        sid = int(shot_ids[i])
        cands: List[Tuple[str, int]] = []
        # Immediate next shot start within `lookahead` frames
        for j in range(i + 1, min(n, i + lookahead + 1)):
            if int(shot_ids[j]) != sid:
                cands.append(("next_shot", j))
                needed_orig.add(j)
                break
        # Immediate previous shot end within `lookahead` frames
        for j in range(i - 1, max(-1, i - lookahead - 1), -1):
            if int(shot_ids[j]) != sid:
                cands.append(("prev_shot", j))
                needed_orig.add(j)
                break
        neighbor_map[i] = cands

    if isinstance(orig_source, dict):
        orig_imgs = {k: orig_source[k] for k in needed_orig if k in orig_source}
    else:
        orig_imgs = extract_frames_single_pass(orig_source, needed_orig)

    def _to_small(im: np.ndarray) -> np.ndarray:
        h, w = im.shape[:2]
        if analyze_width > 0 and w > analyze_width:
            nw = int(analyze_width)
            nh = max(2, int(round(h * (nw / float(w)))))
            return cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        return im.astype(np.float32)

    def _load_small(val: str | Path | np.ndarray, ref_shape: Tuple[int, int]) -> Optional[np.ndarray]:
        im = val if isinstance(val, np.ndarray) else cv2.imread(str(val))
        if im is None:
            return None
        if im.shape[:2] != ref_shape:
            im = cv2.resize(im, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_AREA)
        return im.astype(np.float32)

    items: List[Dict[str, Any]] = []
    suspect_frames: List[int] = []
    for i in targets_sorted:
        cands = neighbor_map.get(i, [])
        if not cands or i not in orig_imgs:
            continue
        tgt_s = _to_small(orig_imgs[i])
        th, tw = tgt_s.shape[:2]
        raw_val = ai_frame_paths.get(i, ai_frame_paths.get(str(i)))  # type: ignore[arg-type]
        if raw_val is None:
            continue
        ai_s = _load_small(raw_val, (th, tw))
        if ai_s is None:
            continue

        mad_tgt = float(np.mean(np.abs(ai_s - tgt_s)))
        tgt_luma = float(np.mean(tgt_s))
        ai_luma = float(np.mean(ai_s))

        best_cand: Optional[Dict[str, Any]] = None
        for direction, nb_idx in cands:
            if nb_idx not in orig_imgs:
                continue
            nb_s = _load_small(orig_imgs[nb_idx], (th, tw))
            if nb_s is None:
                continue
            mad_cut = float(np.mean(np.abs(nb_s - tgt_s)))
            mad_nb = float(np.mean(np.abs(ai_s - nb_s)))
            ratio = mad_nb / max(mad_tgt, 1e-6)
            nb_luma = float(np.mean(nb_s))
            is_suspect = (
                mad_cut >= min_cut_diff_mad
                and mad_tgt >= mad_vs_target_th
                and ratio <= mad_ratio_th
            )
            cand_info = {
                "frame": i,
                "shot_id": int(shot_ids[i]),
                "direction": direction,
                "neighbor_frame": nb_idx,
                "neighbor_shot_id": int(shot_ids[nb_idx]),
                "mad_to_target": round(mad_tgt, 3),
                "mad_to_neighbor": round(mad_nb, 3),
                "mad_target_to_neighbor": round(mad_cut, 3),
                "mad_ratio": round(ratio, 4),
                "luma_target": round(tgt_luma, 2),
                "luma_ai": round(ai_luma, 2),
                "luma_neighbor": round(nb_luma, 2),
                "is_suspect": is_suspect,
            }
            if best_cand is None or (cand_info["is_suspect"], -cand_info["mad_ratio"]) > (best_cand["is_suspect"], -best_cand["mad_ratio"]):
                best_cand = cand_info

        if best_cand is not None:
            items.append(best_cand)
            if best_cand["is_suspect"]:
                suspect_frames.append(i)

    return {
        "scanned_count": len(items),
        "suspect_count": len(suspect_frames),
        "suspect_frames": suspect_frames,
        "thresholds": {
            "mad_vs_target_th": float(mad_vs_target_th),
            "mad_ratio_th": float(mad_ratio_th),
            "min_cut_diff_mad": float(min_cut_diff_mad),
            "lookahead": int(lookahead),
        },
        "items": items,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-render temporal freeze/jump QA gate & cross-cut leak scanner.")
    ap.add_argument("--orig", required=True, help="Original source video path")
    ap.add_argument("--final", default="", help="Rendered output video path (required unless --ai-map-json is used alone)")
    ap.add_argument("--plan", default="", help="Optional splice_manifest.json / fix_report.json / tier0_report.json / splice_v2_manifest.json")
    ap.add_argument("--metrics", default="", help="Optional metrics.json / ledger.json providing per-frame shot_id")
    ap.add_argument("--ai-map-json", default="", help="Optional JSON mapping frame_idx -> AI PNG path for cross-cut leak scan")
    ap.add_argument("--leak-mad-th", type=float, default=28.0)
    ap.add_argument("--leak-ratio-th", type=float, default=0.85)
    ap.add_argument("--max-fallback-dist", type=int, default=2)
    ap.add_argument("--max-hold", type=int, default=3)
    ap.add_argument("--orig-mad-th", type=float, default=2.0)
    ap.add_argument("--out-mad-th", type=float, default=0.5)
    ap.add_argument("--min-freeze-frames", type=int, default=4)
    ap.add_argument("--analyze-width", type=int, default=480)
    ap.add_argument("--out-json", default="", help="Optional path to save full JSON audit report")
    args = ap.parse_args()

    frame_map = None
    shot_ids = None
    if args.plan:
        frame_map, shot_ids = _extract_src_indices_from_plan(read_json(args.plan))
    if args.metrics:
        mdata = read_json(args.metrics)
        if isinstance(mdata.get("frames"), list) and mdata["frames"] and "shot_id" in mdata["frames"][0]:
            shot_ids = [int(f["shot_id"]) for f in mdata["frames"]]

    if args.ai_map_json and not args.final:
        if shot_ids is None:
            raise SystemExit("ERROR: --metrics or --plan with shot_ids is required for --ai-map-json leak scan.")
        raw_map = read_json(args.ai_map_json)
        ai_map = {int(k): str(v) for k, v in raw_map.items()}
        leak_rep = scan_cross_cut_leaks(
            orig_source=args.orig,
            ai_frame_paths=ai_map,
            shot_ids=shot_ids,
            mad_vs_target_th=args.leak_mad_th,
            mad_ratio_th=args.leak_ratio_th,
        )
        if args.out_json:
            atomic_write_json(args.out_json, leak_rep)
        print(json.dumps({
            "scanned_count": leak_rep["scanned_count"],
            "suspect_count": leak_rep["suspect_count"],
            "suspect_frames": leak_rep["suspect_frames"],
        }, indent=2, ensure_ascii=False))
        if leak_rep["suspect_count"] > 0:
            raise SystemExit(1)
        return

    if not args.final:
        raise SystemExit("ERROR: --final is required for temporal integrity QA.")

    report = audit_temporal_integrity(
        orig_video=args.orig,
        final_video=args.final,
        frame_map=frame_map,
        shot_ids=shot_ids,
        max_fallback_dist=args.max_fallback_dist,
        max_hold=args.max_hold,
        orig_mad_th=args.orig_mad_th,
        out_mad_th=args.out_mad_th,
        min_freeze_frames=args.min_freeze_frames,
        analyze_width=args.analyze_width,
        out_json=args.out_json or None,
    )
    print(json.dumps({
        "ok": report["ok"],
        "orig_frames": report["freeze_scan"]["orig_frames"],
        "final_frames": report["freeze_scan"]["final_frames"],
        "introduced_freeze_count": report["freeze_scan"]["introduced_freeze_count"],
        "extended_freeze_warnings": len(report["freeze_scan"]["extended_freeze_warnings"]),
        "plan_audit_ok": report["plan_audit"]["ok"] if report["plan_audit"] else None,
        "max_abs_offset": report["plan_audit"]["max_abs_offset"] if report["plan_audit"] else None,
        "mono_violations": report["plan_audit"]["mono_violations"] if report["plan_audit"] else None,
        "max_syn_run": report["plan_audit"]["max_syn_run"] if report["plan_audit"] else None,
        "failures": report["failures"],
    }, indent=2, ensure_ascii=False))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
