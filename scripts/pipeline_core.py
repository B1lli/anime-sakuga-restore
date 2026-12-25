#!/usr/bin/env python3
"""
Core utilities for the production two-tier AI video refinement pipeline:
- Atomic JSON IO and file fingerprinting
- PipelineState checkpoint/resume state machine
- ffprobe inspection & exact frame/duration/audio parity checks
- Single-pass frame extraction
- Anime style heuristic estimation
- Shot-cut refinement, blur detection, Tier-0 replacement mapping
- Priority splice resolution (Tier 2 > Tier 1 > Tier 0 w/ anchor inheritance > Orig)
"""

from __future__ import annotations

from collections import Counter
import datetime as dt
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


PIPELINE_VERSION = "1.1.0"


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def atomic_write_json(path: str | Path, payload: Any, indent: int = 2) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def file_fingerprint(path: str | Path) -> Dict[str, Any]:
    p = Path(path).resolve()
    if not p.exists():
        return {"path": str(p), "exists": False}
    st = p.stat()
    return {
        "path": str(p),
        "exists": True,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }


def hash_payload(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def parse_rational(rate_str: str) -> float:
    if not rate_str:
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f else 0.0
    return float(rate_str)


def probe_video(path: str | Path, count_packets: bool = True) -> Dict[str, Any]:
    p = str(Path(path).resolve())
    cmd = [
        "ffprobe", "-v", "error",
        "-show_format", "-show_streams",
        "-of", "json", p,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in: {p}")
    a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)

    r_fps = v_stream.get("r_frame_rate") or v_stream.get("avg_frame_rate") or "24/1"
    avg_fps = v_stream.get("avg_frame_rate") or r_fps
    fps_val = parse_rational(r_fps)
    dur_raw = v_stream.get("duration") or data.get("format", {}).get("duration") or "0"
    duration = float(dur_raw)

    nb_frames_raw = v_stream.get("nb_frames")
    nb_frames = int(nb_frames_raw) if (nb_frames_raw and str(nb_frames_raw).isdigit()) else None

    if nb_frames is None and count_packets:
        pcmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_packets", "-show_entries", "stream=nb_read_packets",
            "-of", "csv=p=0", p,
        ]
        pres = subprocess.run(pcmd, capture_output=True, text=True)
        txt = pres.stdout.strip().splitlines()
        if txt and txt[0].strip().isdigit():
            nb_frames = int(txt[0].strip())

    return {
        "path": p,
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "codec": v_stream.get("codec_name", ""),
        "pix_fmt": v_stream.get("pix_fmt", ""),
        "r_frame_rate": r_fps,
        "avg_frame_rate": avg_fps,
        "fps": fps_val,
        "duration": round(duration, 6),
        "nb_frames": nb_frames,
        "color_space": v_stream.get("color_space", ""),
        "color_primaries": v_stream.get("color_primaries", ""),
        "color_transfer": v_stream.get("color_transfer", ""),
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name", "") if a_stream else None,
        "size_bytes": int(data.get("format", {}).get("size") or os.path.getsize(p)),
    }


def probe_audio_stream(path: str | Path) -> Dict[str, Any]:
    """Inspect the first audio stream in a media file via ffprobe."""
    p = str(Path(path).resolve())
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_format", "-show_streams",
        "-of", "json", p,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise RuntimeError(f"No audio stream found in: {p}")
    a_stream = streams[0]
    dur_raw = a_stream.get("duration") or data.get("format", {}).get("duration") or "0"
    codec = str(a_stream.get("codec_name", "")).lower()
    return {
        "path": p,
        "codec": codec,
        "sample_rate": int(a_stream.get("sample_rate") or 0),
        "channels": int(a_stream.get("channels") or 0),
        "channel_layout": str(a_stream.get("channel_layout") or ""),
        "duration": round(float(dur_raw), 6),
        "bit_rate": int(a_stream.get("bit_rate") or 0),
    }


def build_audio_mux_command(
    video_path: str | Path,
    audio_source: str | Path,
    out_path: str | Path,
    audio_codec: str,
    ffmpeg_bin: str = "ffmpeg",
    aac_bitrate: str = "256k",
) -> List[str]:
    """
    Build ffmpeg command to mux an external audio track onto a video stream.
    Uses lossless `-c:a copy` when the source audio codec is AAC; otherwise
    transcodes cleanly to AAC at `aac_bitrate` (default 256k).
    """
    codec_norm = (audio_codec or "").strip().lower()
    audio_args = ["-c:a", "copy"] if codec_norm == "aac" else ["-c:a", "aac", "-b:a", aac_bitrate]
    return [
        ffmpeg_bin, "-y",
        "-i", str(video_path),
        "-i", str(audio_source),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        *audio_args,
        "-movflags", "+faststart",
        "-shortest",
        str(out_path),
    ]


def remux_external_audio(
    video_path: str | Path,
    audio_source: str | Path,
    out_path: str | Path,
    max_input_drift_sec: float = 1.0,
    max_av_diff_sec: float = 0.1,
    aac_bitrate: str = "256k",
    allow_audio_trim: bool = False,
) -> Dict[str, Any]:
    """
    Losslessly remux an external audio track (e.g., .m4a or another container when the
    source video is a silent .m4s stream) onto an encoded video file.

    Validates input duration alignment before muxing, copies AAC streams verbatim
    (or encodes non-AAC streams to AAC 256k), writes `+faststart`, and verifies
    with ffprobe that final audio/video duration delta is strictly `< max_av_diff_sec`.
    """
    v_probe = probe_video(video_path, count_packets=False)
    a_probe = probe_audio_stream(audio_source)
    input_drift = abs(float(a_probe["duration"]) - float(v_probe["duration"]))
    if not allow_audio_trim and input_drift > max_input_drift_sec:
        raise ValueError(
            f"External audio duration mismatch: video={v_probe['duration']:.3f}s "
            f"vs audio={a_probe['duration']:.3f}s (diff={input_drift:.3f}s > {max_input_drift_sec:.3f}s). "
            f"Pass allow_audio_trim=True / --allow-audio-trim to override."
        )

    out_p = Path(out_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_audio_mux_command(
        video_path=video_path,
        audio_source=audio_source,
        out_path=out_p,
        audio_codec=a_probe["codec"],
        aac_bitrate=aac_bitrate,
    )
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg external audio mux failed:\n{res.stderr[-1000:]}")

    out_v = probe_video(out_p, count_packets=False)
    out_a = probe_audio_stream(out_p)
    av_diff = abs(float(out_v["duration"]) - float(out_a["duration"]))
    if av_diff >= max_av_diff_sec:
        raise RuntimeError(
            f"Post-mux A/V sync check FAILED: video={out_v['duration']:.6f}s "
            f"vs audio={out_a['duration']:.6f}s (diff={av_diff:.6f}s >= {max_av_diff_sec:.3f}s)"
        )
    return {
        "ok": True,
        "output_path": str(out_p),
        "audio_source": a_probe["path"],
        "input_audio_codec": a_probe["codec"],
        "audio_mode": "copy" if a_probe["codec"] == "aac" else f"aac_{aac_bitrate}",
        "input_duration_diff_sec": round(input_drift, 6),
        "video_duration_sec": out_v["duration"],
        "audio_duration_sec": out_a["duration"],
        "av_duration_diff_sec": round(av_diff, 6),
        "output_audio_codec": out_a["codec"],
        "sample_rate": out_a["sample_rate"],
        "channels": out_a["channels"],
        "mux_cmd": cmd,
    }


def verify_video_parity(
    ref_info: Dict[str, Any],
    out_path: str | Path,
    expect_width: Optional[int] = None,
    expect_height: Optional[int] = None,
    expect_frames: Optional[int] = None,
    expect_audio: Optional[bool] = None,
    dur_tol_sec: float = 0.08,
) -> Dict[str, Any]:
    out_info = probe_video(out_path, count_packets=True)
    tw = expect_width if expect_width is not None else ref_info["width"]
    th = expect_height if expect_height is not None else ref_info["height"]
    tf = expect_frames if expect_frames is not None else ref_info.get("nb_frames")
    ta = expect_audio if expect_audio is not None else ref_info.get("has_audio", False)

    checks = {
        "resolution_ok": (out_info["width"] == tw and out_info["height"] == th),
        "fps_ok": abs(out_info["fps"] - ref_info["fps"]) < 1e-3,
        "frame_count_ok": (tf is None or out_info["nb_frames"] == tf),
        "duration_ok": (
            True if expect_frames is not None and tf is not None and ref_info["fps"] > 0
            and abs(out_info["duration"] - (tf / ref_info["fps"])) <= dur_tol_sec
            else abs(out_info["duration"] - ref_info["duration"]) <= dur_tol_sec
        ),
        "audio_ok": (out_info["has_audio"] == ta),
        "bt709_tagged": (out_info.get("color_space") == "bt709"),
    }
    return {
        "ok": checks["resolution_ok"] and checks["fps_ok"] and checks["frame_count_ok"] and checks["duration_ok"] and checks["audio_ok"],
        "checks": checks,
        "expected": {"width": tw, "height": th, "fps": ref_info["fps"], "nb_frames": tf, "has_audio": ta},
        "output_probe": out_info,
    }


def clamp_box(box: Sequence[int], w: int, h: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return (x1, y1, x2, y2)


def parse_box(spec: str) -> Optional[Tuple[int, int, int, int]]:
    spec = (spec or "").strip()
    if not spec:
        return None
    parts = [int(v.strip()) for v in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected x1,y1,x2,y2 box, got: {spec}")
    return (parts[0], parts[1], parts[2], parts[3])


def parse_boxes(spec: str) -> List[Tuple[int, int, int, int]]:
    if not spec or not spec.strip():
        return []
    out = []
    for part in spec.split(";"):
        b = parse_box(part)
        if b is not None:
            out.append(b)
    return out


def parse_labeled_boxes(spec: str) -> List[Dict[str, Any]]:
    if not spec or not spec.strip():
        return []
    items = []
    for k, part in enumerate(spec.split(";")):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            label, coords = part.split(":", 1)
        else:
            label, coords = f"DEFECT_{k + 1}", part
        box = parse_box(coords)
        if box is not None:
            items.append({"label": label.strip(), "box": list(box)})
    return items


def extract_frames_single_pass(video_path: str | Path, indices: Iterable[int]) -> Dict[int, np.ndarray]:
    """Frame-accurate single sequential decode pass (avoids H.264/DASH seek drift)."""
    wanted = sorted({int(i) for i in indices if int(i) >= 0})
    if not wanted:
        return {}
    wanted_set = set(wanted)
    max_idx = wanted[-1]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    out: Dict[int, np.ndarray] = {}
    idx = 0
    while idx <= max_idx:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted_set:
            out[idx] = frame
        idx += 1
    cap.release()
    return out


def build_motion_mask(target_bgr: np.ndarray, prev_bgr: np.ndarray, next_bgr: np.ndarray) -> np.ndarray:
    tg = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pg = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ng = cv2.cvtColor(next_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = np.maximum(np.abs(tg - pg), np.abs(tg - ng))
    diff_s = cv2.GaussianBlur(diff, (0, 0), 15.0)
    hi = max(25.0, float(np.percentile(diff_s, 88)))
    lo = max(8.0, float(np.percentile(diff_s, 45)))
    mask = np.clip((diff_s - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return (mask * 255.0).astype(np.uint8)


def compute_grid_sharpness(gx: np.ndarray, gy: np.ndarray, rows: int = 4, cols: int = 8) -> Tuple[float, float]:
    h, w = gx.shape
    bh, bw = h // rows, w // cols
    g2 = gx * gx + gy * gy
    vals = [
        float(g2[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw].mean())
        for r in range(rows)
        for c in range(cols)
    ]
    vals.sort(reverse=True)
    return float(np.mean(vals[:4])), float(np.median(vals))


def estimate_anime_score(bgr_small: np.ndarray) -> Dict[str, Any]:
    gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    flat_ratio = float((gmag < 12.0).mean())
    strong_edge_ratio = float((gmag > 85.0).mean())
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    sat_p75 = float(np.percentile(hsv[:, :, 1], 75))
    bilat = cv2.bilateralFilter(bgr_small, 7, 50, 50)
    micro_tex = float(np.abs(bgr_small.astype(np.float32) - bilat.astype(np.float32)).mean())

    score = 0.0
    if flat_ratio > 0.55:
        score += 0.35
    if strong_edge_ratio > 0.04:
        score += 0.25
    if micro_tex < 6.5:
        score += 0.25
    if sat_p75 > 90.0:
        score += 0.15
    return {
        "anime_heuristic_score": round(score, 3),
        "flat_ratio": round(flat_ratio, 3),
        "strong_edge_ratio": round(strong_edge_ratio, 4),
        "micro_texture_mad": round(micro_tex, 2),
        "sat_p75": round(sat_p75, 1),
    }


def recompute_shot_relative_metrics(frames: List[Dict[str, Any]], shots: List[List[int]]) -> None:
    for shot_id, (s, e) in enumerate(shots):
        shot_len = e - s + 1
        hf_arr = np.array([frames[i]["hf_ratio"] for i in range(s, e + 1)], dtype=np.float64)
        ten_arr = np.array([frames[i]["tenengrad"] for i in range(s, e + 1)], dtype=np.float64)
        top4_arr = np.array([frames[i]["top4_ten"] for i in range(s, e + 1)], dtype=np.float64)
        mz_arr = np.array([frames[i]["mz_hf_ratio"] for i in range(s, e + 1)], dtype=np.float64)
        hf_p75 = float(np.percentile(hf_arr, 75)) + 1e-6
        ten_p75 = float(np.percentile(ten_arr, 75)) + 1e-6
        top4_p75 = float(np.percentile(top4_arr, 75)) + 1e-6

        for k, i in enumerate(range(s, e + 1)):
            lo = max(0, k - 5)
            hi = min(shot_len, k + 6)
            loc_hf = float(np.percentile(hf_arr[lo:hi], 80)) + 1e-6
            loc_ten = float(np.percentile(ten_arr[lo:hi], 80)) + 1e-6
            loc_mz = float(np.percentile(mz_arr[lo:hi], 80)) + 1e-6
            frames[i]["shot_id"] = shot_id
            frames[i]["shot_len"] = shot_len
            frames[i]["is_shot_start"] = (i == s)
            frames[i]["hf_rel_shot"] = round(frames[i]["hf_ratio"] / hf_p75, 4)
            frames[i]["ten_rel_shot"] = round(frames[i]["tenengrad"] / ten_p75, 4)
            frames[i]["top4_rel_shot"] = round(frames[i]["top4_ten"] / top4_p75, 4)
            frames[i]["hf_rel_loc"] = round(frames[i]["hf_ratio"] / loc_hf, 4)
            frames[i]["ten_rel_loc"] = round(frames[i]["tenengrad"] / loc_ten, 4)
            frames[i]["mz_rel_loc"] = round(frames[i]["mz_hf_ratio"] / loc_mz, 4)


def refine_cuts(frames: List[Dict[str, Any]], recompute_rel: bool = False) -> Tuple[List[bool], List[int], List[int], List[List[int]]]:
    """Idempotently tighten shot boundaries so subtle same-palette cuts are never crossed."""
    n = len(frames)
    is_cut = [bool(m.get("is_shot_start", False)) for m in frames]
    if n > 0:
        is_cut[0] = True
    for i in range(1, n):
        if is_cut[i]:
            continue
        m = frames[i]
        if (m["hist_corr"] < 0.72 and m["motion_mad"] > 18.0) or (m["hist_corr"] < 0.45) or (m["motion_mad"] > 45.0 and m["hist_corr"] < 0.80):
            is_cut[i] = True
    for i in range(1, n - 1):
        if not is_cut[i] and frames[i]["motion_mad"] > 26.0 and frames[i - 1]["motion_mad"] < 6.0 and frames[i + 1]["motion_mad"] < 6.0:
            is_cut[i] = True

    shot_ids = [0] * n
    shots: List[List[int]] = []
    cur_s = 0
    sid = 0
    for i in range(1, n):
        if is_cut[i]:
            shots.append([cur_s, i - 1])
            sid += 1
            cur_s = i
        shot_ids[i] = sid
    if n > 0:
        shots.append([cur_s, n - 1])
    shot_lens = [shots[shot_ids[i]][1] - shots[shot_ids[i]][0] + 1 for i in range(n)]

    if recompute_rel:
        recompute_shot_relative_metrics(frames, shots)
    else:
        for i in range(n):
            frames[i]["shot_id"] = shot_ids[i]
            frames[i]["shot_len"] = shot_lens[i]
            frames[i]["is_shot_start"] = is_cut[i]
    return is_cut, shot_ids, shot_lens, shots


def detect_blur_frames(
    frames: List[Dict[str, Any]],
    is_cut: Optional[List[bool]] = None,
    shot_lens: Optional[List[int]] = None,
    hf_loc_th: float = 0.70,
    combo_th: float = 0.70,
    mot_th: float = 10.0,
    sustained_hf_th: float = 0.13,
) -> Tuple[List[bool], List[str]]:
    n = len(frames)
    if is_cut is None:
        is_cut = [bool(m["is_shot_start"]) for m in frames]
    if shot_lens is None:
        shot_lens = [int(m["shot_len"]) for m in frames]

    flagged = [False] * n
    reasons = [""] * n
    for i, m in enumerate(frames):
        if is_cut[i] or shot_lens[i] < 4 or m["luma_std"] < 14.0:
            continue
        mot_prev = m["motion_mad"]
        mot_next = frames[i + 1]["motion_mad"] if (i + 1 < n and not is_cut[i + 1]) else mot_prev
        mot = max(mot_prev, mot_next)
        if mot < mot_th:
            continue
        combo_loc = 0.50 * m["hf_rel_loc"] + 0.30 * m["ten_rel_loc"] + 0.20 * m["mz_rel_loc"]
        cond_local = (m["hf_rel_loc"] < hf_loc_th and combo_loc < combo_th)
        cond_sustained = (
            m["hf_ratio"] < sustained_hf_th
            and m["hf_rel_shot"] < 0.50
            and m["top4_rel_shot"] < 0.55
            and mot >= mot_th * 1.5
        )
        if cond_local or cond_sustained:
            flagged[i] = True
            reasons[i] = "local+sustained" if (cond_local and cond_sustained) else ("local_dip" if cond_local else "sustained_blur")
    return flagged, reasons


def resolve_dual_model_consensus(
    label_a: str,
    label_b: str,
    heuristic_sev: str = "",
    is_flat: bool = False,
    is_existing_ai: bool = False,
    recall_first: bool = True,
) -> str:
    """
    Fuse two independent vision-model frame classifications (e.g. fast + flagship).

    V2.3 32-34s parity rule (`recall_first=True`):
      - Always protect flat fades (`CLEAN`) and stylized impact frames (`IMPACT_FRAME_KEEP`).
      - Never allow one model's `CLEAN` to silently overrule another model's
        `BLUR_SUBJECT` / `BLUR_MODERATE` / `BLUR_SEVERE` / `ANATOMY_BROKEN`.
      - Preserve already-accepted AI frames unless both models flag a defect.
    """
    defect_labels = {"BLUR_SEVERE", "BLUR_SUBJECT", "BLUR_MODERATE", "ANATOMY_BROKEN"}
    la = (label_a or "CLEAN").strip().upper()
    lb = (label_b or "CLEAN").strip().upper()
    hsev = (heuristic_sev or "").strip().lower()
    a_def = la in defect_labels
    b_def = lb in defect_labels

    if is_flat:
        return "CLEAN"
    if lb == "IMPACT_FRAME_KEEP" or la == "IMPACT_FRAME_KEEP":
        if (la == "IMPACT_FRAME_KEEP" and lb == "IMPACT_FRAME_KEEP") or (
            la == "IMPACT_FRAME_KEEP" and lb == "CLEAN"
        ) or (lb == "IMPACT_FRAME_KEEP" and la == "CLEAN"):
            return "IMPACT_FRAME_KEEP"
        if lb == "IMPACT_FRAME_KEEP":
            return "IMPACT_FRAME_KEEP"

    strict_hit = (
        (a_def and b_def)
        or (hsev == "severe" and (a_def or b_def))
        or (lb in ("BLUR_SEVERE", "ANATOMY_BROKEN") and la != "IMPACT_FRAME_KEEP")
        or (la in ("BLUR_SEVERE", "ANATOMY_BROKEN") and lb != "IMPACT_FRAME_KEEP")
    )
    is_defect = strict_hit or (recall_first and (a_def or b_def))
    if not is_defect:
        return "CLEAN"
    if is_existing_ai and not (a_def and b_def):
        return "CLEAN"

    if "ANATOMY_BROKEN" in (la, lb):
        return "ANATOMY_BROKEN"
    if "BLUR_SEVERE" in (la, lb) or hsev == "severe":
        return "BLUR_SEVERE"
    if "BLUR_SUBJECT" in (la, lb):
        return "BLUR_SUBJECT"
    return "BLUR_MODERATE"


def verify_temporal_invariants(
    src_indices: Sequence[int],
    shot_ids: Optional[Sequence[int]] = None,
    max_fallback_dist: int = 2,
    max_hold: int = 3,
) -> Dict[str, Any]:
    """Non-mutating verifier for the temporal guard invariants on a frame-source map."""
    if max_fallback_dist < 0:
        raise ValueError(f"max_fallback_dist must be >= 0, got {max_fallback_dist}")
    if max_hold < 1:
        raise ValueError(f"max_hold must be >= 1, got {max_hold}")
    n = len(src_indices)
    if shot_ids is not None and len(shot_ids) != n:
        raise ValueError(f"shot_ids length {len(shot_ids)} != src_indices length {n}")

    out_of_range: List[Dict[str, int]] = []
    cross_cut: List[Dict[str, int]] = []
    over_dist: List[Dict[str, int]] = []
    mono_violations: List[Dict[str, int]] = []
    hold_violations: List[Dict[str, int]] = []

    max_abs_offset = 0
    max_syn_run = 0
    run_src: Optional[int] = None
    run_shot: Optional[int] = None
    run_start = 0
    run_len = 0

    for i, raw_s in enumerate(src_indices):
        s = int(raw_s)
        cur_shot = int(shot_ids[i]) if shot_ids is not None else None
        if s < 0 or s >= n:
            out_of_range.append({"frame": i, "src_idx": s})
        else:
            dist = abs(s - i)
            if dist > max_abs_offset:
                max_abs_offset = dist
            if dist > max_fallback_dist:
                over_dist.append({"frame": i, "src_idx": s, "dist": dist})
            if shot_ids is not None and int(shot_ids[s]) != cur_shot:
                cross_cut.append({"frame": i, "src_idx": s, "shot_id": cur_shot, "src_shot_id": int(shot_ids[s])})

        if i > 0:
            prev_s = int(src_indices[i - 1])
            same_shot = True if shot_ids is None else (cur_shot == int(shot_ids[i - 1]))
            if same_shot and s < prev_s:
                mono_violations.append({"frame": i, "prev_src": prev_s, "cur_src": s})

        if run_src == s and (shot_ids is None or run_shot == cur_shot):
            run_len += 1
        else:
            if run_len > max_hold:
                hold_violations.append({"start_frame": run_start, "end_frame": i - 1, "src_idx": int(run_src), "run_len": run_len})
            run_src = s
            run_shot = cur_shot
            run_start = i
            run_len = 1
        if run_len > max_syn_run:
            max_syn_run = run_len

    if run_len > max_hold and run_src is not None:
        hold_violations.append({"start_frame": run_start, "end_frame": n - 1, "src_idx": int(run_src), "run_len": run_len})

    ok = (
        len(out_of_range) == 0
        and len(cross_cut) == 0
        and len(over_dist) == 0
        and len(mono_violations) == 0
        and len(hold_violations) == 0
    )
    return {
        "ok": ok,
        "num_frames": n,
        "max_fallback_dist": int(max_fallback_dist),
        "max_hold": int(max_hold),
        "max_abs_offset": int(max_abs_offset),
        "max_syn_run": int(max_syn_run),
        "out_of_range_violations": len(out_of_range),
        "cross_cut_violations": len(cross_cut),
        "max_dist_violations": len(over_dist),
        "mono_violations": len(mono_violations),
        "hold_violations": len(hold_violations),
        "details": {
            "out_of_range": out_of_range[:20],
            "cross_cut": cross_cut[:20],
            "over_dist": over_dist[:20],
            "mono": mono_violations[:20],
            "hold": hold_violations[:20],
        },
    }


def enforce_temporal_guards(
    src_indices: Sequence[int],
    shot_ids: Optional[Sequence[int]] = None,
    max_fallback_dist: int = 2,
    max_hold: int = 3,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Fixed-point temporal guard enforcing all pre-encode invariants simultaneously:
      1. Valid bounds & same-shot lock (when shot_ids is provided).
      2. Max borrow distance: abs(src_idx[i] - i) <= max_fallback_dist.
      3. Intra-shot strict non-decreasing monotonicity: src_idx[i] >= src_idx[i-1].
      4. Max consecutive synthetic hold: identical src_idx run length <= max_hold.

    Guaranteed to terminate in <= len(src_indices) + 1 rounds because every edit pins
    some non-identity frame j permanently to j (strictly decreasing non-identity count).
    """
    if max_fallback_dist < 0:
        raise ValueError(f"max_fallback_dist must be >= 0, got {max_fallback_dist}")
    if max_hold < 1:
        raise ValueError(f"max_hold must be >= 1, got {max_hold}")
    n = len(src_indices)
    if shot_ids is not None and len(shot_ids) != n:
        raise ValueError(f"shot_ids length {len(shot_ids)} != src_indices length {n}")

    src = [int(x) for x in src_indices]
    reverted_reasons: Dict[int, str] = {}

    def revert(idx: int, reason: str) -> None:
        if src[idx] != idx:
            src[idx] = idx
            reverted_reasons[idx] = reason

    rounds = 0
    for _ in range(n + 1):
        rounds += 1
        changed = False

        # Pass 1: Bounds, same-shot & max_fallback_dist
        for i in range(n):
            s = src[i]
            if s < 0 or s >= n:
                revert(i, "out_of_range")
                changed = True
            elif shot_ids is not None and int(shot_ids[s]) != int(shot_ids[i]):
                revert(i, "cross_cut")
                changed = True
            elif abs(s - i) > max_fallback_dist:
                revert(i, "max_dist")
                changed = True

        # Pass 2: Intra-shot monotonicity (prevents i+1 -> i -> i+1 jitter)
        for i in range(1, n):
            same_shot = True if shot_ids is None else (int(shot_ids[i]) == int(shot_ids[i - 1]))
            if not same_shot:
                continue
            if src[i] < src[i - 1]:
                if src[i - 1] > i - 1:
                    revert(i - 1, "mono_guard")
                else:
                    revert(i, "mono_guard")
                changed = True

        # Pass 3: Max consecutive identical source-frame hold cap
        run_src: Optional[int] = None
        run_shot: Optional[int] = None
        run_start = 0
        run_len = 0
        for i in range(n):
            cur_shot = int(shot_ids[i]) if shot_ids is not None else None
            if run_src == src[i] and (shot_ids is None or run_shot == cur_shot):
                run_len += 1
                if run_len > max_hold:
                    if src[i] != i:
                        revert(i, "hold_cap")
                        changed = True
                        run_src = i
                        run_shot = cur_shot
                        run_start = i
                        run_len = 1
                    else:
                        # Degenerate max_hold <= max_dist case: unhold earliest non-identity frame in run
                        unheld = False
                        for j in range(run_start, i):
                            if src[j] != j:
                                revert(j, "hold_cap")
                                changed = True
                                unheld = True
                                break
                        if unheld:
                            run_src = src[i]
                            run_shot = cur_shot
                            run_start = i
                            run_len = 1
            else:
                run_src = src[i]
                run_shot = cur_shot
                run_start = i
                run_len = 1

        if not changed:
            break

    audit = verify_temporal_invariants(src, shot_ids=shot_ids, max_fallback_dist=max_fallback_dist, max_hold=max_hold)
    if not audit["ok"]:
        raise RuntimeError(f"TEMPORAL GUARD FAILED AFTER {rounds} ROUNDS: {audit}")

    reason_counts = Counter(reverted_reasons.values())
    stats = {
        "max_fallback_dist": int(max_fallback_dist),
        "max_hold": int(max_hold),
        "max_abs_offset": audit["max_abs_offset"],
        "max_syn_run": audit["max_syn_run"],
        "mono_violations": audit["mono_violations"],
        "cross_cut_violations": audit["cross_cut_violations"],
        "out_of_range_violations": audit["out_of_range_violations"],
        "rounds": rounds,
        "reverted_total": len(reverted_reasons),
        "reverted_counts": dict(reason_counts),
        "reverted_frames": {str(k): v for k, v in sorted(reverted_reasons.items())},
    }
    return src, stats


def build_replacement_map(
    frames: List[Dict[str, Any]],
    flagged: List[bool],
    shot_ids: Optional[List[int]] = None,
    mode: str = "split",
    max_hold: int = 3,
    max_fallback_dist: int = 2,
) -> Tuple[List[int], List[List[int]]]:
    n = len(frames)
    if shot_ids is None:
        shot_ids = [int(m["shot_id"]) for m in frames]
    frame_map = list(range(n))

    def sharpness_key(idx: int) -> float:
        m = frames[idx]
        return 0.5 * m["hf_ratio"] + 0.3 * (m["tenengrad"] / 1000.0) + 0.2 * m["mz_hf_ratio"]

    runs: List[List[int]] = []
    i = 0
    while i < n:
        if not flagged[i]:
            i += 1
            continue
        start = i
        sid = shot_ids[i]
        while i + 1 < n and flagged[i + 1] and shot_ids[i + 1] == sid:
            i += 1
        runs.append([start, i, sid])
        i += 1

    for a, b, sid in runs:
        length = b - a + 1
        prev_src = a - 1 if (a - 1 >= 0 and shot_ids[a - 1] == sid and not flagged[a - 1]) else None
        next_src = b + 1 if (b + 1 < n and shot_ids[b + 1] == sid and not flagged[b + 1]) else None

        if length == 1:
            if prev_src is not None:
                frame_map[a] = prev_src
            elif next_src is not None:
                frame_map[a] = next_src
        elif length == 2:
            if mode == "split" and prev_src is not None and next_src is not None:
                frame_map[a], frame_map[a + 1] = prev_src, next_src
            elif prev_src is not None:
                frame_map[a] = frame_map[a + 1] = prev_src
            elif next_src is not None:
                frame_map[a] = frame_map[a + 1] = next_src
        elif length == 3:
            if mode == "split" and prev_src is not None and next_src is not None:
                frame_map[a] = frame_map[a + 1] = prev_src
                frame_map[a + 2] = next_src
            elif prev_src is not None:
                frame_map[a] = frame_map[a + 1] = prev_src
                frame_map[a + 2] = next_src if next_src is not None else a + 2
            elif next_src is not None:
                frame_map[a + 1] = frame_map[a + 2] = next_src
        else:
            cur_a, cur_b = a, b
            if prev_src is not None:
                frame_map[cur_a] = prev_src
                cur_a += 1
            if mode == "split" and next_src is not None and cur_b >= cur_a:
                frame_map[cur_b] = next_src
                cur_b -= 1
            p = cur_a
            chunk_span = max(0, min(2, max_fallback_dist))
            while p <= cur_b:
                q = min(cur_b, p + chunk_span)
                best = max(range(p, q + 1), key=sharpness_key)
                for idx in range(p, q + 1):
                    frame_map[idx] = best
                p = q + 1

    frame_map, _ = enforce_temporal_guards(
        frame_map, shot_ids=shot_ids, max_fallback_dist=max_fallback_dist, max_hold=max_hold
    )
    return frame_map, runs


def follow_tier0_anchor(
    idx: int,
    tier0_map: Sequence[int],
    max_dist: Optional[int] = None,
    shot_ids: Optional[Sequence[int]] = None,
) -> int:
    """Resolve Tier-0 replacement chain safely with cycle, distance, and same-shot guards."""
    cur = idx
    seen = {cur}
    base_shot = int(shot_ids[idx]) if (shot_ids is not None and 0 <= idx < len(shot_ids)) else None
    while 0 <= cur < len(tier0_map):
        nxt = int(tier0_map[cur])
        if nxt == cur or nxt in seen:
            return cur
        if nxt < 0 or nxt >= len(tier0_map):
            return idx
        if max_dist is not None and abs(nxt - idx) > max_dist:
            return idx
        if base_shot is not None and int(shot_ids[nxt]) != base_shot:
            return idx
        seen.add(nxt)
        cur = nxt
    return cur


def resolve_splice_plan(
    num_frames: int,
    tier0_map: Optional[Sequence[int]],
    tier1_map: Dict[int, str],
    tier2_map: Dict[int, str],
    shot_ids: Optional[Sequence[int]] = None,
    max_fallback_dist: int = 2,
    max_hold: int = 3,
    tier05_map: Optional[Dict[int, str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Resolve final source for every output frame 0..num_frames-1 with strict Temporal Guards.

    Precedence:
      Tier 2 (anatomy) > Tier 1 (blur redraw) > Tier 0.5 (deterministic soft-focus SR)
      > Tier 0 (hold/anchor) > Original frame.

    Anchor inheritance rule:
      If frame i is held to Tier-0 anchor `a` (a != i) and anchor `a` itself has been
      refined in Tier 2 or Tier 1, frame i inherits that crisp refined PNG ONLY when
      same-shot, abs(a - i) <= max_fallback_dist, intra-shot monotonicity, and
      max_hold consecutive-frame caps all hold.
      Tier 0.5 is strictly same-frame (`src_idx == i`) and never borrows across frames.
    """
    t0 = list(tier0_map) if tier0_map is not None else list(range(num_frames))
    t05 = tier05_map or {}
    if len(t0) != num_frames:
        raise ValueError(f"tier0_map length {len(t0)} != num_frames {num_frames}")
    if shot_ids is not None and len(shot_ids) != num_frames:
        raise ValueError(f"shot_ids length {len(shot_ids)} != num_frames {num_frames}")

    plan: List[Dict[str, Any]] = []
    for i in range(num_frames):
        if i in tier2_map:
            entry = {"out_idx": i, "tag": "TIER2", "src_idx": i, "png": tier2_map[i], "inherited_from": None}
        elif i in tier1_map:
            entry = {"out_idx": i, "tag": "TIER1", "src_idx": i, "png": tier1_map[i], "inherited_from": None}
        elif i in t05:
            entry = {"out_idx": i, "tag": "TIER0_5", "src_idx": i, "png": t05[i], "inherited_from": None}
        else:
            anchor = follow_tier0_anchor(i, t0, max_dist=max_fallback_dist, shot_ids=shot_ids)
            if anchor != i:
                if anchor in tier2_map:
                    entry = {
                        "out_idx": i,
                        "tag": "TIER0_INHERIT_TIER2",
                        "src_idx": anchor,
                        "png": tier2_map[anchor],
                        "inherited_from": anchor,
                    }
                elif anchor in tier1_map:
                    entry = {
                        "out_idx": i,
                        "tag": "TIER0_INHERIT_TIER1",
                        "src_idx": anchor,
                        "png": tier1_map[anchor],
                        "inherited_from": anchor,
                    }
                else:
                    entry = {"out_idx": i, "tag": "TIER0", "src_idx": anchor, "png": None, "inherited_from": anchor}
            else:
                entry = {"out_idx": i, "tag": "ORIG", "src_idx": i, "png": None, "inherited_from": None}
        plan.append(entry)

    # Hard fixed-point guard over resolved source indices (distance, same-shot, mono, hold cap)
    raw_src = [int(e["src_idx"]) for e in plan]
    guarded_src, guard_stats = enforce_temporal_guards(
        raw_src, shot_ids=shot_ids, max_fallback_dist=max_fallback_dist, max_hold=max_hold
    )
    reverted_map = guard_stats["reverted_frames"]
    for i in range(num_frames):
        if guarded_src[i] != raw_src[i]:
            plan[i] = {
                "out_idx": i,
                "tag": "ORIG",
                "src_idx": i,
                "png": None,
                "inherited_from": None,
                "guard_reverted": reverted_map.get(str(i), "temporal_guard"),
            }

    counts: Dict[str, int] = {
        "TIER2": 0,
        "TIER1": 0,
        "TIER0_5": 0,
        "TIER0_INHERIT_TIER2": 0,
        "TIER0_INHERIT_TIER1": 0,
        "TIER0": 0,
        "ORIG": 0,
    }
    inherited_events: List[Dict[str, Any]] = []
    for entry in plan:
        counts[entry["tag"]] += 1
        if entry["tag"] == "TIER0_INHERIT_TIER2":
            inherited_events.append({"out_idx": entry["out_idx"], "inherited_from": entry["inherited_from"], "tier": "TIER2", "png": entry["png"]})
        elif entry["tag"] == "TIER0_INHERIT_TIER1":
            inherited_events.append({"out_idx": entry["out_idx"], "inherited_from": entry["inherited_from"], "tier": "TIER1", "png": entry["png"]})

    summary = {
        "num_frames": num_frames,
        "counts": counts,
        "tier2_direct": sorted(k for k in tier2_map if 0 <= k < num_frames),
        "tier1_direct": sorted(k for k in tier1_map if 0 <= k < num_frames and k not in tier2_map),
        "tier05_direct": sorted(k for k in t05 if 0 <= k < num_frames and k not in tier2_map and k not in tier1_map),
        "overridden_tier1_by_tier2": sorted(k for k in tier1_map if k in tier2_map and 0 <= k < num_frames),
        "inherited_count": len(inherited_events),
        "inherited_events": inherited_events,
        "temporal_guard": guard_stats,
    }
    return plan, summary


def find_same_shot_bookends(
    frames: List[Dict[str, Any]],
    target_idx: int,
    flagged: Optional[Sequence[bool]] = None,
    window: int = 10,
) -> Tuple[int, int]:
    """Select closest sharp prev/next bookends strictly inside target_idx's shot_id."""
    n = len(frames)
    sid = frames[target_idx]["shot_id"]

    def pick_side(step: int) -> int:
        best_clean = None
        best_clean_score = -1e9
        fallback = target_idx
        for d in range(1, window + 1):
            j = target_idx + step * d
            if j < 0 or j >= n or frames[j]["shot_id"] != sid:
                break
            if d == 1:
                fallback = j
            is_bad = bool(flagged[j]) if (flagged is not None and j < len(flagged)) else False
            if not is_bad:
                sc = frames[j]["hf_rel_loc"] - 0.04 * (d - 1)
                if sc > best_clean_score:
                    best_clean_score = sc
                    best_clean = j
                if d <= 2 and frames[j]["hf_rel_loc"] >= 0.85:
                    return j
        if best_clean is not None:
            return best_clean
        return fallback

    return pick_side(-1), pick_side(1)


class PipelineState:
    """Persistent checkpoint/state machine stored in <run_dir>/pipeline_state.json."""

    STAGES = ("profile", "prepare_jobs", "postprocess", "splice", "upscale", "compare")

    def __init__(self, run_dir: str | Path, source_video: Optional[str | Path] = None):
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "pipeline_state.json"
        if self.state_path.exists():
            self.data = read_json(self.state_path)
            if source_video:
                self.data["source_video"] = file_fingerprint(source_video)
        else:
            self.data = {
                "version": PIPELINE_VERSION,
                "run_dir": str(self.run_dir),
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "source_video": file_fingerprint(source_video) if source_video else None,
                "stages": {
                    s: {
                        "status": "pending",
                        "params_hash": None,
                        "params": {},
                        "started_at": None,
                        "finished_at": None,
                        "outputs": {},
                        "metrics_summary": {},
                        "error": None,
                    }
                    for s in self.STAGES
                },
                "jobs": {},
            }
            self.save()

    def save(self) -> None:
        self.data["updated_at"] = now_iso()
        atomic_write_json(self.state_path, self.data)

    def can_resume_stage(
        self,
        stage: str,
        params: Dict[str, Any],
        required_outputs: Sequence[str | Path],
        force: bool = False,
    ) -> bool:
        if force:
            return False
        st = self.data["stages"].get(stage)
        if not st or st.get("status") != "completed":
            return False
        if st.get("params_hash") != hash_payload(params):
            return False
        for p in required_outputs:
            if not Path(p).exists() or Path(p).stat().st_size == 0:
                return False
        return True

    def start_stage(self, stage: str, params: Dict[str, Any]) -> None:
        st = self.data["stages"].setdefault(stage, {})
        st.update({
            "status": "running",
            "params_hash": hash_payload(params),
            "params": params,
            "started_at": now_iso(),
            "finished_at": None,
            "error": None,
        })
        self.save()

    def complete_stage(
        self,
        stage: str,
        outputs: Dict[str, str],
        metrics_summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        st = self.data["stages"].setdefault(stage, {})
        st.update({
            "status": "completed",
            "finished_at": now_iso(),
            "outputs": {k: file_fingerprint(v) for k, v in outputs.items()},
            "metrics_summary": metrics_summary or {},
            "error": None,
        })
        self.save()

    def fail_stage(self, stage: str, error: str) -> None:
        st = self.data["stages"].setdefault(stage, {})
        st.update({
            "status": "failed",
            "finished_at": now_iso(),
            "error": error,
        })
        self.save()

    def set_job(self, job_key: str, info: Dict[str, Any]) -> None:
        info = dict(info)
        info["updated_at"] = now_iso()
        self.data.setdefault("jobs", {})[job_key] = info
        self.save()

    def get_job(self, job_key: str) -> Optional[Dict[str, Any]]:
        return self.data.get("jobs", {}).get(job_key)
