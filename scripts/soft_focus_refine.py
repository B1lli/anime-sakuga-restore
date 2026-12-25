#!/usr/bin/env python3
"""
Tier-0.5 Deterministic Zero-Flicker Soft-Focus Refinement Router (`soft_focus_refine.py`).

Refines `SOFT_FOCUS_LOWRES` frames (intact anime linework rendered soft / ~480p-540p)
WITHOUT generative AI hallucination or frame-to-frame boiling flicker.

Supported deterministic backends (`--backend auto|realesrgan|anime4k`):
  - `realesrgan`: `realesrgan-x4plus-anime` 4x -> Lanczos4 downscale to native resolution
                  + subtitle-band mask preservation + `local_color_lock` (`m2b`).
                  (Winner on 20-25s S014-S028: 2.26x-14.53x sharpness, zero flicker.)
  - `anime4k`   : Official Anime4K v4.0.1 `P2_UL_Darken_ThinHQ` shader chain via `mpv`
                  + subtitle-band mask preservation + `local_color_lock` (`m2b`).
                  (Winner on 53-56s Shot 92: 5.78x face LapVar, zero flicker, fast GPU.)

Features:
  - Auto-deduplicates held anime `拍二`/`拍三` duplicate frames (same shot, low MAD & p98)
    by reusing/hardlinking the representative frame output (saves compute + 0% jitter).
  - Never merges frames with `MAD >= dup_mad_th` (default 0.85, well below the 2.0 freeze gate).
  - Subtitle mask protection is resolution-relative (no hardcoded 1080p coordinates) and
    verifies bright neutral glyph strokes paired with dark outlines inside the bottom band.
  - Strictly compatible with the 4 temporal guard invariants in `pipeline_core.py` / `visual_qa.py`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from local_color_lock import local_color_lock_lab
from pipeline_core import atomic_write_json, clamp_box, extract_frames_single_pass, probe_video, read_json

ANIME4K_URL = "https://github.com/bloc97/Anime4K/releases/download/v4.0.1/Anime4K_v4.0.zip"
ANIME4K_CACHE = Path.home() / ".cache" / "anime-sakuga-restore" / "anime4k_v4"

# Battle-tested V2.4 Shot 92 preset: crisp solid black cel ink without DoG halos or added flicker
P2_UL_DARKEN_THINHQ = [
    "Anime4K_Clamp_Highlights.glsl",
    "Anime4K_Restore_CNN_UL.glsl",
    "Anime4K_Upscale_CNN_x2_UL.glsl",
    "Anime4K_Restore_CNN_L.glsl",
    "Anime4K_Darken_Fast.glsl",
    "Anime4K_Thin_HQ.glsl",
    "Anime4K_AutoDownscalePre_x2.glsl",
]

REALESRGAN_MODEL_DEFAULT = "realesrgan-x4plus-anime"


def _find_realesrgan(
    bin_override: str = "",
    models_dir_override: str = "",
    model_name: str = REALESRGAN_MODEL_DEFAULT,
) -> Optional[Dict[str, str]]:
    candidates: List[Path] = []
    if bin_override:
        candidates.append(Path(bin_override).expanduser())
    which_p = shutil.which("realesrgan-ncnn-vulkan")
    if which_p:
        candidates.append(Path(which_p))
    for pat in (
        "~/.local/bin/realesrgan-ncnn-vulkan",
        "/opt/homebrew/bin/realesrgan-ncnn-vulkan",
        "/usr/local/bin/realesrgan-ncnn-vulkan",
        "~/.cache/anime-sakuga-restore/realesrgan*/realesrgan-ncnn-vulkan",
    ):
        for match in glob.glob(os.path.expanduser(pat)):
            candidates.append(Path(match))

    for exe in candidates:
        if not (exe.is_file() and os.access(exe, os.X_OK)):
            continue
        mdirs = []
        if models_dir_override:
            mdirs.append(Path(models_dir_override).expanduser())
        mdirs.extend([
            exe.resolve().parent / "models",
            Path.home() / ".cache" / "anime-sakuga-restore" / "realesrgan_models",
        ])
        for mdir in mdirs:
            param = mdir / f"{model_name}.param"
            weights = mdir / f"{model_name}.bin"
            if param.is_file() and weights.is_file():
                return {
                    "bin": str(exe.resolve()),
                    "models_dir": str(mdir.resolve()),
                    "model_name": model_name,
                }
    return None


def ensure_anime4k_p2_shaders(allow_download: bool = True) -> Optional[Path]:
    probe_file = ANIME4K_CACHE / "Anime4K_Restore_CNN_UL.glsl"
    if all((ANIME4K_CACHE / s).is_file() for s in P2_UL_DARKEN_THINHQ):
        return ANIME4K_CACHE
    if not allow_download:
        return None
    if probe_file.is_file():
        missing = [s for s in P2_UL_DARKEN_THINHQ if not (ANIME4K_CACHE / s).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing Anime4K shader(s) in {ANIME4K_CACHE}: {missing}")
    ANIME4K_CACHE.mkdir(parents=True, exist_ok=True)
    zip_path = ANIME4K_CACHE / "Anime4K_v4.0.zip"
    print(f"[soft_focus_refine] Downloading Anime4K v4.0.1 shaders to {ANIME4K_CACHE} ...")
    urllib.request.urlretrieve(ANIME4K_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(ANIME4K_CACHE)
    zip_path.unlink(missing_ok=True)
    if all((ANIME4K_CACHE / s).is_file() for s in P2_UL_DARKEN_THINHQ):
        return ANIME4K_CACHE
    return None


def detect_available_backends(
    realesrgan_bin: str = "",
    models_dir: str = "",
    model_name: str = REALESRGAN_MODEL_DEFAULT,
) -> Dict[str, Any]:
    esr = _find_realesrgan(realesrgan_bin, models_dir, model_name)
    mpv_bin = shutil.which("mpv")
    shaders_ready = all((ANIME4K_CACHE / s).is_file() for s in P2_UL_DARKEN_THINHQ)
    return {
        "realesrgan": {
            "available": esr is not None,
            "details": esr,
        },
        "anime4k": {
            "available": bool(mpv_bin),
            "mpv_bin": mpv_bin,
            "shaders_dir": str(ANIME4K_CACHE),
            "shaders_cached": shaders_ready,
            "preset": "P2_UL_Darken_ThinHQ",
            "shaders": P2_UL_DARKEN_THINHQ,
        },
    }


def resolve_backend(
    requested: str = "auto",
    realesrgan_bin: str = "",
    models_dir: str = "",
    model_name: str = REALESRGAN_MODEL_DEFAULT,
) -> Tuple[str, Dict[str, Any]]:
    info = detect_available_backends(realesrgan_bin, models_dir, model_name)
    req = requested.lower()
    if req == "realesrgan":
        if not info["realesrgan"]["available"]:
            raise RuntimeError(
                f"Backend 'realesrgan' requested, but realesrgan-ncnn-vulkan + model '{model_name}' "
                "were not found. Pass --realesrgan-bin / --models-dir or use --backend anime4k|auto."
            )
        return "realesrgan", info["realesrgan"]["details"]
    if req == "anime4k":
        if not info["anime4k"]["available"]:
            raise RuntimeError(
                "Backend 'anime4k' requested, but 'mpv' was not found in PATH. Install mpv with Vulkan/MoltenVK support."
            )
        return "anime4k", info["anime4k"]
    if req == "auto":
        if info["realesrgan"]["available"]:
            return "realesrgan", info["realesrgan"]["details"]
        if info["anime4k"]["available"]:
            return "anime4k", info["anime4k"]
        raise RuntimeError(
            "No deterministic soft-focus backend available: neither 'realesrgan-ncnn-vulkan' "
            f"(with {model_name}) nor 'mpv' (for Anime4K P2_UL_Darken_ThinHQ) was found."
        )
    raise ValueError(f"Unsupported backend: {requested!r} (expected auto, realesrgan, anime4k)")


def build_subtitle_protect_mask(
    bgr: np.ndarray,
    sub_band_frac: float = 0.17,
    x_margin_frac: float = 0.06,
    min_core_px: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """
    Build a resolution-relative feathered float32 [0,1] mask isolating crisp burned-in
    white-with-dark-outline subtitles inside the bottom `sub_band_frac` strip.
    Returns (mask_hw_float32, detected_core_px).
    """
    H, W = bgr.shape[:2]
    mask = np.zeros((H, W), dtype=np.float32)
    if sub_band_frac <= 0.0:
        return mask, 0

    y0 = max(0, int(round(H * (1.0 - sub_band_frac))))
    x0 = max(0, int(round(W * x_margin_frac)))
    x1 = min(W, int(round(W * (1.0 - x_margin_frac))))
    roi = bgr[y0:H, x0:x1]
    if roi.size == 0:
        return mask, 0

    eff_min_px = (
        int(min_core_px)
        if min_core_px is not None
        else max(35, min(140, int(round((roi.shape[0] * roi.shape[1]) * 0.0004))))
    )
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv_s = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]
    # White/near-white low-saturation glyph interior
    white_core = ((gray > 210) & (hsv_s < 65)).astype(np.uint8)
    core_px = int(np.count_nonzero(white_core))
    if core_px < eff_min_px:
        return mask, 0

    # Require nearby dark outline/stroke so bright plain skies/shirts at bottom are NOT masked
    chk_k = max(5, int(round(min(W, H) * 0.009)) | 1)
    k_chk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (chk_k, chk_k))
    dark_near = cv2.dilate((gray < 85).astype(np.uint8), k_chk)
    outlined = (white_core & dark_near).astype(np.uint8)
    # Remove isolated noise specks while preserving thin CJK strokes at lower resolutions
    min_cc = max(2, min(5, int(round(min(W, H) / 216.0))))
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(outlined, connectivity=8)
    keep = np.zeros(n_lbl, dtype=bool)
    if n_lbl > 1:
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_cc
    clean = np.where(keep[lbls], np.uint8(1), np.uint8(0))
    outlined_px = int(np.count_nonzero(clean))
    if outlined_px < eff_min_px:
        return mask, 0

    # Expand to cover the black subtitle outline ring (approx 1.0% of min dim, odd kernel >= 5)
    dil_k = max(5, int(round(min(W, H) * 0.010)) | 1)
    dil_elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
    sub_u8 = cv2.dilate(clean, dil_elem).astype(np.float32)
    sub_f = cv2.GaussianBlur(sub_u8, (0, 0), 1.5)
    mask[y0:H, x0:x1] = np.clip(sub_f, 0.0, 1.0)
    return mask, outlined_px


def apply_mask_protect(
    refined_bgr: np.ndarray,
    orig_bgr: np.ndarray,
    sub_band_frac: float = 0.17,
    protect_boxes: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[np.ndarray, bool, int]:
    H, W = orig_bgr.shape[:2]
    out = refined_bgr.copy()
    sub_mask, sub_px = build_subtitle_protect_mask(orig_bgr, sub_band_frac=sub_band_frac)
    sub_protected = sub_px > 0

    if protect_boxes:
        for box in protect_boxes:
            x1, y1, x2, y2 = clamp_box(box, W, H)
            box_m = np.zeros((H, W), dtype=np.float32)
            box_m[y1:y2, x1:x2] = 1.0
            box_m = cv2.GaussianBlur(box_m, (0, 0), 1.5)
            sub_mask = np.maximum(sub_mask, box_m)

    if sub_mask.max() > 0.0:
        m3 = sub_mask[..., None]
        out = np.clip(
            orig_bgr.astype(np.float32) * m3 + out.astype(np.float32) * (1.0 - m3) + 0.5,
            0, 255,
        ).astype(np.uint8)
    return out, sub_protected, sub_px


def polish_refined_frame(
    raw_refined_bgr: np.ndarray,
    orig_bgr: np.ndarray,
    sub_band_frac: float = 0.17,
    protect_boxes: Optional[Sequence[Sequence[int]]] = None,
    strength_l: float = 0.80,
    strength_c: float = 0.92,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Resize to native res (Lanczos4) + `local_color_lock` (`m2b`) + subtitle mask protection."""
    H, W = orig_bgr.shape[:2]
    if raw_refined_bgr.shape[:2] != (H, W):
        raw_refined_bgr = cv2.resize(raw_refined_bgr, (W, H), interpolation=cv2.INTER_LANCZOS4)

    locked, lcl_info = local_color_lock_lab(
        raw_refined_bgr,
        orig_bgr,
        fg_alpha=None,
        mode="m2b",
        strength_l=strength_l,
        strength_c=strength_c,
    )
    final_bgr, sub_prot, sub_px = apply_mask_protect(
        locked, orig_bgr, sub_band_frac=sub_band_frac, protect_boxes=protect_boxes
    )

    # Sharpness metrics strictly on de-confounded picture band (excluding bottom subtitle band)
    y_cut = max(16, int(round(H * (1.0 - sub_band_frac))))
    go = cv2.cvtColor(orig_bgr[:y_cut], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gf = cv2.cvtColor(final_bgr[:y_cut], cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_b = float(cv2.Laplacian(go, cv2.CV_32F, ksize=3).var())
    lap_a = float(cv2.Laplacian(gf, cv2.CV_32F, ksize=3).var())
    rgb_mad = float(np.mean(np.abs(final_bgr[:y_cut].astype(np.float32) - orig_bgr[:y_cut].astype(np.float32))))

    return final_bgr, {
        "lap_before": round(lap_b, 2),
        "lap_after": round(lap_a, 2),
        "lap_gain": round(lap_a / max(lap_b, 1e-4), 3),
        "rgb_mad": round(rgb_mad, 3),
        "dE00_before": lcl_info.get("fg_dE00_lf_before"),
        "dE00_after": lcl_info.get("fg_dE00_lf_after"),
        "ink_abs_dL": lcl_info.get("ink_abs_dL"),
        "sub_protected": sub_prot,
        "sub_core_px": int(sub_px),
    }


def plan_duplicate_dedup(
    frames_bgr: Dict[int, np.ndarray],
    target_indices: Sequence[int],
    shot_ids: Optional[Dict[int, int]] = None,
    dup_mad_th: float = 0.85,
    dup_p98_th: float = 6.0,
    max_hold: int = 3,
    max_fallback_dist: int = 2,
    sub_band_frac: float = 0.17,
) -> Tuple[List[int], Dict[int, int]]:
    """
    Group adjacent held anime `拍二`/`拍三` duplicate drawings strictly within the same shot.

    Safety invariants:
      - Never merges frames across a shot cut.
      - Never merges frames with MAD >= dup_mad_th (default 0.85, far below 2.0 freeze gate)
        or p98 pixel diff >= dup_p98_th (protects subtle lip-flap / blink animations).
      - Never chains beyond `max_fallback_dist` or repeats a representative beyond `max_hold`.
    Returns (unique_rep_indices, frame_to_rep_map).
    """
    ordered = sorted({int(i) for i in target_indices if int(i) in frames_bgr})
    if not ordered:
        return [], {}

    def _sig(im: np.ndarray) -> np.ndarray:
        H, W = im.shape[:2]
        y_end = max(16, int(round(H * (1.0 - max(0.0, sub_band_frac)))))
        g = cv2.cvtColor(im[:y_end], cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (240, 135), interpolation=cv2.INTER_AREA).astype(np.float32)

    sigs = {i: _sig(frames_bgr[i]) for i in ordered}
    unique_reps: List[int] = []
    frame_to_rep: Dict[int, int] = {}

    cur_rep: Optional[int] = None
    last_idx: Optional[int] = None
    cur_run = 0
    for idx in ordered:
        can_reuse = False
        if cur_rep is not None and last_idx is not None:
            same_shot = True
            if shot_ids is not None:
                same_shot = (shot_ids.get(idx) == shot_ids.get(cur_rep))
            contiguous_enough = (idx - cur_rep) <= max_fallback_dist and (idx - last_idx) == 1
            if same_shot and contiguous_enough and cur_run < max_hold:
                diff = np.abs(sigs[idx] - sigs[cur_rep])
                if float(diff.mean()) < dup_mad_th and float(np.percentile(diff, 98)) < dup_p98_th:
                    can_reuse = True
        if can_reuse and cur_rep is not None:
            frame_to_rep[idx] = cur_rep
            last_idx = idx
            cur_run += 1
        else:
            cur_rep = idx
            last_idx = idx
            cur_run = 1
            unique_reps.append(idx)
            frame_to_rep[idx] = idx

    return unique_reps, frame_to_rep


def _run_realesrgan_batch(
    frames_in: Dict[int, np.ndarray],
    backend_info: Dict[str, Any],
    work_dir: Path,
) -> Dict[int, np.ndarray]:
    in_dir = work_dir / "esr_in"
    out_dir = work_dir / "esr_out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, im in sorted(frames_in.items()):
        cv2.imwrite(str(in_dir / f"f{idx:05d}.png"), im)

    cmd = [
        backend_info["bin"],
        "-i", str(in_dir),
        "-o", str(out_dir),
        "-n", backend_info["model_name"],
        "-s", "4",
        "-m", backend_info["models_dir"],
        "-f", "png",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"realesrgan-ncnn-vulkan failed (rc={res.returncode}):\n{res.stderr[-1000:]}")

    out_frames: Dict[int, np.ndarray] = {}
    for idx in sorted(frames_in.keys()):
        p = out_dir / f"f{idx:05d}.png"
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(f"Missing Real-ESRGAN output frame: {p}")
        out_frames[idx] = im
    return out_frames


def _run_anime4k_batch(
    frames_in: Dict[int, np.ndarray],
    backend_info: Dict[str, Any],
    work_dir: Path,
) -> Dict[int, np.ndarray]:
    ordered = sorted(frames_in.keys())
    if not ordered:
        return {}
    shader_dir = ensure_anime4k_p2_shaders(allow_download=True)
    if shader_dir is None:
        raise RuntimeError("Could not locate or download Anime4K P2_UL_Darken_ThinHQ shaders.")
    shader_chain = ":".join(str(shader_dir / s) for s in P2_UL_DARKEN_THINHQ)

    H, W = frames_in[ordered[0]].shape[:2]
    tmp_in_mkv = work_dir / "a4k_in.mkv"
    tmp_out_mkv = work_dir / "a4k_out.mkv"

    # Pack unique frames into a lossless FFV1 stream so mpv compiles GLSL shaders ONCE
    enc_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", "24/1", "-i", "-",
        "-c:v", "ffv1", "-level", "3",
        str(tmp_in_mkv),
    ]
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    for idx in ordered:
        im = frames_in[idx]
        if im.shape[:2] != (H, W):
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_LANCZOS4)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg lossless pack failed:\n{err[-800:]}")

    # Render through Anime4K P2_UL_Darken_ThinHQ (mpv gpu filter at native WxH; shader runs 2x internally)
    mpv_cmd = [
        backend_info.get("mpv_bin") or "mpv",
        str(tmp_in_mkv),
        "--no-config",
        "--no-audio",
        f"--vf=gpu=w={W}:h={H}:api=vulkan,format=yuv420p",
        f"--glsl-shaders={shader_chain}",
        "--of=matroska",
        "--ovc=ffv1",
        "--ovcopts=level=3",
        f"--o={tmp_out_mkv}",
    ]
    res = subprocess.run(mpv_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"mpv Anime4K P2_UL_Darken_ThinHQ failed (rc={res.returncode}):\n{res.stderr[-1000:]}")

    cap = cv2.VideoCapture(str(tmp_out_mkv))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to read back Anime4K output: {tmp_out_mkv}")
    out_frames: Dict[int, np.ndarray] = {}
    for idx in ordered:
        ok, fr = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"Short read from Anime4K output at frame #{idx} ({len(out_frames)}/{len(ordered)})")
        out_frames[idx] = fr
    cap.release()
    return out_frames


def refine_soft_focus_frames(
    frames_bgr: Dict[int, np.ndarray],
    target_indices: Sequence[int],
    out_dir: str | Path,
    backend: str = "auto",
    shot_ids: Optional[Dict[int, int]] = None,
    sub_band_frac: float = 0.17,
    protect_boxes: Optional[Sequence[Sequence[int]]] = None,
    dup_mad_th: float = 0.85,
    dup_p98_th: float = 6.0,
    max_hold: int = 3,
    max_fallback_dist: int = 2,
    strength_l: float = 0.80,
    strength_c: float = 0.92,
    realesrgan_bin: str = "",
    models_dir: str = "",
    model_name: str = REALESRGAN_MODEL_DEFAULT,
    custom_runner: Optional[Callable[[Dict[int, np.ndarray]], Dict[int, np.ndarray]]] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Core library API for Tier-0.5 deterministic soft-focus refinement.
    Produces PNGs in `<out_dir>/f{idx:05d}.png` and manifest `<out_dir>/soft_focus_refine_manifest.json`.
    """
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ordered = sorted({int(i) for i in target_indices if int(i) in frames_bgr})
    if not ordered:
        manifest = {
            "backend": backend,
            "total_target_frames": 0,
            "unique_computed": 0,
            "held_dup_reused": 0,
            "frames": {},
            "dedup_map": {},
            "metrics": {},
            "wall_s": 0.0,
        }
        atomic_write_json(out_path / "soft_focus_refine_manifest.json", manifest)
        return manifest

    unique_reps, frame_to_rep = plan_duplicate_dedup(
        frames_bgr,
        ordered,
        shot_ids=shot_ids,
        dup_mad_th=dup_mad_th,
        dup_p98_th=dup_p98_th,
        max_hold=max_hold,
        max_fallback_dist=max_fallback_dist,
        sub_band_frac=sub_band_frac,
    )

    if custom_runner is not None:
        resolved_backend = f"custom:{backend}"
        raw_needed = {i: frames_bgr[i] for i in unique_reps}
        raw_out = custom_runner(raw_needed)
    else:
        resolved_backend, binfo = resolve_backend(
            requested=backend,
            realesrgan_bin=realesrgan_bin,
            models_dir=models_dir,
            model_name=model_name,
        )
        # Skip already rendered PNGs on resume
        reps_to_run = [i for i in unique_reps if force or not (out_path / f"f{i:05d}.png").is_file()]
        raw_out = {}
        if reps_to_run:
            with tempfile.TemporaryDirectory(prefix="sf_refine_") as td:
                batch_in = {i: frames_bgr[i] for i in reps_to_run}
                if resolved_backend == "realesrgan":
                    raw_out = _run_realesrgan_batch(batch_in, binfo, Path(td))
                else:
                    raw_out = _run_anime4k_batch(batch_in, binfo, Path(td))

    # Polish unique representatives with local_color_lock + subtitle mask protection
    rep_paths: Dict[int, str] = {}
    metrics_by_idx: Dict[str, Dict[str, Any]] = {}
    for rep in unique_reps:
        dst = out_path / f"f{rep:05d}.png"
        if rep in raw_out:
            polished, info = polish_refined_frame(
                raw_out[rep],
                frames_bgr[rep],
                sub_band_frac=sub_band_frac,
                protect_boxes=protect_boxes,
                strength_l=strength_l,
                strength_c=strength_c,
            )
            cv2.imwrite(str(dst), polished)
            info["reused_from"] = None
            metrics_by_idx[str(rep)] = info
        else:
            existing = cv2.imread(str(dst))
            if existing is None:
                raise FileNotFoundError(f"Expected cached refined frame missing: {dst}")
            metrics_by_idx[str(rep)] = {"cached": True, "reused_from": None}
        rep_paths[rep] = str(dst)

    # Hardlink/copy duplicate held frames so zero jitter and minimal disk usage
    frames_out_map: Dict[str, str] = {}
    held_reused = 0
    for idx in ordered:
        rep = frame_to_rep[idx]
        dst = out_path / f"f{idx:05d}.png"
        if idx != rep:
            held_reused += 1
            src_p = Path(rep_paths[rep])
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                os.link(src_p, dst)
            except OSError:
                shutil.copy2(src_p, dst)
            rep_m = dict(metrics_by_idx.get(str(rep), {}))
            rep_m["reused_from"] = rep
            metrics_by_idx[str(idx)] = rep_m
        frames_out_map[str(idx)] = str(dst)

    gains = [float(m["lap_gain"]) for m in metrics_by_idx.values() if "lap_gain" in m]
    mads = [float(m["rgb_mad"]) for m in metrics_by_idx.values() if "rgb_mad" in m]
    sub_prot_cnt = sum(1 for m in metrics_by_idx.values() if m.get("sub_protected"))
    manifest = {
        "backend": resolved_backend,
        "requested_backend": backend,
        "sub_band_frac": sub_band_frac,
        "dup_mad_th": dup_mad_th,
        "dup_p98_th": dup_p98_th,
        "max_hold": max_hold,
        "max_fallback_dist": max_fallback_dist,
        "strength_l": strength_l,
        "strength_c": strength_c,
        "total_target_frames": len(ordered),
        "unique_computed": len(unique_reps),
        "held_dup_reused": held_reused,
        "sub_protected_frames": sub_prot_cnt,
        "median_lap_gain": round(float(np.median(gains)), 3) if gains else None,
        "max_rgb_mad": round(float(np.max(mads)), 3) if mads else None,
        "wall_s": round(time.time() - t0, 2),
        "frames": frames_out_map,
        "dedup_map": {str(k): int(v) for k, v in sorted(frame_to_rep.items())},
        "metrics": metrics_by_idx,
    }
    atomic_write_json(out_path / "soft_focus_refine_manifest.json", manifest)
    return manifest


def _parse_frame_spec(spec: str) -> List[int]:
    out: List[int] = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def _load_frames_from_dir(frames_dir: Path, target_indices: Sequence[int]) -> Dict[int, np.ndarray]:
    loaded: Dict[int, np.ndarray] = {}
    for idx in sorted(set(target_indices)):
        for pat in (f"f{idx:05d}.png", f"f{idx:04d}.png", f"f{idx:05d}.jpg", f"f{idx:04d}.jpg", f"{idx:05d}.png", f"{idx:04d}.png"):
            p = frames_dir / pat
            if p.is_file():
                im = cv2.imread(str(p))
                if im is not None:
                    loaded[idx] = im
                    break
        if idx not in loaded:
            raise FileNotFoundError(f"Frame #{idx} not found in {frames_dir}")
    return loaded


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier-0.5 deterministic zero-flicker soft-focus refinement router.")
    ap.add_argument("--video", default="", help="Source video path")
    ap.add_argument("--frames-dir", default="", help="Alternative directory of extracted frame PNG/JPGs")
    ap.add_argument("--soft-focus-report", default="", help="Path to soft_focus_report.json from soft_focus_detect.py")
    ap.add_argument("--frames", default="", help="Explicit frame ranges/list, e.g. 473-483,1270-1363")
    ap.add_argument("--out-dir", default="", help="Output directory for refined PNGs and manifest")
    ap.add_argument("--backend", choices=["auto", "realesrgan", "anime4k"], default="auto")
    ap.add_argument("--realesrgan-bin", default="")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--model-name", default=REALESRGAN_MODEL_DEFAULT)
    ap.add_argument("--sub-band-frac", type=float, default=0.17)
    ap.add_argument("--dup-mad-th", type=float, default=0.85)
    ap.add_argument("--dup-p98-th", type=float, default=6.0)
    ap.add_argument("--max-hold", type=int, default=3)
    ap.add_argument("--max-fallback-dist", type=int, default=2)
    ap.add_argument("--strength-l", type=float, default=0.80)
    ap.add_argument("--strength-c", type=float, default=0.92)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--probe-backends", action="store_true", help="Print detected backends and exit")
    args = ap.parse_args()

    if args.probe_backends:
        print(json.dumps(detect_available_backends(args.realesrgan_bin, args.models_dir, args.model_name), indent=2, ensure_ascii=False))
        return
    if not args.out_dir:
        ap.error("--out-dir is required unless --probe-backends is passed")

    target_indices: List[int] = _parse_frame_spec(args.frames)
    shot_ids: Dict[int, int] = {}
    if args.soft_focus_report:
        rep = read_json(args.soft_focus_report)
        if not target_indices:
            target_indices = [int(x) for x in rep.get("soft_focus_frames", [])]
        for fm in rep.get("frames", []):
            if "idx" in fm and "shot_id" in fm:
                shot_ids[int(fm["idx"])] = int(fm["shot_id"])

    if not target_indices:
        print(json.dumps({"total_target_frames": 0, "note": "No SOFT_FOCUS_LOWRES frames to refine."}, indent=2))
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        atomic_write_json(Path(args.out_dir) / "soft_focus_refine_manifest.json", {
            "backend": args.backend, "total_target_frames": 0, "unique_computed": 0,
            "held_dup_reused": 0, "frames": {}, "dedup_map": {}, "metrics": {}, "wall_s": 0.0,
        })
        return

    if args.frames_dir:
        frames_bgr = _load_frames_from_dir(Path(args.frames_dir), target_indices)
    elif args.video:
        frames_bgr = extract_frames_single_pass(args.video, target_indices)
    else:
        raise ValueError("Provide either --video or --frames-dir.")

    manifest = refine_soft_focus_frames(
        frames_bgr=frames_bgr,
        target_indices=target_indices,
        out_dir=args.out_dir,
        backend=args.backend,
        shot_ids=shot_ids or None,
        sub_band_frac=args.sub_band_frac,
        dup_mad_th=args.dup_mad_th,
        dup_p98_th=args.dup_p98_th,
        max_hold=args.max_hold,
        max_fallback_dist=args.max_fallback_dist,
        strength_l=args.strength_l,
        strength_c=args.strength_c,
        realesrgan_bin=args.realesrgan_bin,
        models_dir=args.models_dir,
        model_name=args.model_name,
        force=args.force,
    )
    print(json.dumps({
        "backend": manifest["backend"],
        "total_target_frames": manifest["total_target_frames"],
        "unique_computed": manifest["unique_computed"],
        "held_dup_reused": manifest["held_dup_reused"],
        "sub_protected_frames": manifest["sub_protected_frames"],
        "median_lap_gain": manifest["median_lap_gain"],
        "max_rgb_mad": manifest["max_rgb_mad"],
        "wall_s": manifest["wall_s"],
        "manifest": str(Path(args.out_dir).resolve() / "soft_focus_refine_manifest.json"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
