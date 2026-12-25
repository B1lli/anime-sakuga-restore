#!/usr/bin/env python3
"""
Multi-Signal De-Confounded Automatic Soft-Focus / Low-Resolution Detector (`soft_focus_detect.py`).

Distinguishes native soft-focus / low-res (~480p-540p) anime shots (intact ink lines,
collapsed 1x high-frequency energy, widened 10%-90% edge transitions) from:
  1. Sharp 1080p footage masked by shallow-DoF background bokeh (`KEEP_DOF_SHARP`)
  2. Soft-focus footage masked by razor-sharp 1080p burned-in bottom subtitles
  3. Fast-motion smear / whip-pan blur (`BLUR_MOTION` -> route to generative AI redraw)
  4. Stylized B/W or crimson-black impact flashes (`PROTECT_IMPACT_FRAME`) & fades (`PROTECT_FLAT_FADE`)

All thresholds are grounded in universal spatial-frequency & edge-transition physics
relative to the video's own clean P75/P25 baseline (zero hardcoded timestamps or shot IDs).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from pipeline_core import atomic_write_json, read_json

_K_CACHE: Dict[str, np.ndarray] = {}


def _get_kernels() -> Dict[str, np.ndarray]:
    if not _K_CACHE:
        _K_CACHE["bh21"] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        _K_CACHE["d5"] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return _K_CACHE


def _ridge_skel(dist: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    c = dist[1:-1, 1:-1]
    m = mask_u8[1:-1, 1:-1] > 0
    v = (c >= dist[:-2, 1:-1]) & (c >= dist[2:, 1:-1]) & ((c > dist[:-2, 1:-1]) | (c > dist[2:, 1:-1]))
    h = (c >= dist[1:-1, :-2]) & (c >= dist[1:-1, 2:]) & ((c > dist[1:-1, :-2]) | (c > dist[1:-1, 2:]))
    d1 = (c >= dist[:-2, :-2]) & (c >= dist[2:, 2:]) & ((c > dist[:-2, :-2]) | (c > dist[2:, 2:]))
    d2 = (c >= dist[:-2, 2:]) & (c >= dist[2:, :-2]) & ((c > dist[:-2, 2:]) | (c > dist[2:, :-2]))
    votes = v.astype(np.uint8) + h.astype(np.uint8) + d1.astype(np.uint8) + d2.astype(np.uint8)
    out = np.zeros_like(mask_u8, dtype=bool)
    out[1:-1, 1:-1] = m & (votes >= 2) & (c >= 0.8)
    return out


def measure_marziliano_edge_width(
    gray_f: np.ndarray,
    band_mask: np.ndarray,
    max_samples: int = 6000,
) -> Tuple[float, float, int]:
    """Perpendicular 10%-90% Marziliano edge transition width (px) inside `band_mask`."""
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gmag = np.sqrt(gx * gx + gy * gy)
    em = band_mask & (gmag > 12.0)
    ys, xs = np.where(em)
    if len(ys) < 60:
        return 0.0, 0.0, int(len(ys))
    if len(ys) > max_samples:
        step = max(1, len(ys) // max_samples)
        ys = ys[::step][:max_samples]
        xs = xs[::step][:max_samples]

    h, w = gray_f.shape
    valid = (ys >= 10) & (ys < h - 10) & (xs >= 10) & (xs < w - 10)
    ys, xs = ys[valid], xs[valid]
    if len(ys) < 40:
        return 0.0, 0.0, int(len(ys))

    gm = gmag[ys, xs]
    ux = gx[ys, xs] / (gm + 1e-6)
    uy = gy[ys, xs] / (gm + 1e-6)
    offs = np.arange(-9, 10, dtype=np.float32)
    sx = np.rint(xs[:, None] + ux[:, None] * offs[None, :]).astype(np.int32)
    sy = np.rint(ys[:, None] + uy[:, None] * offs[None, :]).astype(np.int32)
    prof = gray_f[sy, sx]

    c_idx = 9
    prof_r = prof[:, c_idx:]
    dr = np.diff(prof_r, axis=1)
    r_stop = np.argmax(dr <= 0.5, axis=1)
    r_stop[~np.any(dr <= 0.5, axis=1)] = 9
    prof_l = prof[:, c_idx::-1]
    dl = np.diff(prof_l, axis=1)
    l_stop = np.argmax(dl >= -0.5, axis=1)
    l_stop[~np.any(dl >= -0.5, axis=1)] = 9

    rr0 = np.arange(len(ys))
    hi_val = prof_r[rr0, r_stop]
    lo_val = prof_l[rr0, l_stop]
    good = (hi_val - lo_val) >= 25.0
    if int(np.sum(good)) < 30:
        return 0.0, 0.0, int(np.sum(good))

    p_good = prof[good]
    lo_g, hi_g = lo_val[good], hi_val[good]
    ls_g, rs_g = l_stop[good], r_stop[good]
    t10 = lo_g + 0.10 * (hi_g - lo_g)
    t90 = lo_g + 0.90 * (hi_g - lo_g)

    idx_arr = np.arange(19, dtype=np.float32)
    left_ok = (idx_arr[None, :] >= (c_idx - ls_g)[:, None]) & (idx_arr[None, :] <= c_idx)
    right_ok = (idx_arr[None, :] <= (c_idx + rs_g)[:, None]) & (idx_arr[None, :] >= c_idx)
    at_lo = left_ok & (p_good <= t10[:, None])
    has_lo = np.any(at_lo, axis=1)
    lo_i = np.where(has_lo, 18 - np.argmax(at_lo[:, ::-1], axis=1), c_idx - ls_g)
    at_hi = right_ok & (p_good >= t90[:, None])
    has_hi = np.any(at_hi, axis=1)
    hi_i = np.where(has_hi, np.argmax(at_hi, axis=1), c_idx + rs_g)

    rr = np.arange(p_good.shape[0])
    p0 = p_good[rr, np.minimum(lo_i, 17)]
    p1 = p_good[rr, np.minimum(lo_i + 1, 18)]
    lo_pos = np.where(
        (lo_i < 18) & has_lo,
        lo_i + np.clip((t10 - p0) / (p1 - p0 + 1e-6), 0.0, 1.0),
        lo_i.astype(np.float32),
    )
    q0 = p_good[rr, np.maximum(hi_i - 1, 0)]
    q1 = p_good[rr, np.maximum(hi_i, 0)]
    hi_pos = np.where(
        (hi_i > 0) & has_hi,
        (hi_i - 1) + np.clip((t90 - q0) / (q1 - q0 + 1e-6), 0.0, 1.0),
        hi_i.astype(np.float32),
    )
    widths = hi_pos - lo_pos
    widths = widths[(widths > 0.3) & (widths < 16.0)]
    if len(widths) < 25:
        return 0.0, 0.0, int(len(widths))
    return float(np.median(widths)), float(np.percentile(widths, 75)), int(len(widths))


def crop_active_region(
    gray_full: np.ndarray,
    top_crop_frac: float = 0.02,
    sub_band_frac: float = 0.17,
) -> Tuple[int, int]:
    """Strip bottom subtitle band, top edge, and pure-black cinemascope letterbox bars."""
    H = gray_full.shape[0]
    y0 = max(0, int(round(H * top_crop_frac)))
    y1 = min(H, int(round(H * (1.0 - sub_band_frac))))
    if y1 - y0 < 36:
        return 0, H
    sub = gray_full[y0:y1, :]
    row_p95 = np.percentile(sub, 95, axis=1)
    row_std = sub.std(axis=1)
    active = np.where((row_p95 > 18) | (row_std > 4.0))[0]
    if len(active) >= int(sub.shape[0] * 0.45):
        return y0 + int(active[0]), y0 + int(active[-1]) + 1
    return y0, y1


def analyze_frame_features(
    bgr: np.ndarray,
    idx: int,
    top_crop_frac: float = 0.02,
    sub_band_frac: float = 0.17,
    include_sig: bool = True,
) -> Dict[str, Any]:
    """Extract de-confounded Top-3 subject-tile spatial-frequency & edge-width features."""
    k = _get_kernels()
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    y0, y1 = crop_active_region(gray_full, top_crop_frac=top_crop_frac, sub_band_frac=sub_band_frac)
    crop = bgr[y0:y1, :]
    gray = gray_full[y0:y1, :]
    ch, cw = gray.shape

    luma_mean = float(gray.mean())
    luma_std = float(gray.std())
    dark_frac = float(np.mean(gray < 32))
    bright_frac = float(np.mean(gray > 224))
    bw_ext = float(np.mean((gray < 28) | (gray > 228)))
    mid_frac = float(np.mean((gray >= 55) & (gray <= 200)))

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat_p75 = float(np.percentile(hsv[:, :, 1], 75))
    b_ch, g_ch, r_ch = cv2.split(crop)
    red_dom = float(np.mean((r_ch.astype(np.int16) - np.maximum(b_ch, g_ch).astype(np.int16)) > 60))

    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)

    extra: Dict[str, Any] = {}
    if include_sig:
        sig = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.uint8)
        extra["_sig"] = sig
        extra["_hist"] = hist

    # Black-hat dark ink line mask (immune to large solid dark clothing / night skies)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k["bh21"])
    raw = (((bh > 28) & (gray < 160)) | ((bh > 45) & (gray < 190))).astype(np.uint8) * 255
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    keep = np.zeros(n_lbl, dtype=bool)
    if n_lbl > 1:
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 14
    mask = np.where(keep[lbls], np.uint8(255), np.uint8(0))
    band = cv2.dilate(mask, k["d5"]) > 0

    gray_f = gray.astype(np.float32)
    lap3 = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    lap1 = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=1)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gmag = np.sqrt(gx * gx + gy * gy)

    # Anti-aliased 0.5x downsample for multi-scale rolloff LapVar(1.0x) / LapVar(0.5x)
    hw, hh = max(16, cw // 2), max(16, ch // 2)
    gray_h = cv2.resize(gray_f, (hw, hh), interpolation=cv2.INTER_AREA)
    lap3_h = cv2.Laplacian(gray_h, cv2.CV_32F, ksize=3)
    lap1_h = cv2.Laplacian(gray_h, cv2.CV_32F, ksize=1)
    band_h = cv2.resize(band.astype(np.uint8), (hw, hh), interpolation=cv2.INTER_NEAREST) > 0

    # Multi-scale DoG high-freq (0..0.8px) vs mid-freq (0.8..2.2px) energy ratio
    g08 = cv2.GaussianBlur(gray_f, (0, 0), 0.8)
    g22 = cv2.GaussianBlur(gray_f, (0, 0), 2.2)
    hf_e = (gray_f - g08) ** 2
    mf_e = (g08 - g22) ** 2

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    ridge = _ridge_skel(dist, mask)
    wmap = np.where(ridge, np.maximum(0.5, 2.0 * dist - 1.0), 0.0).astype(np.float32)

    # 4x3 grid = 12 tiles -> pick Top-3 sharpest active tiles (isolates subject from DoF background bokeh)
    th_t, tw_t = ch // 3, cw // 4
    th_h, tw_h = hh // 3, hw // 4
    min_skel = max(80, int(round((th_t * tw_t) * 0.0006)))
    min_band = max(220, int(round((th_t * tw_t) * 0.0020)))

    tiles: List[Dict[str, Any]] = []
    for r in range(3):
        for c in range(4):
            ys0, ys1 = r * th_t, (r + 1) * th_t
            xs0, xs1 = c * tw_t, (c + 1) * tw_t
            hy0, hy1 = r * th_h, (r + 1) * th_h
            hx0, hx1 = c * tw_h, (c + 1) * tw_h
            tw = wmap[ys0:ys1, xs0:xs1]
            tv = tw[(tw >= 0.9) & (tw <= 16.0)]
            tb = band[ys0:ys1, xs0:xs1]
            tbh = band_h[hy0:hy1, hx0:hx1]
            n_tb = int(np.count_nonzero(tb))
            if len(tv) < min_skel or n_tb < min_band or int(np.count_nonzero(tbh)) < 45:
                continue
            tlap3 = float(lap3[ys0:ys1, xs0:xs1][tb].var())
            tlap1 = float(lap1[ys0:ys1, xs0:xs1][tb].var())
            tlap3_h = float(lap3_h[hy0:hy1, hx0:hx1][tbh].var())
            tlap1_h = float(lap1_h[hy0:hy1, hx0:hx1][tbh].var())
            t_dog = float(hf_e[ys0:ys1, xs0:xs1][tb].mean() / (mf_e[ys0:ys1, xs0:xs1][tb].mean() + 1e-3))
            tgx = gx[ys0:ys1, xs0:xs1][tb]
            tgy = gy[ys0:ys1, xs0:xs1][tb]
            jxx, jyy, jxy = float(np.mean(tgx * tgx)), float(np.mean(tgy * tgy)), float(np.mean(tgx * tgy))
            coh = float(np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-4))
            tiles.append({
                "r": r, "c": c,
                "lap3": tlap3, "lap1": tlap1,
                "roll3": tlap3 / (tlap3_h + 1e-3),
                "roll1": tlap1 / (tlap1_h + 1e-3),
                "dog": t_dog,
                "grad": float(gmag[ys0:ys1, xs0:xs1][tb].mean()),
                "wp75": float(np.percentile(tv, 75)),
                "tr45": float(np.mean(tv > 4.5)),
                "coh": coh,
                "n_skel": len(tv),
            })

    base = {
        "idx": int(idx),
        "y0": int(y0), "y1": int(y1),
        "luma_mean": round(luma_mean, 1),
        "luma_std": round(luma_std, 1),
        "dark_frac": round(dark_frac, 3),
        "bright_frac": round(bright_frac, 3),
        "bw_ext": round(bw_ext, 3),
        "mid_frac": round(mid_frac, 3),
        "sat_p75": round(sat_p75, 1),
        "red_dom": round(red_dom, 3),
        "n_tiles": len(tiles),
        **extra,
    }
    if not tiles:
        base["ok"] = False
        return base

    tiles_sorted = sorted(tiles, key=lambda t: t["lap3"], reverse=True)
    focus = tiles_sorted[: min(3, len(tiles_sorted))]

    focus_band = np.zeros_like(band)
    for t in focus:
        r, c = t["r"], t["c"]
        ys0, ys1 = r * th_t, (r + 1) * th_t
        xs0, xs1 = c * tw_t, (c + 1) * tw_t
        focus_band[ys0:ys1, xs0:xs1] = band[ys0:ys1, xs0:xs1]
    subj_ew, subj_ew75, subj_ew_n = measure_marziliano_edge_width(gray_f, focus_band)

    all_lap3 = [t["lap3"] for t in tiles]
    dof_ratio = float(max(all_lap3) / max(float(np.median(all_lap3)), 10.0))

    base.update({
        "ok": True,
        "subj_lap3": round(float(np.median([t["lap3"] for t in focus])), 1),
        "subj_lap1": round(float(np.median([t["lap1"] for t in focus])), 1),
        "subj_roll3": round(float(np.median([t["roll3"] for t in focus])), 3),
        "subj_roll1": round(float(np.median([t["roll1"] for t in focus])), 3),
        "subj_dog": round(float(np.median([t["dog"] for t in focus])), 4),
        "subj_grad": round(float(np.median([t["grad"] for t in focus])), 2),
        "subj_ew": round(subj_ew, 3),
        "subj_ew75": round(subj_ew75, 3),
        "subj_ew_n": int(subj_ew_n),
        "subj_wp75": round(float(np.median([t["wp75"] for t in focus])), 3),
        "subj_tr45": round(float(np.median([t["tr45"] for t in focus])), 4),
        "subj_coh": round(float(np.median([t["coh"] for t in focus])), 3),
        "dof_ratio": round(dof_ratio, 2),
        "focus_tile": [int(focus[0]["r"]), int(focus[0]["c"])],
    })
    return base


def _analyze_path_worker(args: Tuple[int, str, float, float]) -> Dict[str, Any]:
    cv2.setNumThreads(1)
    idx, path, top_frac, sub_frac = args
    im = cv2.imread(path)
    if im is None:
        return {"idx": int(idx), "ok": False, "err": "read_failed"}
    rec = analyze_frame_features(im, idx=idx, top_crop_frac=top_frac, sub_band_frac=sub_frac, include_sig=True)
    # Serialize sig/hist compactly across processes
    if "_sig" in rec:
        rec["_sig_hex"] = rec.pop("_sig").tobytes().hex()
    if "_hist" in rec:
        rec["_hist_hex"] = rec.pop("_hist").astype(np.float32).tobytes().hex()
    return rec


def is_impact_frame_px(rec: Dict[str, Any], shot_len: int = 10) -> bool:
    """Pure-pixel stylized B/W impact flash & crimson-black Black-Flash detector."""
    bw = float(rec.get("bw_ext", 0.0))
    mid = float(rec.get("mid_frac", 1.0))
    sat75 = float(rec.get("sat_p75", 100.0))
    lstd = float(rec.get("luma_std", 0.0))
    bright = float(rec.get("bright_frac", 0.0))
    dark = float(rec.get("dark_frac", 0.0))
    red = float(rec.get("red_dom", 0.0))
    lm = float(rec.get("luma_mean", 100.0))
    mot = float(rec.get("mot_prev", 0.0))

    # 1. Achromatic / ultra-high-contrast B/W impact frame (require non-flat contrast lstd>=28 so solid fades stay PROTECT_FLAT_FADE)
    if lstd >= 28.0 and bw >= 0.50 and mid <= 0.35 and (sat75 <= 65.0 or lstd >= 58.0 or bright >= 0.35 or dark >= 0.55):
        return True
    # 2. High-key flash (require non-flat contrast so flat white fades stay PROTECT_FLAT_FADE)
    if bright >= 0.45 and sat75 <= 45.0 and lstd >= 30.0:
        return True
    # 3. Red-black stylized energy impact ("黑闪")
    if (red >= 0.10 and dark >= 0.42) or (red >= 0.22 and lm < 95.0):
        return True
    # 4. Ultra-short 1-3f cut flash with extreme contrast or jump
    if shot_len <= 3 and lstd >= 28.0 and (mot >= 55.0 or bw >= 0.45 or bright >= 0.30 or dark >= 0.55):
        return True
    return False


def is_flat_fade_px(rec: Dict[str, Any]) -> bool:
    lstd = float(rec.get("luma_std", 0.0))
    lm = float(rec.get("luma_mean", 100.0))
    dark = float(rec.get("dark_frac", 0.0))
    bright = float(rec.get("bright_frac", 0.0))
    return (
        lstd < 18.0
        or lm < 32.0
        or (lm > 215.0 and lstd < 45.0)
        or (dark >= 0.58 and lstd < 45.0)
        or (bright >= 0.45 and lstd < 35.0)
    )


def _segment_shots_from_sigs(records: List[Dict[str, Any]]) -> Tuple[List[int], List[int]]:
    n = len(records)
    if n == 0:
        return [], []
    is_cut = [False] * n
    is_cut[0] = True
    for i in range(1, n):
        mot = float(records[i].get("mot_prev", 0.0))
        hc = float(records[i].get("hist_corr", 1.0))
        if (hc < 0.72 and mot > 18.0) or (hc < 0.45) or (mot > 45.0 and hc < 0.80):
            is_cut[i] = True
    for i in range(1, n - 1):
        if (
            not is_cut[i]
            and float(records[i].get("mot_prev", 0.0)) > 26.0
            and float(records[i - 1].get("mot_prev", 0.0)) < 6.0
            and float(records[i + 1].get("mot_prev", 0.0)) < 6.0
        ):
            is_cut[i] = True

    shot_ids = [0] * n
    bounds: List[Tuple[int, int]] = []
    s0 = 0
    sid = 0
    for i in range(1, n):
        if is_cut[i]:
            bounds.append((s0, i - 1))
            sid += 1
            s0 = i
        shot_ids[i] = sid
    bounds.append((s0, n - 1))
    shot_lens = [bounds[shot_ids[i]][1] - bounds[shot_ids[i]][0] + 1 for i in range(n)]
    return shot_ids, shot_lens


def classify_soft_focus_records(
    records: List[Dict[str, Any]],
    fps: float = 24.0,
    shot_ids_override: Optional[Sequence[int]] = None,
    dog_th: float = 0.165,
    dog_rel_th: float = 0.48,
    ew_th: float = 2.35,
    lap_rel_th: float = 0.25,
    roll3_th: float = 0.285,
    roll1_th: float = 0.255,
    min_shot_len: int = 4,
    shot_sf_frac_th: float = 0.50,
    ref_lap_floor: float = 8000.0,
    ref_dog_floor: float = 0.35,
) -> Dict[str, Any]:
    """
    Classify pre-extracted per-frame feature dicts into 3 mutually exclusive routes:
      - `SOFT_FOCUS_LOWRES`    (Tier-0.5 zero-flicker deterministic SR)
      - `BLUR_MOTION`          (Motion smear / dynamic dip -> Tier-1/0)
      - `ORIG_CLEAN` / `KEEP_DOF_SHARP` / `PROTECT_*`
    """
    n = len(records)
    if n == 0:
        return {"summary": {"total_frames": 0}, "baseline": {}, "shots": [], "soft_focus_frames": [], "frames": []}

    # Assign shot IDs (reuse override if provided and aligned, else segment from pixel signatures)
    if shot_ids_override is not None and len(shot_ids_override) == n:
        shot_ids = [int(x) for x in shot_ids_override]
        counts_s: Dict[int, int] = defaultdict(int)
        for sid in shot_ids:
            counts_s[sid] += 1
        shot_lens = [counts_s[sid] for sid in shot_ids]
    else:
        shot_ids, shot_lens = _segment_shots_from_sigs(records)

    for i, r in enumerate(records):
        r["shot_id"] = int(shot_ids[i])
        r["shot_len"] = int(shot_lens[i])
        r["t"] = round(float(r.get("idx", i)) / max(fps, 1e-3), 3)

    # Step 1: Pure-pixel protection tags & film-wide clean P75/P25 reference baseline
    valid_base = []
    for r in records:
        if r.get("ok") and not is_flat_fade_px(r) and not is_impact_frame_px(r, shot_len=r["shot_len"]) and float(r.get("subj_ew", 0.0)) > 0.0:
            valid_base.append(r)

    if len(valid_base) >= 12:
        raw_lap_p75 = float(np.percentile([r["subj_lap3"] for r in valid_base], 75))
        raw_dog_p75 = float(np.percentile([r["subj_dog"] for r in valid_base], 75))
        raw_roll3_p75 = float(np.percentile([r["subj_roll3"] for r in valid_base], 75))
        raw_ew_p25 = float(np.percentile([r["subj_ew"] for r in valid_base], 25))
    elif valid_base:
        raw_lap_p75 = float(np.max([r["subj_lap3"] for r in valid_base]))
        raw_dog_p75 = float(np.max([r["subj_dog"] for r in valid_base]))
        raw_roll3_p75 = float(np.max([r["subj_roll3"] for r in valid_base]))
        raw_ew_p25 = float(np.min([r["subj_ew"] for r in valid_base]))
    else:
        raw_lap_p75, raw_dog_p75, raw_roll3_p75, raw_ew_p25 = ref_lap_floor, ref_dog_floor, 0.35, 1.80

    base_lap_p75 = max(raw_lap_p75, ref_lap_floor)
    base_dog_p75 = max(raw_dog_p75, ref_dog_floor)

    # Group by shot
    by_shot: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_shot[r["shot_id"]].append(r)

    # Step 2: Frame-level physical soft-focus & motion-blur flags
    shot_meta_out: List[Dict[str, Any]] = []
    soft_shot_ids = set()

    for sid, arr in sorted(by_shot.items()):
        slen = len(arr)
        val = [
            r for r in arr
            if r.get("ok")
            and not is_flat_fade_px(r)
            and not is_impact_frame_px(r, shot_len=slen)
            and float(r.get("subj_ew", 0.0)) > 0.0
            and int(r.get("n_tiles", 0)) >= 2
        ]
        s_dog_p75 = float(np.percentile([r["subj_dog"] for r in val], 75)) if val else 0.0
        s_dog_med = float(np.median([r["subj_dog"] for r in val])) if val else 0.0
        s_ew_med = float(np.median([r["subj_ew"] for r in val])) if val else 0.0
        s_lap_med = float(np.median([r["subj_lap3"] for r in val])) if val else 0.0
        s_r3_med = float(np.median([r["subj_roll3"] for r in val])) if val else 0.0
        s_r1_med = float(np.median([r["subj_roll1"] for r in val])) if val else 0.0
        s_mot_med = float(np.median([r.get("mot_prev", 0.0) for r in val])) if val else 0.0
        s_coh_med = float(np.median([r.get("subj_coh", 0.0) for r in val])) if val else 0.0
        s_dof_med = float(np.median([r.get("dof_ratio", 1.0) for r in val])) if val else 1.0
        s_lap_rel = s_lap_med / (base_lap_p75 + 1e-6)

        sf_cand_cnt = 0
        for r in val:
            lap_rel = r["subj_lap3"] / (base_lap_p75 + 1e-6)
            dog_ok = (r["subj_dog"] <= dog_th) and (r["subj_dog"] <= dog_rel_th * base_dog_p75)
            roll_ok = (r["subj_roll3"] <= roll3_th) or (r["subj_roll1"] <= roll1_th)
            ew_ok = r["subj_ew"] >= ew_th
            cliff_ok = lap_rel <= lap_rel_th

            # Distinguish fast-motion smear from native soft-focus low-res
            mot = float(r.get("mot_prev", 0.0))
            coh = float(r.get("subj_coh", 0.0))
            is_local_motion_dip = (s_dog_p75 >= 0.22 and r["subj_dog"] < 0.72 * s_dog_p75 and mot >= 10.0)
            is_strong_smear = (mot >= 20.0 and r["subj_roll3"] >= roll3_th + 0.015 and r["subj_roll1"] >= roll1_th + 0.015) or (
                mot >= 35.0 and coh >= 0.68 and r["subj_dog"] >= 0.145
            )
            r["_lap_rel"] = round(lap_rel, 4)
            r["_is_sf_cand"] = bool(dog_ok and roll_ok and ew_ok and cliff_ok and not is_local_motion_dip and not is_strong_smear)
            r["_is_motion_blur"] = bool(
                is_local_motion_dip
                or (is_strong_smear and (r["subj_dog"] <= 0.22 or lap_rel <= 0.35))
                or (mot >= 22.0 and r["subj_ew"] >= 2.25 and r["subj_dog"] <= 0.22 and not r["_is_sf_cand"])
            )
            if r["_is_sf_cand"]:
                sf_cand_cnt += 1

        sf_frac = sf_cand_cnt / max(1, len(val))
        # Exclude shots dominated by strong directional motion smear with higher rolloff
        shot_is_smear = (s_mot_med >= 22.0 and s_r3_med >= roll3_th + 0.015 and s_r1_med >= roll1_th + 0.015)
        shot_is_dof_sharp = (s_dof_med >= 8.0 and s_lap_rel >= 0.22) or (s_dog_med >= 0.22 and s_ew_med < 2.20)
        is_soft_shot = (
            slen >= min_shot_len
            and len(val) >= max(2, min_shot_len - 1)
            and not shot_is_smear
            and not shot_is_dof_sharp
            and (
                sf_frac >= shot_sf_frac_th
                or (
                    s_dog_med <= dog_th
                    and s_dog_med <= dog_rel_th * base_dog_p75
                    and s_ew_med >= max(ew_th, 2.40)
                    and s_lap_rel <= lap_rel_th
                    and (s_r3_med <= roll3_th or s_r1_med <= roll1_th)
                    and sf_frac >= 0.35
                )
            )
        )
        if is_soft_shot:
            soft_shot_ids.add(sid)

        shot_meta_out.append({
            "shot_id": int(sid),
            "start_frame": int(arr[0]["idx"]),
            "end_frame": int(arr[-1]["idx"]),
            "start_sec": arr[0]["t"],
            "end_sec": arr[-1]["t"],
            "num_frames": slen,
            "valid_frames": len(val),
            "sf_cand_frames": sf_cand_cnt,
            "sf_frac": round(sf_frac, 3),
            "is_soft_focus_shot": bool(is_soft_shot),
            "med_lap3": round(s_lap_med, 1),
            "med_lap_rel": round(s_lap_rel, 4),
            "med_dog": round(s_dog_med, 4),
            "med_roll3": round(s_r3_med, 3),
            "med_roll1": round(s_r1_med, 3),
            "med_ew": round(s_ew_med, 3),
            "med_mot": round(s_mot_med, 2),
            "med_coh": round(s_coh_med, 3),
            "med_dof_ratio": round(s_dof_med, 2),
        })

    # Step 3: Final per-frame class & routing
    class_counts: Dict[str, int] = defaultdict(int)
    soft_focus_frames: List[int] = []
    frames_out: List[Dict[str, Any]] = []

    for r in records:
        sid = r["shot_id"]
        slen = r["shot_len"]
        if is_impact_frame_px(r, shot_len=slen):
            cls = "PROTECT_IMPACT_FRAME"
            route = "KEEP"
        elif is_flat_fade_px(r):
            cls = "PROTECT_FLAT_FADE"
            route = "KEEP"
        elif not r.get("ok") or float(r.get("subj_ew", 0.0)) <= 0.0 or int(r.get("n_tiles", 0)) < 2:
            cls = "PROTECT_LOW_DETAIL"
            route = "KEEP"
        elif sid in soft_shot_ids:
            # Frame-level safeguard: keep already sharp frames inside a soft-focus shot untouched!
            lap_rel = float(r.get("_lap_rel", r["subj_lap3"] / (base_lap_p75 + 1e-6)))
            already_sharp = (
                r["subj_dog"] >= 0.24
                or r["subj_ew"] < 2.10
                or lap_rel >= 0.40
            )
            mot = float(r.get("mot_prev", 0.0))
            extreme_smear = (mot >= 20.0 and r["subj_roll3"] >= roll3_th + 0.025 and r["subj_roll1"] >= roll1_th + 0.025)
            if already_sharp:
                cls = "ORIG_CLEAN"
                route = "KEEP"
            elif extreme_smear:
                cls = "BLUR_MOTION"
                route = "TIER1_AI_REDRAW"
            elif r.get("_is_sf_cand") or (r["subj_dog"] <= dog_th + 0.015 and r["subj_ew"] >= ew_th - 0.10 and lap_rel <= lap_rel_th + 0.05):
                cls = "SOFT_FOCUS_LOWRES"
                route = "TIER0_5_SOFT_FOCUS_SR"
                soft_focus_frames.append(int(r["idx"]))
            else:
                cls = "BLUR_MOTION" if r.get("_is_motion_blur") else "ORIG_CLEAN"
                route = "TIER1_AI_REDRAW" if cls == "BLUR_MOTION" else "KEEP"
        elif r.get("_is_motion_blur"):
            cls = "BLUR_MOTION"
            route = "TIER1_AI_REDRAW"
        elif float(r.get("dof_ratio", 1.0)) >= 6.0 and r["subj_dog"] >= 0.22:
            cls = "KEEP_DOF_SHARP"
            route = "KEEP"
        else:
            cls = "ORIG_CLEAN"
            route = "KEEP"

        class_counts[cls] += 1
        # Soft-focus severity score in [0, 1] for timeline visualization
        if r.get("ok") and float(r.get("subj_ew", 0.0)) > 0.0:
            s_dog = float(np.clip((0.24 - r["subj_dog"]) / 0.14, 0.0, 1.0))
            s_ew = float(np.clip((r["subj_ew"] - 1.9) / 1.8, 0.0, 1.0))
            s_lap = float(np.clip((0.35 - (r["subj_lap3"] / (base_lap_p75 + 1e-6))) / 0.30, 0.0, 1.0))
            sf_score = round(0.45 * s_dog + 0.30 * s_ew + 0.25 * s_lap, 3)
        else:
            sf_score = 0.0

        clean = {k: v for k, v in r.items() if not k.startswith("_")}
        clean["soft_focus_class"] = cls
        clean["recommended_route"] = route
        clean["soft_focus_score"] = sf_score
        clean["lap_rel_film_p75"] = round(float(r.get("_lap_rel", 0.0)), 4) if r.get("ok") else None
        frames_out.append(clean)

    soft_shots_list = [s for s in shot_meta_out if s["is_soft_focus_shot"]]
    return {
        "summary": {
            "total_frames": n,
            "num_shots": len(shot_meta_out),
            "soft_focus_shots_count": len(soft_shots_list),
            "soft_focus_frames_count": len(soft_focus_frames),
            "soft_focus_pct": round(100.0 * len(soft_focus_frames) / max(1, n), 2),
            "class_counts": dict(sorted(class_counts.items())),
        },
        "baseline": {
            "valid_clean_pool": len(valid_base),
            "raw_lap_p75": round(raw_lap_p75, 1),
            "eff_lap_p75": round(base_lap_p75, 1),
            "raw_dog_p75": round(raw_dog_p75, 4),
            "eff_dog_p75": round(base_dog_p75, 4),
            "raw_roll3_p75": round(raw_roll3_p75, 3),
            "raw_ew_p25": round(raw_ew_p25, 3),
        },
        "thresholds": {
            "dog_th": dog_th,
            "dog_rel_th": dog_rel_th,
            "ew_th": ew_th,
            "lap_rel_th": lap_rel_th,
            "roll3_th": roll3_th,
            "roll1_th": roll1_th,
            "min_shot_len": min_shot_len,
            "shot_sf_frac_th": shot_sf_frac_th,
        },
        "soft_focus_shots": soft_shots_list,
        "soft_focus_frames": soft_focus_frames,
        "shots": shot_meta_out,
        "frames": frames_out,
    }


def _compute_temporal_sigs(records: List[Dict[str, Any]]) -> None:
    prev_sig = None
    prev_hist = None
    for r in records:
        sig_arr = r.pop("_sig", None)
        if sig_arr is None and "_sig_hex" in r:
            sig_arr = np.frombuffer(bytes.fromhex(r.pop("_sig_hex")), dtype=np.uint8)
        hist_arr = r.pop("_hist", None)
        if hist_arr is None and "_hist_hex" in r:
            hist_arr = np.frombuffer(bytes.fromhex(r.pop("_hist_hex")), dtype=np.float32).reshape(16, 16)

        if sig_arr is not None:
            sig_f = sig_arr.astype(np.float32)
            r["mot_prev"] = round(float(np.abs(sig_f - prev_sig).mean()), 2) if prev_sig is not None else 0.0
            prev_sig = sig_f
        else:
            r["mot_prev"] = 0.0

        if hist_arr is not None and prev_hist is not None:
            r["hist_corr"] = round(float(cv2.compareHist(prev_hist, hist_arr, cv2.HISTCMP_CORREL)), 4)
        else:
            r["hist_corr"] = 1.0
        if hist_arr is not None:
            prev_hist = hist_arr


def _list_frame_files(frames_dir: Path) -> List[Tuple[int, str]]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    items: List[Tuple[int, str]] = []
    for p in sorted(frames_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        m = re.search(r"(\d+)$", p.stem)
        if m:
            items.append((int(m.group(1)), str(p)))
    items.sort(key=lambda x: x[0])
    return items


def analyze_video_soft_focus(
    video_path: str | Path,
    top_crop_frac: float = 0.02,
    sub_band_frac: float = 0.17,
    shot_ids_override: Optional[Sequence[int]] = None,
    **classify_kwargs: Any,
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    records: List[Dict[str, Any]] = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        records.append(analyze_frame_features(fr, idx=idx, top_crop_frac=top_crop_frac, sub_band_frac=sub_band_frac, include_sig=True))
        idx += 1
    cap.release()
    _compute_temporal_sigs(records)
    rep = classify_soft_focus_records(records, fps=fps, shot_ids_override=shot_ids_override, **classify_kwargs)
    rep["source"] = str(Path(video_path).resolve())
    rep["fps"] = round(fps, 6)
    return rep


def analyze_frames_dir_soft_focus(
    frames_dir: str | Path,
    fps: float = 24.0,
    workers: int = 0,
    top_crop_frac: float = 0.02,
    sub_band_frac: float = 0.17,
    shot_ids_override: Optional[Sequence[int]] = None,
    **classify_kwargs: Any,
) -> Dict[str, Any]:
    items = _list_frame_files(Path(frames_dir))
    if not items:
        raise FileNotFoundError(f"No numbered frame images found in: {frames_dir}")
    tasks = [(idx, p, top_crop_frac, sub_band_frac) for idx, p in items]
    n_workers = workers if workers > 0 else min(max(1, os.cpu_count() or 4), 12)
    t0 = time.time()
    if n_workers > 1 and len(tasks) > 8:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            records = list(ex.map(_analyze_path_worker, tasks, chunksize=32))
    else:
        records = [_analyze_path_worker(t) for t in tasks]
    _compute_temporal_sigs(records)
    rep = classify_soft_focus_records(records, fps=fps, shot_ids_override=shot_ids_override, **classify_kwargs)
    rep["source"] = str(Path(frames_dir).resolve())
    rep["fps"] = round(fps, 6)
    rep["elapsed_s"] = round(time.time() - t0, 2)
    return rep


def render_timeline_chart(report: Dict[str, Any], out_path: str | Path, title: str = "") -> str:
    """Render a clean multi-track timeline PNG/JPG of soft-focus signals & detected shots."""
    from PIL import Image, ImageDraw, ImageFont

    def _font(sz: int, bold: bool = False):
        for p in (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
        ):
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, size=sz)
                except Exception:
                    pass
        return ImageFont.load_default()

    frames = report["frames"]
    n = len(frames)
    fps = float(report.get("fps", 24.0))
    W, H = 1920, 760
    ml, mr = 86, 36
    pw = W - ml - mr
    img = Image.new("RGB", (W, H), (14, 17, 24))
    draw = ImageDraw.Draw(img)

    summ = report["summary"]
    base = report["baseline"]
    th = report["thresholds"]
    hdr_title = title or f"Auto Soft-Focus Detection Timeline ({n}f, {n/fps:.1f}s) — {summ['soft_focus_shots_count']} shots / {summ['soft_focus_frames_count']}f ({summ['soft_focus_pct']:.1f}%)"
    draw.text((ml, 18), hdr_title, font=_font(24, True), fill=(242, 246, 255))
    draw.text(
        (ml, 50),
        f"De-confounded Top-3 Subject Tiles (no bottom 17% sub, no top 2%, no impact/fade) | Film P75 Lap={base['eff_lap_p75']:.0f} DoG={base['eff_dog_p75']:.3f} | Thresholds: DoG≤{th['dog_th']} EW≥{th['ew_th']}px Lap≤{th['lap_rel_th']*100:.0f}%P75",
        font=_font(14, False),
        fill=(165, 178, 198),
    )

    def fx(i: int) -> int:
        return ml + int(round((i / max(1, n - 1)) * pw))

    tracks = [
        ("subj_dog", "DoG HF/MF\n(low = soft)", 96, 150, 0.0, 0.55, th["dog_th"], (90, 210, 255)),
        ("subj_ew", "Edge Width\n(px, high=soft)", 276, 150, 1.0, 5.0, th["ew_th"], (255, 175, 80)),
        ("lap_rel_film_p75", "Lap / P75\n(low = cliff)", 456, 140, 0.0, 1.2, th["lap_rel_th"], (120, 245, 155)),
    ]

    # Shade detected soft-focus intervals vertically behind all tracks
    for s in report.get("soft_focus_shots", []):
        x0, x1 = fx(s["start_frame"]), max(fx(s["start_frame"]) + 2, fx(s["end_frame"]))
        draw.rectangle([x0, 96, x1, 676], fill=(55, 28, 32))

    # Draw tracks
    for key, label, ty, th_px, vmin, vmax, thresh, col in tracks:
        draw.rectangle([ml, ty, ml + pw, ty + th_px], outline=(48, 56, 72), width=1)
        draw.text((10, ty + th_px // 2 - 18), label, font=_font(13, True), fill=(205, 215, 232))
        # Threshold dashed line
        ty_th = ty + th_px - int(np.clip((thresh - vmin) / (vmax - vmin), 0, 1) * th_px)
        for xx in range(ml, ml + pw, 12):
            draw.line([xx, ty_th, min(ml + pw, xx + 6), ty_th], fill=(255, 95, 95), width=1)
        # Plot per-frame (downsample smoothly to pixels)
        pts = []
        step = max(1, n // pw)
        for i in range(0, n, step):
            chunk = [frames[j].get(key) for j in range(i, min(n, i + step)) if frames[j].get("ok") and frames[j].get(key) is not None and float(frames[j].get(key)) > 0]
            if not chunk:
                continue
            v = float(np.median(chunk))
            y = ty + th_px - int(np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0) * th_px)
            pts.append((fx(i), y))
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=2)

    # Bottom class ribbon
    ry, rh = 626, 48
    draw.rectangle([ml, ry, ml + pw, ry + rh], fill=(24, 28, 38), outline=(55, 64, 80))
    draw.text((10, ry + 14), "Route Class", font=_font(13, True), fill=(220, 228, 240))
    palette = {
        "SOFT_FOCUS_LOWRES": (255, 78, 78),
        "BLUR_MOTION": (255, 195, 55),
        "PROTECT_IMPACT_FRAME": (185, 115, 255),
        "PROTECT_FLAT_FADE": (70, 76, 92),
        "PROTECT_LOW_DETAIL": (70, 76, 92),
        "KEEP_DOF_SHARP": (60, 200, 185),
        "ORIG_CLEAN": (45, 108, 72),
    }
    for i, fm in enumerate(frames):
        x0 = fx(i)
        x1 = max(x0 + 1, fx(i + 1) if i + 1 < n else x0 + 1)
        draw.rectangle([x0, ry + 1, x1, ry + rh - 1], fill=palette.get(fm["soft_focus_class"], (50, 50, 60)))

    # Time axis ticks + labels
    dur = n / max(fps, 1e-3)
    tick_s = 10 if dur >= 60 else (5 if dur >= 20 else 2)
    for tsec in range(0, int(dur) + 1, tick_s):
        fi = int(round(tsec * fps))
        if fi >= n:
            break
        tx = fx(fi)
        draw.line([tx, ry + rh, tx, ry + rh + 7], fill=(160, 172, 190), width=1)
        draw.text((tx - 12, ry + rh + 10), f"{tsec}s", font=_font(12, False), fill=(175, 188, 208))

    # Group nearby soft-focus shots (gap <= 10 frames) into clean non-overlapping cluster labels
    clusters: List[Dict[str, Any]] = []
    for s in sorted(report.get("soft_focus_shots", []), key=lambda x: x["start_frame"]):
        if clusters and s["start_frame"] - clusters[-1]["end_frame"] <= 10:
            clusters[-1]["end_frame"] = s["end_frame"]
            clusters[-1]["end_sec"] = s["end_sec"]
            clusters[-1]["shots"] += 1
            clusters[-1]["frames"] += s["num_frames"]
        else:
            clusters.append({
                "start_frame": s["start_frame"],
                "end_frame": s["end_frame"],
                "start_sec": s["start_sec"],
                "end_sec": s["end_sec"],
                "shots": 1,
                "frames": s["num_frames"],
                "sid": s["shot_id"],
            })
    prev_label_right = -999
    for cl in clusters:
        if cl["frames"] < 8:
            continue
        xm = fx((cl["start_frame"] + cl["end_frame"]) // 2)
        if cl["shots"] > 1:
            txt = f"{cl['start_sec']:.0f}-{cl['end_sec']:.0f}s ({cl['shots']}shots)"
        else:
            txt = f"S{cl['sid']} {cl['start_sec']:.0f}-{cl['end_sec']:.0f}s"
        lx_txt = max(ml, min(W - 160, xm - len(txt) * 3))
        if lx_txt < prev_label_right + 12:
            lx_txt = prev_label_right + 12
        draw.text((lx_txt, 74), txt, font=_font(12, True), fill=(255, 138, 138))
        prev_label_right = lx_txt + len(txt) * 7

    # Legend
    lx = ml
    for lbl, col in [
        ("SOFT_FOCUS_LOWRES (Tier-0.5 SR)", palette["SOFT_FOCUS_LOWRES"]),
        ("BLUR_MOTION (Tier-1 AI)", palette["BLUR_MOTION"]),
        ("IMPACT (Protect)", palette["PROTECT_IMPACT_FRAME"]),
        ("KEEP_DOF_SHARP", palette["KEEP_DOF_SHARP"]),
        ("ORIG_CLEAN", palette["ORIG_CLEAN"]),
    ]:
        draw.rectangle([lx, 718, lx + 16, 734], fill=col)
        draw.text((lx + 22, 717), lbl, font=_font(13, False), fill=(210, 220, 236))
        lx += len(lbl) * 9 + 46

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_p), quality=92)
    return str(out_p.resolve())


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-signal de-confounded automatic soft-focus / low-res detector.")
    ap.add_argument("--video", default="", help="Source video path")
    ap.add_argument("--frames-dir", default="", help="Directory of numbered frame images (read-only)")
    ap.add_argument("--fps", type=float, default=24.0, help="FPS used with --frames-dir (default: 24.0)")
    ap.add_argument("--metrics-in", default="", help="Optional metrics.json or meta_shots.json providing shot_id per frame")
    ap.add_argument("--out-json", required=True, help="Output soft_focus_report.json path")
    ap.add_argument("--timeline-img", default="", help="Optional output timeline visualization JPG/PNG")
    ap.add_argument("--workers", type=int, default=0, help="Worker processes for --frames-dir (0=auto)")
    ap.add_argument("--top-crop-frac", type=float, default=0.02)
    ap.add_argument("--sub-band-frac", type=float, default=0.17)
    ap.add_argument("--dog-th", type=float, default=0.165)
    ap.add_argument("--dog-rel-th", type=float, default=0.48)
    ap.add_argument("--ew-th", type=float, default=2.35)
    ap.add_argument("--lap-rel-th", type=float, default=0.25)
    ap.add_argument("--roll3-th", type=float, default=0.285)
    ap.add_argument("--roll1-th", type=float, default=0.255)
    ap.add_argument("--min-shot-len", type=int, default=4)
    ap.add_argument("--shot-sf-frac-th", type=float, default=0.50)
    args = ap.parse_args()

    if not args.video and not args.frames_dir:
        ap.error("Provide either --video or --frames-dir.")

    shot_ids_override = None
    if args.metrics_in:
        mdata = read_json(args.metrics_in)
        flist = mdata.get("frames") if isinstance(mdata, dict) else None
        if isinstance(flist, list) and flist and "shot_id" in flist[0]:
            shot_ids_override = [int(f["shot_id"]) for f in flist]

    kwargs = dict(
        dog_th=args.dog_th,
        dog_rel_th=args.dog_rel_th,
        ew_th=args.ew_th,
        lap_rel_th=args.lap_rel_th,
        roll3_th=args.roll3_th,
        roll1_th=args.roll1_th,
        min_shot_len=args.min_shot_len,
        shot_sf_frac_th=args.shot_sf_frac_th,
    )
    if args.frames_dir:
        rep = analyze_frames_dir_soft_focus(
            args.frames_dir,
            fps=args.fps,
            workers=args.workers,
            top_crop_frac=args.top_crop_frac,
            sub_band_frac=args.sub_band_frac,
            shot_ids_override=shot_ids_override,
            **kwargs,
        )
    else:
        rep = analyze_video_soft_focus(
            args.video,
            top_crop_frac=args.top_crop_frac,
            sub_band_frac=args.sub_band_frac,
            shot_ids_override=shot_ids_override,
            **kwargs,
        )

    atomic_write_json(args.out_json, rep)
    if args.timeline_img:
        render_timeline_chart(rep, args.timeline_img)

    print(json.dumps({
        "summary": rep["summary"],
        "baseline": rep["baseline"],
        "soft_focus_shots": [
            {
                "shot_id": s["shot_id"],
                "range": [s["start_frame"], s["end_frame"]],
                "sec": [s["start_sec"], s["end_sec"]],
                "num_frames": s["num_frames"],
                "sf_frac": s["sf_frac"],
                "med_dog": s["med_dog"],
                "med_ew": s["med_ew"],
                "med_lap_rel": s["med_lap_rel"],
            }
            for s in rep["soft_focus_shots"]
        ],
        "out_json": str(Path(args.out_json).resolve()),
        "timeline_img": str(Path(args.timeline_img).resolve()) if args.timeline_img else None,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
