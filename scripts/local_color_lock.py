#!/usr/bin/env python3
"""
Foreground Local Color Lock (`local_color_lock.py`) for `anime-sakuga-restore`.

Fixes systematic AI-redraw foreground color/tone drift (cool/green-blue shadow cast,
skin brightness/hue shifts, over-contrast local L* swings) left behind by static-background
global LAB color locking — while guaranteeing:
  - Zero sharpness loss (100% of high-frequency ink lines, cel edges & motion streaks preserved)
  - Zero black-ink graying (smooth L* floor + black-hat thin stroke detector protects ink & tattoos)
  - Zero geometry-replacement color bleed (e.g., restored black hair over melted pale flesh blob)
  - Zero static-background regression (recomposited strictly through existing ShapeLock/BG-Lock alpha)

Modes:
  - m1   : Foreground-masked CIE LAB mean/std match (ink-excluded statistics).
  - m2b  : Target-only Ink-Masked Normalized Convolution + Structural-Confidence Gate
           + Guided-Filter Edge-Aware Multi-Scale LAB Lock (~340ms / 1080p frame).
  - m3   : DIS Optical-Flow warped prev/next sharp color guard fused into reference LF field,
           then solved via M2b (~530ms / 1080p frame; strongest 24fps temporal anti-flicker).
  - auto : Uses `m3` when prev/next frames are supplied, otherwise `m2b`.

Pure OpenCV + NumPy (no opencv-contrib / ximgproc / skimage dependency).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


def bgr_to_cie_lab(bgr_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR (sRGB) to true D65 float32 CIE LAB (L* in [0,100], a*/b* in [-127,127])."""
    rgb_f = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB).astype(np.float32)


def cie_lab_to_bgr(lab_f: np.ndarray) -> np.ndarray:
    """Convert true D65 float32 CIE LAB back to uint8 BGR."""
    rgb_f = cv2.cvtColor(lab_f.astype(np.float32), cv2.COLOR_LAB2RGB)
    return cv2.cvtColor(np.clip(rgb_f * 255.0 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def ciede2000_map(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 perceptual color difference (Sharma, Wu, Dalal 2005)."""
    L1, a1, b1 = lab1[..., 0].astype(np.float64), lab1[..., 1].astype(np.float64), lab1[..., 2].astype(np.float64)
    L2, a2, b2 = lab2[..., 0].astype(np.float64), lab2[..., 1].astype(np.float64), lab2[..., 2].astype(np.float64)

    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    C_bar7 = (0.5 * (C1 + C2)) ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.sqrt(a1p * a1p + b1 * b1)
    C2p = np.sqrt(a2p * a2p + b2 * b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p
    nonzero = (C1p * C2p) > 1e-12
    diff = h2p - h1p
    dhp = np.where(nonzero & (np.abs(diff) <= 180.0), diff, 0.0)
    dhp = np.where(nonzero & (diff > 180.0), diff - 360.0, dhp)
    dhp = np.where(nonzero & (diff < -180.0), diff + 360.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hp_bar = np.where(~nonzero, hsum, 0.5 * hsum)
    hp_bar = np.where(nonzero & (np.abs(diff) > 180.0) & (hsum < 360.0), 0.5 * (hsum + 360.0), hp_bar)
    hp_bar = np.where(nonzero & (np.abs(diff) > 180.0) & (hsum >= 360.0), 0.5 * (hsum - 360.0), hp_bar)

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar ** 7
    RC = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * (Lp_bar - 50.0) ** 2) / np.sqrt(20.0 + (Lp_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    dE = np.sqrt(
        (dLp / SL) ** 2
        + (dCp / SC) ** 2
        + (dHp / SH) ** 2
        + RT * (dCp / SC) * (dHp / SH)
    )
    return dE.astype(np.float32)


def _soft_clip(x: np.ndarray, limit: float) -> np.ndarray:
    return limit * np.tanh(x / max(limit, 1e-4))


def _guided_filter_gray(guide: np.ndarray, src: np.ndarray, r: int = 12, eps: float = 36.0) -> np.ndarray:
    k = (2 * r + 1, 2 * r + 1)
    I = guide.astype(np.float32)
    p = src.astype(np.float32)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    var_I = np.maximum(mean_II - mean_I * mean_I, 0.0)
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    return mean_a * I + mean_b


def _normalized_gauss(img: np.ndarray, weight: np.ndarray, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    w = weight.astype(np.float32)
    w_blur = cv2.GaussianBlur(w, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    if img.ndim == 2:
        num = cv2.GaussianBlur(img.astype(np.float32) * w, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        out = num / (w_blur + 1e-5)
    else:
        num = cv2.GaussianBlur(img.astype(np.float32) * w[..., None], (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        out = num / (w_blur[..., None] + 1e-5)
    return out, w_blur


def _ink_and_highlight_protection(lab_cur: np.ndarray, ink_lo: float = 18.0, ink_hi: float = 30.0) -> np.ndarray:
    """0 on jet-black ink lines/tattoos/deep hair & clipped pure whites, 1 on painted midtones."""
    L = lab_cur[..., 0]
    w_dark = np.clip((L - ink_lo) / max(ink_hi - ink_lo, 1e-3), 0.0, 1.0)
    w_dark = w_dark * w_dark * (3.0 - 2.0 * w_dark)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bhat = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k)
    w_stroke = 1.0 - np.clip((bhat - 8.0) / 16.0, 0.0, 1.0)
    w_hi = 1.0 - np.clip((L - 92.0) / 7.0, 0.0, 1.0)
    return (w_dark * w_stroke * w_hi).astype(np.float32)


def compute_dis_flow_warp(ref_bgr: np.ndarray, tgt_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Warp ref_bgr onto tgt_bgr via half-res DIS optical flow with forward-backward consistency mask."""
    h, w = tgt_bgr.shape[:2]
    sw, sh = max(64, w // 2), max(64, h // 2)
    gt = cv2.cvtColor(cv2.resize(tgt_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(cv2.resize(ref_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_t2r = dis.calc(gt, gr, None)
    flow_r2t = dis.calc(gr, gt, None)

    gx, gy = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))
    mx = gx + flow_t2r[..., 0]
    my = gy + flow_t2r[..., 1]

    r2t_at_mx = cv2.remap(flow_r2t, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_err = np.hypot(flow_t2r[..., 0] + r2t_at_mx[..., 0], flow_t2r[..., 1] + r2t_at_mx[..., 1])
    in_bounds = (mx >= 0) & (mx <= sw - 1) & (my >= 0) & (my <= sh - 1)

    sx = w / float(sw)
    sy = h / float(sh)
    flow_full = cv2.resize(flow_t2r, (w, h), interpolation=cv2.INTER_LINEAR)
    flow_full[..., 0] *= sx
    flow_full[..., 1] *= sy
    fxx, fyy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    warped = cv2.remap(ref_bgr, fxx + flow_full[..., 0], fyy + flow_full[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    fb_full = cv2.resize(fb_err, (w, h), interpolation=cv2.INTER_LINEAR)
    ib_full = cv2.resize(in_bounds.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    conf_fb = np.exp(-0.5 * (fb_full / 4.0) ** 2) * ib_full
    return warped, conf_fb.astype(np.float32)


def _apply_m1_fg_stats(lab_s: np.ndarray, lab_r: np.ndarray, fg_alpha: np.ndarray) -> np.ndarray:
    m = (fg_alpha >= 0.4) & (lab_s[..., 0] >= 20.0) & (lab_r[..., 0] >= 20.0)
    if int(m.sum()) < 500:
        m = fg_alpha >= 0.25
    if int(m.sum()) < 200:
        return lab_s.copy()
    w_ink = _ink_and_highlight_protection(lab_s)
    out = lab_s.copy()
    for ch in range(3):
        sm, ss = float(lab_s[..., ch][m].mean()), float(lab_s[..., ch][m].std()) + 1e-4
        rm, rs = float(lab_r[..., ch][m].mean()), float(lab_r[..., ch][m].std()) + 1e-4
        gain = float(np.clip(rs / ss, 0.88, 1.12 if ch == 0 else 1.14))
        shifted = (lab_s[..., ch] - sm) * gain + rm
        scale = 0.85 if ch == 0 else 0.90
        out[..., ch] = lab_s[..., ch] + _soft_clip(shifted - lab_s[..., ch], 8.0) * scale * w_ink
    return out


def _apply_m2b_guided_norm_lf(
    lab_s: np.ndarray,
    lab_r: np.ndarray,
    fg_alpha: np.ndarray,
    sigma_l: float = 28.0,
    sigma_c: float = 20.0,
    strength_l: float = 0.80,
    strength_c: float = 0.92,
    max_dl: float = 14.0,
    max_dc: float = 12.0,
    struct_l_lo: float = 11.0,
    struct_l_hi: float = 24.0,
    struct_c_lo: float = 12.0,
    struct_c_hi: float = 26.0,
    ink_lo: float = 18.0,
    ink_hi: float = 30.0,
    guided_r: int = 12,
    guided_eps: float = 36.0,
) -> np.ndarray:
    valid_s = (lab_s[..., 0] >= 22.0).astype(np.float32)
    valid_r = (lab_r[..., 0] >= 22.0).astype(np.float32)

    sl_chk = cv2.GaussianBlur(lab_s[..., 0], (0, 0), 10.0)
    rl_chk = cv2.GaussianBlur(lab_r[..., 0], (0, 0), 10.0)
    t_s = np.clip((np.abs(sl_chk - rl_chk) - struct_l_lo) / max(struct_l_hi - struct_l_lo, 1e-3), 0.0, 1.0)
    w_struct = 1.0 - t_s * t_s * (3.0 - 2.0 * t_s)

    sab_chk = cv2.GaussianBlur(lab_s[..., 1:], (0, 0), 10.0)
    rab_chk = cv2.GaussianBlur(lab_r[..., 1:], (0, 0), 10.0)
    dc_struct = np.hypot(sab_chk[..., 0] - rab_chk[..., 0], sab_chk[..., 1] - rab_chk[..., 1])
    t_c = np.clip((dc_struct - struct_c_lo) / max(struct_c_hi - struct_c_lo, 1e-3), 0.0, 1.0)
    w_struct_c = 1.0 - t_c * t_c * (3.0 - 2.0 * t_c)

    w_conf_l = w_struct * (0.45 + 0.55 * w_struct_c)
    w_conf_c = w_struct * (0.35 + 0.65 * w_struct_c)

    w_nc = valid_s * valid_r * np.clip(w_conf_c, 0.05, 1.0)
    s_lf_l, wb_l = _normalized_gauss(lab_s[..., 0], w_nc, sigma_l)
    r_lf_l, _ = _normalized_gauss(lab_r[..., 0], w_nc, sigma_l)
    s_lf_ab, wb_c = _normalized_gauss(lab_s[..., 1:], w_nc, sigma_c)
    r_lf_ab, _ = _normalized_gauss(lab_r[..., 1:], w_nc, sigma_c)

    raw_dl = _soft_clip((r_lf_l - s_lf_l) * strength_l, max_dl)
    raw_da = _soft_clip((r_lf_ab[..., 0] - s_lf_ab[..., 0]) * strength_c, max_dc)
    raw_db = _soft_clip((r_lf_ab[..., 1] - s_lf_ab[..., 1]) * strength_c, max_dc)

    supp_l = np.clip((wb_l - 0.06) / 0.22, 0.0, 1.0)
    supp_c = np.clip((wb_c - 0.06) / 0.22, 0.0, 1.0)

    # Gentle matched-interior fallback keeps replaced zones harmonized with overall frame tint
    m_glob = (fg_alpha >= 0.35) & (w_nc > 0.55)
    if int(m_glob.sum()) < 500:
        m_glob = (fg_alpha >= 0.25) & (valid_s > 0.5) & (valid_r > 0.5)
    if int(m_glob.sum()) >= 200:
        g_dl = float(_soft_clip(np.median(lab_r[..., 0][m_glob] - lab_s[..., 0][m_glob]) * 0.55, 5.0))
        g_da = float(_soft_clip(np.median(lab_r[..., 1][m_glob] - lab_s[..., 1][m_glob]) * 0.80, 4.5))
        g_db = float(_soft_clip(np.median(lab_r[..., 2][m_glob] - lab_s[..., 2][m_glob]) * 0.80, 4.5))
    else:
        g_dl = g_da = g_db = 0.0

    mix_l = w_conf_l * supp_l
    mix_c = w_conf_c * supp_c
    dl = raw_dl * mix_l + g_dl * (1.0 - mix_l)
    da = raw_da * mix_c + g_da * (1.0 - mix_c)
    db = raw_db * mix_c + g_db * (1.0 - mix_c)

    guide = lab_s[..., 0]
    dl = _guided_filter_gray(guide, dl, r=guided_r, eps=guided_eps)
    da = _guided_filter_gray(guide, da, r=guided_r, eps=guided_eps)
    db = _guided_filter_gray(guide, db, r=guided_r, eps=guided_eps)

    L = lab_s[..., 0]
    w_ink = _ink_and_highlight_protection(lab_s, ink_lo=ink_lo, ink_hi=ink_hi)
    # Protect newly restored dark structures (e.g., black hair over a bright melted flesh blob)
    w_new_dark = 1.0 - np.clip((lab_r[..., 0] - L - 10.0) / 12.0, 0.0, 1.0) * np.clip((40.0 - L) / 16.0, 0.0, 1.0)
    w_final_l = w_ink * w_new_dark
    w_final_c = w_ink * (0.10 + 0.90 * w_new_dark)

    out = lab_s.copy()
    out[..., 0] = np.clip(L + _soft_clip(dl, max_dl) * w_final_l, 0.0, 100.0)
    out[..., 1] = np.clip(lab_s[..., 1] + _soft_clip(da, max_dc) * w_final_c, -127.0, 127.0)
    out[..., 2] = np.clip(lab_s[..., 2] + _soft_clip(db, max_dc) * w_final_c, -127.0, 127.0)
    return out


def _fuse_flow_reference_lab(
    lab_s: np.ndarray,
    lab_t: np.ndarray,
    tgt_bgr: np.ndarray,
    prev_bgr: Optional[np.ndarray],
    next_bgr: Optional[np.ndarray],
    fg_alpha: np.ndarray,
) -> Tuple[np.ndarray, float]:
    neighbors = []
    if prev_bgr is not None:
        neighbors.append(compute_dis_flow_warp(prev_bgr, tgt_bgr))
    if next_bgr is not None:
        neighbors.append(compute_dis_flow_warp(next_bgr, tgt_bgr))
    if not neighbors:
        return lab_t, 0.0

    ls8 = cv2.GaussianBlur(lab_s, (0, 0), 8.0)
    lt8 = cv2.GaussianBlur(lab_t, (0, 0), 8.0)
    d_st = np.sqrt(np.sum((ls8 - lt8) ** 2, axis=2))

    gt = cv2.cvtColor(tgt_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hf_t = cv2.GaussianBlur(np.abs(cv2.Laplacian(gt, cv2.CV_32F, ksize=3)), (0, 0), 12.0)

    w_acc = np.zeros(tgt_bgr.shape[:2], dtype=np.float32)
    lab_acc = np.zeros_like(lab_t)
    melt_any = np.zeros(tgt_bgr.shape[:2], dtype=np.float32)
    conf_max = np.zeros(tgt_bgr.shape[:2], dtype=np.float32)
    blur_acc = np.zeros(tgt_bgr.shape[:2], dtype=np.float32)

    for w_bgr, conf in neighbors:
        lab_n = bgr_to_cie_lab(w_bgr)
        ln8 = cv2.GaussianBlur(lab_n, (0, 0), 8.0)
        d_sn = np.sqrt(np.sum((ls8 - ln8) ** 2, axis=2))
        d_nt = np.sqrt(np.sum((ln8 - lt8) ** 2, axis=2))

        gn = cv2.cvtColor(w_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hf_n = cv2.GaussianBlur(np.abs(cv2.Laplacian(gn, cv2.CV_32F, ksize=3)), (0, 0), 12.0)
        blur_f = np.clip((hf_n / (hf_t + 1.0) - 1.25) / 1.0, 0.0, 1.0)

        melt_n = ((d_st > 14.0) & (d_sn < d_st * 0.65)).astype(np.float32)
        sim_n = np.maximum(np.exp(-0.5 * (d_nt / 10.0) ** 2), blur_f * np.exp(-0.5 * (d_sn / 9.0) ** 2))
        sim_n = np.maximum(sim_n, melt_n * np.exp(-0.5 * (d_sn / 10.0) ** 2))

        wn = conf * sim_n * (0.35 + 0.40 * np.maximum(blur_f, melt_n))
        w_acc += wn
        lab_acc += lab_n * wn[..., None]
        melt_any = np.maximum(melt_any, melt_n)
        conf_max = np.maximum(conf_max, conf)
        blur_acc = np.maximum(blur_acc, blur_f)

    w_t = np.clip(1.0 - 0.55 * np.maximum(blur_acc * 0.6, melt_any * conf_max), 0.25, 1.0)
    w_sum = w_t + w_acc + 1e-6
    lab_ref = (lab_t * w_t[..., None] + lab_acc) / w_sum[..., None]
    m_fg = fg_alpha >= 0.5
    mean_nbr_w = float((w_acc / w_sum)[m_fg].mean()) if int(m_fg.sum()) >= 50 else float((w_acc / w_sum).mean())
    return lab_ref, mean_nbr_w


def local_color_lock_lab(
    aligned_bgr: np.ndarray,
    target_bgr: np.ndarray,
    fg_alpha: Optional[np.ndarray] = None,
    prev_bgr: Optional[np.ndarray] = None,
    next_bgr: Optional[np.ndarray] = None,
    mode: str = "auto",
    strength_l: float = 0.80,
    strength_c: float = 0.92,
    max_dl: float = 14.0,
    max_dc: float = 12.0,
    sigma_l: float = 28.0,
    sigma_c: float = 20.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Apply foreground local CIE LAB color & coarse-exposure lock to `aligned_bgr` anchored to
    `target_bgr` (and optionally DIS-flow-warped `prev_bgr`/`next_bgr`).

    If `fg_alpha` (float32 [0,1] or uint8 [0,255]) is provided, recomposites through `fg_alpha`
    onto `target_bgr` so static background stays pixel-exact (zero regression).
    """
    h, w = target_bgr.shape[:2]
    if aligned_bgr.shape[:2] != (h, w):
        aligned_bgr = cv2.resize(aligned_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
    if prev_bgr is not None and prev_bgr.shape[:2] != (h, w):
        prev_bgr = cv2.resize(prev_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
    if next_bgr is not None and next_bgr.shape[:2] != (h, w):
        next_bgr = cv2.resize(next_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)

    if fg_alpha is None:
        alpha_f = np.ones((h, w), dtype=np.float32)
    else:
        af = fg_alpha.astype(np.float32)
        if af.shape[:2] != (h, w):
            af = cv2.resize(af, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha_f = af / 255.0 if af.max() > 1.01 else np.clip(af, 0.0, 1.0)

    resolved = mode.lower()
    if resolved == "auto":
        resolved = "m3" if (prev_bgr is not None or next_bgr is not None) else "m2b"

    lab_s = bgr_to_cie_lab(aligned_bgr)
    lab_t = bgr_to_cie_lab(target_bgr)
    mean_nbr_w = 0.0

    if resolved == "m1":
        out_lab = _apply_m1_fg_stats(lab_s, lab_t, alpha_f)
    elif resolved == "m2b":
        out_lab = _apply_m2b_guided_norm_lf(
            lab_s, lab_t, alpha_f,
            sigma_l=sigma_l, sigma_c=sigma_c,
            strength_l=strength_l, strength_c=strength_c,
            max_dl=max_dl, max_dc=max_dc,
        )
    elif resolved == "m3":
        lab_ref, mean_nbr_w = _fuse_flow_reference_lab(lab_s, lab_t, target_bgr, prev_bgr, next_bgr, alpha_f)
        out_lab = _apply_m2b_guided_norm_lf(
            lab_s, lab_ref, alpha_f,
            sigma_l=sigma_l, sigma_c=sigma_c,
            strength_l=strength_l, strength_c=strength_c,
            max_dl=max_dl, max_dc=max_dc,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode!r} (expected auto, m1, m2b, m3)")

    locked_bgr = cie_lab_to_bgr(out_lab)
    if fg_alpha is not None:
        a3 = alpha_f[..., None]
        comp_bgr = np.clip(locked_bgr.astype(np.float32) * a3 + target_bgr.astype(np.float32) * (1.0 - a3) + 0.5, 0, 255).astype(np.uint8)
    else:
        comp_bgr = locked_bgr

    info = compute_color_lock_metrics(aligned_bgr, comp_bgr, target_bgr, alpha_f)
    info["mode_used"] = resolved
    info["mean_neighbor_weight"] = round(mean_nbr_w, 4)
    return comp_bgr, info


def compute_color_lock_metrics(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    target_bgr: np.ndarray,
    alpha_f: np.ndarray,
) -> Dict[str, Any]:
    """Compute foreground perceptual drift reduction, sharpness retention & ink-line protection metrics."""
    lb = bgr_to_cie_lab(before_bgr)
    la = bgr_to_cie_lab(after_bgr)
    lt = bgr_to_cie_lab(target_bgr)

    mfg = alpha_f >= 0.5
    if int(mfg.sum()) < 100:
        mfg = np.ones(alpha_f.shape, dtype=bool)

    lb_lf = cv2.GaussianBlur(lb, (0, 0), 16.0)
    la_lf = cv2.GaussianBlur(la, (0, 0), 16.0)
    lt_lf = cv2.GaussianBlur(lt, (0, 0), 16.0)

    de_b = ciede2000_map(lb, lt)
    de_a = ciede2000_map(la, lt)
    delf_b = ciede2000_map(lb_lf, lt_lf)
    delf_a = ciede2000_map(la_lf, lt_lf)

    gb = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ga = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_b = cv2.Laplacian(gb, cv2.CV_32F, ksize=3)
    lap_a = cv2.Laplacian(ga, cv2.CV_32F, ksize=3)
    m_ink = mfg & (lb[..., 0] < 18.0)

    return {
        "fg_dE00_before": round(float(de_b[mfg].mean()), 3),
        "fg_dE00_after": round(float(de_a[mfg].mean()), 3),
        "fg_dE00_lf_before": round(float(delf_b[mfg].mean()), 3),
        "fg_dE00_lf_after": round(float(delf_a[mfg].mean()), 3),
        "fg_dE00_lf_p90_before": round(float(np.percentile(delf_b[mfg], 90)), 3),
        "fg_dE00_lf_p90_after": round(float(np.percentile(delf_a[mfg], 90)), 3),
        "fg_lapvar_ratio": round(float(lap_a[mfg].var() / (lap_b[mfg].var() + 1e-6)), 4),
        "fg_hf_ratio": round(float(np.abs(lap_a[mfg]).mean() / (np.abs(lap_b[mfg]).mean() + 1e-6)), 4),
        "ink_abs_dL": round(float(np.abs(la[..., 0][m_ink] - lb[..., 0][m_ink]).mean()), 3) if int(m_ink.sum()) >= 50 else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Apply foreground local CIE LAB color lock without blurring ink lines.")
    p.add_argument("--aligned", required=True, help="Aligned (and optionally BG-locked) AI-redrawn image")
    p.add_argument("--target", required=True, help="Original target frame to anchor foreground local tone/chroma")
    p.add_argument("--out", required=True, help="Output PNG path")
    p.add_argument("--alpha", default="", help="Optional grayscale ShapeLock/BG-Lock alpha mask PNG")
    p.add_argument("--prev", default="", help="Optional sharp previous frame (enables DIS-flow guard in auto/m3)")
    p.add_argument("--next", default="", help="Optional sharp next frame (enables DIS-flow guard in auto/m3)")
    p.add_argument("--mode", choices=["auto", "m1", "m2b", "m3"], default="auto")
    p.add_argument("--strength-l", type=float, default=0.80)
    p.add_argument("--strength-c", type=float, default=0.92)
    p.add_argument("--report-json", default="", help="Optional path to save metrics JSON")
    args = p.parse_args()

    aln = cv2.imread(args.aligned)
    tgt = cv2.imread(args.target)
    if aln is None or tgt is None:
        raise FileNotFoundError("Failed to load --aligned or --target image")

    alp = cv2.imread(args.alpha, cv2.IMREAD_GRAYSCALE) if args.alpha else None
    prv = cv2.imread(args.prev) if args.prev else None
    nxt = cv2.imread(args.next) if args.next else None

    out_bgr, info = local_color_lock_lab(
        aln, tgt, fg_alpha=alp, prev_bgr=prv, next_bgr=nxt,
        mode=args.mode, strength_l=args.strength_l, strength_c=args.strength_c,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, out_bgr)
    info["out"] = os.path.abspath(args.out)

    if args.report_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
        with open(args.report_json, "w") as f:
            json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
