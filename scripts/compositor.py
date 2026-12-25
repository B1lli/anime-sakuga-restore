#!/usr/bin/env python3
"""
Unified post-processing engine for Tier-1 (blur) and Tier-2 (anatomy) AI-redrawn frames:
- Static-region Identity vs phaseCorrelate+ECC Affine vs ECC Euclidean vs SIFT+RANSAC alignment
- Static-region CIE LAB color/exposure lock
- Blur mode: dilated motion_mask + deblur_gain-aware ShapeLock composite
- Anatomy mode: defect_core + LAB/Sobel structural-diff ROI BG-lock + subtitle protection
- Quantitative SSIM/MAD/HF/Edge metrics + automated PASS/WARN/FAIL quality gate
- 2x zoomed detail QA board generator
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from local_color_lock import local_color_lock_lab
from pipeline_core import clamp_box
from post_align_composite import fit_raw_to_target, has_introduced_black_border
from soft_focus_refine import apply_mask_protect


def compute_ssim_map(img1_gray: np.ndarray, img2_gray: np.ndarray) -> np.ndarray:
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    i1, i2 = img1_gray.astype(np.float64), img2_gray.astype(np.float64)
    mu1 = cv2.GaussianBlur(i1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(i2, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(i1 * i1, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(i2 * i2, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(i1 * i2, (11, 11), 1.5) - mu1 * mu2
    return ((2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2) + 1e-12)


def masked_ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    smap = compute_ssim_map(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
    m = mask > 0
    return float(smap[m].mean()) if int(m.sum()) >= 100 else float(smap.mean())


def masked_mad(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
    m = mask > 0
    return float(diff[m].mean()) if int(m.sum()) >= 100 else float(diff.mean())


def hf_energy(bgr: np.ndarray, mask: np.ndarray) -> float:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    e = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    m = mask > 0
    return float(e[m].mean()) if int(m.sum()) >= 100 else float(e.mean())


def edge_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ea = cv2.magnitude(cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3))
    eb = cv2.magnitude(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))
    m = mask > 0
    if int(m.sum()) < 100:
        va, vb = ea.ravel(), eb.ravel()
    else:
        va, vb = ea[m], eb[m]
    sa, sb = float(va.std()), float(vb.std())
    if sa < 1e-5 or sb < 1e-5:
        return 0.0
    return float(np.corrcoef(va, vb)[0, 1])


def warp_sanity(M: np.ndarray, w: int, h: int, strict: bool = False, max_shift_px: Optional[float] = None) -> Tuple[bool, float]:
    a, b, _ = M[0]
    c, d, _ = M[1]
    sx, sy = math.hypot(a, c), math.hypot(b, d)
    rot = math.degrees(math.atan2(c, a))
    pts = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1], [w / 2.0, h / 2.0, 1]], dtype=np.float64)
    rms = float(np.sqrt(np.mean(np.linalg.norm(pts @ M.T - pts[:, :2], axis=1) ** 2)))
    if strict:
        rms_cap = float(max_shift_px) if max_shift_px is not None else 90.0
        sane = 0.88 <= sx <= 1.12 and 0.88 <= sy <= 1.12 and abs(rot) <= 5.0 and rms <= rms_cap
    else:
        rms_cap = float(max_shift_px) if max_shift_px is not None else 120.0
        sane = 0.85 <= sx <= 1.15 and 0.85 <= sy <= 1.15 and abs(rot) <= 6.0 and rms <= rms_cap
    return sane, rms


def estimate_alignment(
    raw_bgr: np.ndarray,
    target_bgr: np.ndarray,
    static_mask: np.ndarray,
    strict_sanity: bool = False,
    max_shift_px: float = 25.0,
    min_static_frac: float = 0.05,
    max_aspect_shift_px: float = 45.0,
    aspect_diff: float = 0.0,
) -> Tuple[str, np.ndarray, float]:
    h, w = target_bgr.shape[:2]
    static_frac = float((static_mask > 0).mean())
    # V2.3 #0822 guard: force identity when static background is too small (< 5%) to anchor ECC/SIFT safely.
    if static_frac < min_static_frac:
        return "identity", raw_bgr.copy(), 0.0

    scale = 0.5
    sw, sh = max(16, int(w * scale)), max(16, int(h * scale))
    tgt_g = cv2.cvtColor(cv2.resize(target_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    raw_g = cv2.cvtColor(cv2.resize(raw_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    sm_small = cv2.resize(static_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    use_mask = sm_small if (sm_small > 0).mean() >= 0.12 else None

    candidates: List[Tuple[str, np.ndarray]] = [
        ("identity", np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64))
    ]

    # Phase-correlation initialized ECC Affine
    try:
        hann = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
        shift, _ = cv2.phaseCorrelate(raw_g.astype(np.float32) * hann, tgt_g.astype(np.float32) * hann)
        dx_init, dy_init = float(shift[0]), float(shift[1])
        if math.hypot(dx_init, dy_init) > 40.0:
            dx_init, dy_init = 0.0, 0.0
        warp = np.array([[1.0, 0.0, -dx_init], [0.0, 1.0, -dy_init]], dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)
        _, warp = cv2.findTransformECC(tgt_g, raw_g, warp, cv2.MOTION_AFFINE, crit, inputMask=use_mask, gaussFiltSize=5)
        M_inv = warp.astype(np.float64).copy()
        M_inv[0, 2] /= scale
        M_inv[1, 2] /= scale
        candidates.append(("ecc_affine", cv2.invertAffineTransform(M_inv)))
    except Exception:
        pass

    # ECC Euclidean
    try:
        warp_e = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
        _, warp_e = cv2.findTransformECC(tgt_g, raw_g, warp_e, cv2.MOTION_EUCLIDEAN, crit, inputMask=use_mask, gaussFiltSize=5)
        M_inv = warp_e.astype(np.float64).copy()
        M_inv[0, 2] /= scale
        M_inv[1, 2] /= scale
        candidates.append(("ecc_euclidean", cv2.invertAffineTransform(M_inv)))
    except Exception:
        pass

    # SIFT + RANSAC
    try:
        sift = cv2.SIFT_create(nfeatures=2500)
        kp1, des1 = sift.detectAndCompute(raw_g, use_mask)
        kp2, des2 = sift.detectAndCompute(tgt_g, use_mask)
        if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
            matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
            good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
            if len(good) >= 8:
                spts = np.float32([kp1[m.queryIdx].pt for m in good]) / scale
                dpts = np.float32([kp2[m.trainIdx].pt for m in good]) / scale
                M1, in1 = cv2.estimateAffine2D(spts, dpts, method=cv2.RANSAC, ransacReprojThreshold=4.0)
                if M1 is not None and in1 is not None and int(in1.sum()) >= 6:
                    candidates.append(("sift_affine", M1.astype(np.float64)))
                M2, in2 = cv2.estimateAffinePartial2D(spts, dpts, method=cv2.RANSAC, ransacReprojThreshold=4.0)
                if M2 is not None and in2 is not None and int(in2.sum()) >= 6:
                    candidates.append(("sift_similarity", M2.astype(np.float64)))
    except Exception:
        pass

    eval_mask = static_mask if static_frac >= 0.12 else np.full((h, w), 255, dtype=np.uint8)
    eff_shift_cap = max_aspect_shift_px if aspect_diff >= 0.02 else max_shift_px
    id_score = masked_ssim(raw_bgr, target_bgr, eval_mask)
    best = ("identity", candidates[0][1], raw_bgr.copy(), 0.0)
    best_score = id_score
    for name, M in candidates[1:]:
        sane, rms = warp_sanity(M, w, h, strict=strict_sanity, max_shift_px=eff_shift_cap)
        if not sane:
            continue
        warped = cv2.warpAffine(raw_bgr, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        if has_introduced_black_border(warped, target_bgr):
            continue
        valid = cv2.warpAffine(np.full((h, w), 255, dtype=np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if float((valid < 255).mean()) > 0.06 and static_frac < 0.15:
            continue
        sc = masked_ssim(warped, target_bgr, eval_mask)
        if rms > max_shift_px and sc < id_score + 0.02:
            continue
        if sc > best_score:
            best_score = sc
            best = (name, M, warped, rms)

    name, M, warped, rms = best
    if name == "identity":
        return "identity", raw_bgr.copy(), 0.0
    valid = cv2.warpAffine(np.full((h, w), 255, dtype=np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if (valid < 255).any():
        vf = cv2.GaussianBlur(valid.astype(np.float32) / 255.0, (9, 9), 2.0)[:, :, None]
        warped = np.clip(warped.astype(np.float32) * vf + target_bgr.astype(np.float32) * (1.0 - vf), 0, 255).astype(np.uint8)
    return name, warped, rms


def color_lock_lab(src_bgr: np.ndarray, ref_bgr: np.ndarray, static_mask: np.ndarray, strict: bool = False) -> np.ndarray:
    s_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = static_mask > 0
    if m.mean() < 0.12:
        m = np.ones(static_mask.shape, dtype=bool)
    out = s_lab.copy()
    l_lo, l_hi = (0.88, 1.15) if strict else (0.85, 1.18)
    c_lo, c_hi = (0.92, 1.10) if strict else (0.90, 1.12)
    for ch in range(3):
        sm, ss = float(s_lab[:, :, ch][m].mean()), float(s_lab[:, :, ch][m].std()) + 1e-5
        rm, rs = float(r_lab[:, :, ch][m].mean()), float(r_lab[:, :, ch][m].std()) + 1e-5
        gain = float(np.clip(rs / ss, l_lo, l_hi)) if ch == 0 else float(np.clip(rs / ss, c_lo, c_hi))
        out[:, :, ch] = (s_lab[:, :, ch] - sm) * gain + rm
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def alpha_blur_mode(
    motion_mask: np.ndarray,
    aligned_bgr: np.ndarray,
    target_bgr: np.ndarray,
    label: str = "",
    static_frac: Optional[float] = None,
) -> np.ndarray:
    core = cv2.morphologyEx((motion_mask >= 50).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    gt = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ga = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hft = cv2.GaussianBlur(np.abs(cv2.Laplacian(gt, cv2.CV_32F, ksize=3)), (0, 0), 14.0)
    hfa = cv2.GaussianBlur(np.abs(cv2.Laplacian(ga, cv2.CV_32F, ksize=3)), (0, 0), 14.0)
    near = cv2.dilate((motion_mask >= 25).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141)))
    gain = ((hfa > (hft * 1.45 + 1.8)) & (near > 0)).astype(np.uint8) * 255
    gain = cv2.morphologyEx(gain, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    comb = cv2.dilate(np.maximum(core, gain), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    outer = cv2.GaussianBlur(cv2.dilate(comb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))).astype(np.float32) / 255.0, (0, 0), 18.0)
    alpha = np.clip(np.maximum(comb.astype(np.float32) / 255.0, outer), 0.0, 1.0).astype(np.float32)

    h, w = target_bgr.shape[:2]
    full = np.full((h, w), 255, dtype=np.uint8)
    eff_static = float((motion_mask < 35).mean()) if static_frac is None else float(static_frac)
    mot_active = float((motion_mask > 50).mean())
    blur_label = (label or "").upper() in ("BLUR_SEVERE", "BLUR_SUBJECT", "BLUR_MODERATE")
    if blur_label or eff_static < 0.05 or mot_active < 0.10:
        full_mad = masked_mad(aligned_bgr, target_bgr, full)
        full_ssim = masked_ssim(aligned_bgr, target_bgr, full)
        if full_mad < 18.0 and full_ssim > 0.60:
            hft_w = cv2.GaussianBlur(np.abs(cv2.Laplacian(gt, cv2.CV_32F, ksize=3)), (0, 0), 10.0)
            hfa_w = cv2.GaussianBlur(np.abs(cv2.Laplacian(ga, cv2.CV_32F, ksize=3)), (0, 0), 10.0)
            gg = (hfa_w > (hft_w * 1.25 + 1.0)).astype(np.float32)
            gg = cv2.GaussianBlur(cv2.dilate(gg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))), (0, 0), 12.0)
            alpha = np.clip(np.maximum(alpha, gg), 0.0, 1.0).astype(np.float32)
            if (eff_static < 0.05 and full_ssim > 0.60) or (blur_label and mot_active < 0.10 and full_ssim > 0.60):
                alpha = np.ones((h, w), dtype=np.float32)
    return alpha


def alpha_anatomy_mode(
    aligned_bgr: np.ndarray,
    target_bgr: np.ndarray,
    defect_boxes: Sequence[Sequence[int]],
    roi_box: Optional[Sequence[int]],
    protect_boxes: Sequence[Sequence[int]],
    motion_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    h, w = target_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = clamp_box(roi_box, w, h) if roi_box else (0, 0, w, h)
    roi = np.zeros((h, w), dtype=np.uint8)
    roi[ry1:ry2, rx1:rx2] = 255

    core_boxes = np.zeros((h, w), dtype=np.uint8)
    for b in defect_boxes:
        x1, y1, x2, y2 = clamp_box(b, w, h)
        core_boxes[y1:y2, x1:x2] = 255

    la = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lt = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    cd = cv2.GaussianBlur(
        np.sqrt((la[:, :, 0] - lt[:, :, 0]) ** 2 + 1.3 * (la[:, :, 1] - lt[:, :, 1]) ** 2 + 1.3 * (la[:, :, 2] - lt[:, :, 2]) ** 2),
        (0, 0), 6.0,
    )
    ga = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gt = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ea = cv2.magnitude(cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3))
    et = cv2.magnitude(cv2.Sobel(gt, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gt, cv2.CV_32F, 0, 1, ksize=3))
    ed = cv2.GaussianBlur(np.abs(ea - et), (0, 0), 7.0)

    changed = (((cd > 11.0) | (ed > 28.0)) & (roi > 0)).astype(np.uint8) * 255
    if defect_boxes:
        halo = cv2.dilate(core_boxes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (181, 181)))
        changed = cv2.bitwise_and(changed, halo)
        if motion_mask is not None:
            mm_near = cv2.bitwise_and((motion_mask >= 70).astype(np.uint8) * 255, halo)
            mm_near = cv2.bitwise_and(mm_near, roi)
            changed = np.maximum(changed, mm_near)

    comb = np.maximum(core_boxes, changed)
    comb = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39)))
    comb = cv2.dilate(comb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    comb = cv2.bitwise_and(comb, roi)

    outer = cv2.GaussianBlur(cv2.dilate(comb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55))).astype(np.float32) / 255.0, (0, 0), 22.0)
    alpha = cv2.GaussianBlur(np.maximum(comb.astype(np.float32) / 255.0, outer), (0, 0), 8.0)
    if defect_boxes:
        core_solid = cv2.GaussianBlur(core_boxes.astype(np.float32) / 255.0, (0, 0), 4.0)
        alpha = np.clip(np.maximum(alpha, core_solid), 0.0, 1.0)
        roi_soft = np.maximum(cv2.GaussianBlur(roi.astype(np.float32) / 255.0, (0, 0), 18.0), core_solid)
    else:
        roi_soft = cv2.GaussianBlur(roi.astype(np.float32) / 255.0, (0, 0), 18.0)
    alpha = np.clip(alpha * roi_soft, 0.0, 1.0)

    for pb in protect_boxes:
        px1, py1, px2, py2 = clamp_box(pb, w, h)
        pm = np.zeros((h, w), dtype=np.float32)
        pm[py1:py2, px1:px2] = 1.0
        alpha *= (1.0 - cv2.GaussianBlur(pm, (0, 0), 6.0))
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def evaluate_gate(
    mode: str,
    raw_ssim: float,
    final_ssim: float,
    final_mad: float,
    hf_ratio_vs_blur: Optional[float] = None,
    min_ssim_blur: float = 0.85,
    max_mad_blur: float = 8.0,
    min_ssim_anatomy: float = 0.94,
    max_mad_anatomy: float = 5.5,
) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    if mode == "blur":
        if final_ssim < raw_ssim - 0.005:
            reasons.append(f"static_ssim_regressed({final_ssim:.4f}<{raw_ssim:.4f})")
        if final_ssim >= min_ssim_blur and final_mad <= max_mad_blur and not reasons:
            if hf_ratio_vs_blur is not None and hf_ratio_vs_blur < 1.02:
                return "WARN", [f"low_hf_gain({hf_ratio_vs_blur:.2f}x)"]
            return "PASS", []
        if final_ssim >= min_ssim_blur - 0.07 and final_mad <= max_mad_blur + 4.0:
            if final_ssim < min_ssim_blur:
                reasons.append(f"ssim_below_target({final_ssim:.4f}<{min_ssim_blur:.2f})")
            if final_mad > max_mad_blur:
                reasons.append(f"mad_above_target({final_mad:.2f}>{max_mad_blur:.1f})")
            return "WARN", reasons
        reasons.append(f"gate_fail(ssim={final_ssim:.4f},mad={final_mad:.2f})")
        return "FAIL", reasons

    # anatomy mode
    if final_ssim >= min_ssim_anatomy and final_mad <= max_mad_anatomy:
        return "PASS", []
    if final_ssim >= min_ssim_anatomy - 0.04 and final_mad <= max_mad_anatomy + 2.5:
        if final_ssim < min_ssim_anatomy:
            reasons.append(f"ssim_below_target({final_ssim:.4f}<{min_ssim_anatomy:.2f})")
        if final_mad > max_mad_anatomy:
            reasons.append(f"mad_above_target({final_mad:.2f}>{max_mad_anatomy:.1f})")
        return "WARN", reasons
    reasons.append(f"gate_fail(ssim={final_ssim:.4f},mad={final_mad:.2f})")
    return "FAIL", reasons


def postprocess_frame(
    raw_path: str | Path,
    target_path: str | Path,
    out_dir: str | Path,
    mode: str,
    motion_mask_path: Optional[str | Path] = None,
    defect_boxes: Optional[Sequence[Sequence[int]]] = None,
    roi_box: Optional[Sequence[int]] = None,
    protect_boxes: Optional[Sequence[Sequence[int]]] = None,
    thresholds: Optional[Dict[str, float]] = None,
    prev_path: Optional[str | Path] = None,
    next_path: Optional[str | Path] = None,
    label: str = "",
    strength_l: float = 0.80,
    strength_c: float = 0.92,
    protect_subtitles: bool = False,
) -> Dict[str, Any]:
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    tgt = cv2.imread(str(target_path))
    raw = cv2.imread(str(raw_path))
    if tgt is None:
        raise FileNotFoundError(f"Failed to load target image: {target_path}")
    if raw is None:
        raise FileNotFoundError(f"Failed to load raw image: {raw_path}")
    h, w = tgt.shape[:2]
    source_dims = f"{raw.shape[1]}x{raw.shape[0]}"
    raw, aspect_diff, fit_mode = fit_raw_to_target(raw, tgt)

    d_boxes = [clamp_box(b, w, h) for b in (defect_boxes or [])]
    p_boxes = [clamp_box(b, w, h) for b in (protect_boxes or [])]
    r_box = clamp_box(roi_box, w, h) if roi_box else None

    mm = None
    if motion_mask_path and Path(motion_mask_path).exists():
        mm = cv2.imread(str(motion_mask_path), cv2.IMREAD_GRAYSCALE)
        if mm is not None and mm.shape[:2] != (h, w):
            mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_AREA)

    if mode == "blur":
        if mm is None:
            raise ValueError("--motion-mask is required for --mode blur")
        static_mask = (mm < 35).astype(np.uint8) * 255
        strict = False
    else:
        static_mask = np.full((h, w), 255, dtype=np.uint8)
        if d_boxes:
            du = np.zeros((h, w), dtype=np.uint8)
            for x1, y1, x2, y2 in d_boxes:
                du[y1:y2, x1:x2] = 255
            du_dil = cv2.dilate(du, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
            if mm is not None:
                static_mask = ((du_dil == 0) & (mm < 55)).astype(np.uint8) * 255
            else:
                static_mask = (du_dil == 0).astype(np.uint8) * 255
        elif r_box:
            x1, y1, x2, y2 = r_box
            static_mask[y1:y2, x1:x2] = 0
        strict = True

    static_frac = float((static_mask > 0).mean())
    method, aligned, shift_px = estimate_alignment(
        raw, tgt, static_mask, strict_sanity=strict, aspect_diff=aspect_diff
    )
    aligned_cl = color_lock_lab(aligned, tgt, static_mask, strict=strict)

    if mode == "blur":
        alpha = alpha_blur_mode(mm, aligned_cl, tgt, label=label, static_frac=static_frac)
        for pb in p_boxes:
            px1, py1, px2, py2 = pb
            pm = np.zeros((h, w), dtype=np.float32)
            pm[py1:py2, px1:px2] = 1.0
            alpha *= (1.0 - cv2.GaussianBlur(pm, (0, 0), 4.0))
        eval_core = (mm >= 80).astype(np.uint8) * 255
        tgt_hf = hf_energy(tgt, eval_core) + 1e-6
    else:
        alpha = alpha_anatomy_mode(aligned_cl, tgt, d_boxes, r_box, p_boxes, motion_mask=mm)
        eval_core = (alpha >= 0.5).astype(np.uint8) * 255
        tgt_hf = None

    a3 = alpha[:, :, None]
    comp_base = np.clip(aligned_cl.astype(np.float32) * a3 + tgt.astype(np.float32) * (1.0 - a3), 0, 255).astype(np.uint8)

    # V2.6 parity: foreground local CIE LAB color lock (zero HF blur, zero ink graying, ink_abs_dL ~ 0)
    prv = cv2.imread(str(prev_path)) if (prev_path and Path(prev_path).exists()) else None
    nxt = cv2.imread(str(next_path)) if (next_path and Path(next_path).exists()) else None
    alpha_u8 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    try:
        comp, lcl_info = local_color_lock_lab(
            comp_base, tgt, fg_alpha=alpha_u8, prev_bgr=prv, next_bgr=nxt,
            mode="auto", strength_l=strength_l, strength_c=strength_c,
        )
    except Exception as e:
        comp = comp_base
        lcl_info = {"error": str(e)}

    sub_protected = False
    if protect_subtitles:
        comp, sub_protected, _sub_px = apply_mask_protect(comp, tgt, protect_boxes=p_boxes)

    aligned_path = out_d / "aligned_raw.png"
    alpha_path = out_d / "alpha.png"
    comp_path = out_d / "composited.png"
    cv2.imwrite(str(aligned_path), aligned_cl)
    cv2.imwrite(str(alpha_path), alpha_u8)
    cv2.imwrite(str(comp_path), comp)

    raw_ssim = masked_ssim(raw, tgt, static_mask)
    final_ssim = masked_ssim(comp, tgt, static_mask)
    final_mad = masked_mad(comp, tgt, static_mask)
    repaired_frac = float((alpha >= 0.5).mean())
    hf_gain = round(hf_energy(comp, eval_core) / tgt_hf, 3) if tgt_hf is not None else None
    ec = round(edge_corr(comp, tgt, eval_core), 4)

    th = thresholds or {}
    gate, gate_reasons = evaluate_gate(
        mode=mode,
        raw_ssim=raw_ssim,
        final_ssim=final_ssim,
        final_mad=final_mad,
        hf_ratio_vs_blur=hf_gain,
        min_ssim_blur=float(th.get("min_ssim_blur", 0.85)),
        max_mad_blur=float(th.get("max_mad_blur", 8.0)),
        min_ssim_anatomy=float(th.get("min_ssim_anatomy", 0.94)),
        max_mad_anatomy=float(th.get("max_mad_anatomy", 5.5)),
    )

    return {
        "mode": mode,
        "source_dims": source_dims,
        "aspect_diff": round(float(aspect_diff), 5),
        "fit_mode": fit_mode,
        "static_frac": round(static_frac, 4),
        "align_method": method,
        "alignment_shift_px": round(shift_px, 3),
        "raw_static_ssim": round(raw_ssim, 4),
        "final_static_ssim": round(final_ssim, 4),
        "final_static_mad": round(final_mad, 3),
        "repaired_area_frac": round(repaired_frac, 4),
        "alpha_mean": round(float(alpha.mean()), 4),
        "motion_hf_ratio_vs_blur": hf_gain,
        "edge_corr_with_target": ec,
        "local_color_lock": lcl_info if isinstance(lcl_info, dict) else {},
        "sub_protected": sub_protected,
        "black_border_introduced": has_introduced_black_border(comp, tgt),
        "gate": gate,
        "gate_reasons": gate_reasons,
        "outputs": {
            "aligned_raw": str(aligned_path.resolve()),
            "alpha": str(alpha_path.resolve()),
            "composited": str(comp_path.resolve()),
        },
        "target_path": str(Path(target_path).resolve()),
        "raw_path": str(Path(raw_path).resolve()),
        "defect_boxes": [list(b) for b in d_boxes],
        "protect_boxes": [list(b) for b in p_boxes],
    }


def _pick_zoom_box(alpha_gray: np.ndarray, defect_boxes: Sequence[Sequence[int]], w: int, h: int) -> Tuple[int, int, int, int]:
    """Choose a crisp 16:9 crop centered on the primary defect box or alpha centroid (for 2x zoom)."""
    crop_w = min(w, 480)
    crop_h = min(h, 270)
    if defect_boxes:
        x1, y1, x2, y2 = defect_boxes[0]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    else:
        ys, xs = np.where(alpha_gray >= 128)
        if len(xs) >= 50:
            cx, cy = int(np.median(xs)), int(np.median(ys))
        else:
            cx, cy = w // 2, h // 2
    zx1 = max(0, min(w - crop_w, cx - crop_w // 2))
    zy1 = max(0, min(h - crop_h, cy - crop_h // 2))
    return (zx1, zy1, zx1 + crop_w, zy1 + crop_h)


def build_postprocess_qa_board(records: List[Dict[str, Any]], out_path: str | Path) -> Optional[str]:
    """
    Build a 6-column QA board per postprocessed frame:
    [1. Target | 2. Raw AI | 3. Composited | 4. Alpha Map | 5. 2x Zoom Orig | 6. 2x Zoom Final]
    """
    if not records:
        return None
    tw, th = 400, 225
    hdr_h = 34
    bar_h = 28
    pad = 8
    cols = 6
    W = cols * tw + (cols + 1) * pad
    title_h = 56
    H = title_h + len(records) * (bar_h + hdr_h + th + pad) + pad
    canvas = np.full((H, W, 3), (14, 16, 22), dtype=np.uint8)
    cv2.putText(canvas, "TWO-TIER POSTPROCESS QA BOARD (Aligned + LAB Lock + ShapeLock + 2x Zoom)", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 220, 95), 2, cv2.LINE_AA)

    y = title_h
    for rec in records:
        fidx = rec.get("frame_idx", "?")
        mode = rec["mode"].upper()
        gate = rec["gate"]
        gcol = (80, 235, 130) if gate == "PASS" else ((60, 200, 255) if gate == "WARN" else (70, 75, 245))
        hf_str = f"  HF={rec['motion_hf_ratio_vs_blur']:.2f}x" if rec.get("motion_hf_ratio_vs_blur") is not None else ""
        info = (
            f"Frame #{fidx} [{mode}]  Gate={gate}  Align={rec['align_method']} ({rec['alignment_shift_px']:.2f}px)  "
            f"SSIM: {rec['raw_static_ssim']:.4f}->{rec['final_static_ssim']:.4f}  MAD={rec['final_static_mad']:.2f}{hf_str}"
        )
        cv2.putText(canvas, info, (14, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, gcol, 1, cv2.LINE_AA)
        y += bar_h

        tgt = cv2.imread(rec["target_path"])
        raw = cv2.imread(rec["raw_path"])
        comp = cv2.imread(rec["outputs"]["composited"])
        alp = cv2.imread(rec["outputs"]["alpha"], cv2.IMREAD_GRAYSCALE)
        h, w = tgt.shape[:2]
        if raw.shape[:2] != (h, w):
            raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LANCZOS4)
        alp_col = cv2.applyColorMap(alp, cv2.COLORMAP_INFERNO)

        zx1, zy1, zx2, zy2 = _pick_zoom_box(alp, rec.get("defect_boxes", []), w, h)
        tgt_annot = tgt.copy()
        cv2.rectangle(tgt_annot, (zx1, zy1), (zx2, zy2), (0, 235, 255), 4)
        z_orig = cv2.resize(tgt[zy1:zy2, zx1:zx2], (tw, th), interpolation=cv2.INTER_CUBIC)
        z_comp = cv2.resize(comp[zy1:zy2, zx1:zx2], (tw, th), interpolation=cv2.INTER_CUBIC)

        panels = [
            ("1. Orig Target (zoom box)", cv2.resize(tgt_annot, (tw, th), interpolation=cv2.INTER_AREA), (160, 160, 180)),
            ("2. Raw AI Output", cv2.resize(raw, (tw, th), interpolation=cv2.INTER_AREA), (160, 160, 180)),
            ("3. Final Composited", cv2.resize(comp, (tw, th), interpolation=cv2.INTER_AREA), gcol),
            ("4. ShapeLock Alpha", cv2.resize(alp_col, (tw, th), interpolation=cv2.INTER_AREA), (160, 160, 180)),
            ("5. 2x Zoom Orig", z_orig, (80, 90, 230)),
            ("6. 2x Zoom Final", z_comp, gcol),
        ]
        x = pad
        for label, img, bcol in panels:
            cv2.rectangle(canvas, (x, y), (x + tw, y + hdr_h), (24, 27, 35), -1)
            cv2.putText(canvas, label, (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 248), 1, cv2.LINE_AA)
            canvas[y + hdr_h : y + hdr_h + th, x : x + tw] = img
            cv2.rectangle(canvas, (x, y), (x + tw - 1, y + hdr_h + th - 1), bcol, 2)
            x += tw + pad
        y += hdr_h + th + pad

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return str(out_p.resolve())
