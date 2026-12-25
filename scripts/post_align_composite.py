#!/usr/bin/env python3
"""
Unified Stage 3 & 4 Post-Processor:
  --mode blur    : ECC/SIFT static alignment + static LAB color-lock + deblur-gain ShapeLock composite
  --mode anatomy : ECC/SIFT static alignment + static LAB color-lock + defect-core & structural-diff ROI BG-lock + subtitle protection
"""

import argparse
import json
import math
import os
import cv2
import numpy as np


def compute_ssim_map(i1_g, i2_g):
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    i1, i2 = i1_g.astype(np.float64), i2_g.astype(np.float64)
    mu1, mu2 = cv2.GaussianBlur(i1, (11, 11), 1.5), cv2.GaussianBlur(i2, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(i1 * i1, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(i2 * i2, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(i1 * i2, (11, 11), 1.5) - mu1 * mu2
    return ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2) + 1e-12)


def masked_ssim(a, b, mask):
    smap = compute_ssim_map(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
    m = mask > 0
    return float(smap[m].mean()) if m.sum() >= 100 else float(smap.mean())


def masked_mad(a, b, mask):
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
    m = mask > 0
    return float(diff[m].mean()) if m.sum() >= 100 else float(diff.mean())


def strip_black_bars(raw_bgr, target_bgr, luma_th=10.0, std_th=4.0, max_bar_frac=0.14):
    """Strip artificial near-black letterbox/pillarbox bars from raw ONLY if target is non-black there."""
    h, w = raw_bgr.shape[:2]
    tgt_r = cv2.resize(target_bgr, (w, h), interpolation=cv2.INTER_AREA) if target_bgr.shape[:2] != (h, w) else target_bgr
    rg = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    tg = cv2.cvtColor(tgt_r, cv2.COLOR_BGR2GRAY)

    def _is_bar(r_strip, t_strip):
        return float(r_strip.mean()) <= luma_th and float(r_strip.std()) <= std_th and float(t_strip.mean()) >= luma_th + 12.0

    max_y = int(h * max_bar_frac)
    max_x = int(w * max_bar_frac)
    top = 0
    while top < max_y and _is_bar(rg[top, :], tg[top, :]):
        top += 1
    bot = 0
    while bot < max_y and _is_bar(rg[h - 1 - bot, :], tg[h - 1 - bot, :]):
        bot += 1
    left = 0
    while left < max_x and _is_bar(rg[:, left], tg[:, left]):
        left += 1
    right = 0
    while right < max_x and _is_bar(rg[:, w - 1 - right], tg[:, w - 1 - right]):
        right += 1

    if top == 0 and bot == 0 and left == 0 and right == 0:
        return raw_bgr, (0, 0, 0, 0)
    y1, y2 = top, h - bot
    x1, x2 = left, w - right
    if y2 - y1 < int(h * 0.70) or x2 - x1 < int(w * 0.70):
        return raw_bgr, (0, 0, 0, 0)
    return raw_bgr[y1:y2, x1:x2], (top, bot, left, right)


def fit_raw_to_target(raw_bgr, target_bgr, max_aspect_diff=0.15):
    """
    Fit raw AI image to target dimensions with zero letterbox bars.
    When aspect ratio drifts slightly (e.g. 1717x916 vs 1920x1080), strips any
    artificial black bars and picks the higher-SSIM borderless fit between
    direct resize and centered cover-crop.
    """
    th, tw = target_bgr.shape[:2]
    stripped, bars = strip_black_bars(raw_bgr, target_bgr)
    rh, rw = stripped.shape[:2]
    if (rh, rw) == (th, tw):
        return stripped, 0.0, "exact" if bars == (0, 0, 0, 0) else "bar_stripped_exact"

    ar_raw = rw / float(max(1, rh))
    ar_tgt = tw / float(max(1, th))
    aspect_diff = abs(ar_raw - ar_tgt) / max(ar_tgt, 1e-6)
    direct = cv2.resize(stripped, (tw, th), interpolation=cv2.INTER_LANCZOS4)
    if aspect_diff < 0.02 or aspect_diff > max_aspect_diff:
        mode = "direct_resize" if bars == (0, 0, 0, 0) else "bar_stripped_resize"
        return direct, round(aspect_diff, 5), mode

    # Build centered cover-crop candidate (preserves geometry without squashing or black bars)
    if ar_raw > ar_tgt:
        crop_w = max(2, int(round(rh * ar_tgt)))
        x0 = (rw - crop_w) // 2
        cov_src = stripped[:, x0 : x0 + crop_w]
    else:
        crop_h = max(2, int(round(rw / ar_tgt)))
        y0 = (rh - crop_h) // 2
        cov_src = stripped[y0 : y0 + crop_h, :]
    cover = cv2.resize(cov_src, (tw, th), interpolation=cv2.INTER_LANCZOS4)

    full = np.full((th, tw), 255, dtype=np.uint8)
    s_direct = masked_ssim(direct, target_bgr, full)
    s_cover = masked_ssim(cover, target_bgr, full)
    if s_cover >= s_direct:
        mode = "cover_crop" if bars == (0, 0, 0, 0) else "bar_stripped_cover_crop"
        return cover, round(aspect_diff, 5), mode
    mode = "direct_resize" if bars == (0, 0, 0, 0) else "bar_stripped_resize"
    return direct, round(aspect_diff, 5), mode


def has_introduced_black_border(cand_bgr, target_bgr, border_px=12, luma_th=8.0, std_th=3.5):
    """Return True if any edge strip turned into a flat black bar absent from target."""
    h, w = cand_bgr.shape[:2]
    b = max(4, min(border_px, min(h, w) // 10))
    cg = cv2.cvtColor(cand_bgr, cv2.COLOR_BGR2GRAY)
    tg = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
    strips = [
        (cg[:b, :], tg[:b, :]),
        (cg[h - b :, :], tg[h - b :, :]),
        (cg[:, :b], tg[:, :b]),
        (cg[:, w - b :], tg[:, w - b :]),
    ]
    for cs, ts in strips:
        if float(cs.mean()) <= luma_th and float(cs.std()) <= std_th and float(ts.mean()) >= luma_th + 12.0:
            return True
    return False


def warp_sanity(M, w, h, max_shift_px=None):
    a, b, _ = M[0]
    c, d, _ = M[1]
    sx, sy = math.hypot(a, c), math.hypot(b, d)
    rot = math.degrees(math.atan2(c, a))
    pts = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1], [w / 2.0, h / 2.0, 1]], dtype=np.float64)
    rms = float(np.sqrt(np.mean(np.linalg.norm(pts @ M.T - pts[:, :2], axis=1) ** 2)))
    rms_cap = float(max_shift_px) if max_shift_px is not None else 120.0
    sane = 0.85 <= sx <= 1.15 and 0.85 <= sy <= 1.15 and abs(rot) <= 6.0 and rms <= rms_cap
    return sane, rms


def estimate_alignment(
    raw_bgr,
    target_bgr,
    static_mask,
    max_shift_px=25.0,
    min_static_frac=0.05,
    max_aspect_shift_px=45.0,
    aspect_diff=0.0,
):
    h, w = target_bgr.shape[:2]
    static_frac = float((static_mask > 0).mean())
    # V2.3 #0822 guard: when static background covers < 5%, unmasked ECC/SIFT can produce
    # catastrophic shifts (e.g. 67.84px) that tear open blurry edge seams. Force identity!
    if static_frac < min_static_frac:
        return "identity", raw_bgr.copy(), 0.0

    scale = 0.5
    sw, sh = max(16, int(w * scale)), max(16, int(h * scale))
    tgt_g = cv2.cvtColor(cv2.resize(target_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    raw_g = cv2.cvtColor(cv2.resize(raw_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    sm_small = cv2.resize(static_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    use_mask = sm_small if (sm_small > 0).mean() >= 0.12 else None

    candidates = [("identity", np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64))]
    for mtype, name in [(cv2.MOTION_AFFINE, "ecc_affine"), (cv2.MOTION_EUCLIDEAN, "ecc_euclidean")]:
        try:
            warp = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)
            _, warp = cv2.findTransformECC(tgt_g, raw_g, warp, mtype, crit, inputMask=use_mask, gaussFiltSize=5)
            M_inv = warp.astype(np.float64).copy()
            M_inv[0, 2] /= scale
            M_inv[1, 2] /= scale
            candidates.append((name, cv2.invertAffineTransform(M_inv)))
        except Exception:
            pass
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
                if M1 is not None and in1 is not None and in1.sum() >= 6:
                    candidates.append(("sift_affine", M1.astype(np.float64)))
                M2, in2 = cv2.estimateAffinePartial2D(spts, dpts, method=cv2.RANSAC, ransacReprojThreshold=4.0)
                if M2 is not None and in2 is not None and in2.sum() >= 6:
                    candidates.append(("sift_similarity", M2.astype(np.float64)))
    except Exception:
        pass

    eval_mask = static_mask if static_frac >= 0.12 else np.ones((h, w), dtype=np.uint8) * 255
    eff_shift_cap = max_aspect_shift_px if aspect_diff >= 0.02 else max_shift_px
    id_score = masked_ssim(raw_bgr, target_bgr, eval_mask)
    best = ("identity", candidates[0][1], raw_bgr.copy(), 0.0)
    best_score = id_score
    for name, M in candidates[1:]:
        sane, rms = warp_sanity(M, w, h, max_shift_px=eff_shift_cap)
        if not sane:
            continue
        warped = cv2.warpAffine(raw_bgr, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        if has_introduced_black_border(warped, target_bgr):
            continue
        valid = cv2.warpAffine(np.ones((h, w), dtype=np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        invalid_frac = float((valid < 255).mean())
        if invalid_frac > 0.06 and static_frac < 0.15:
            continue
        sc = masked_ssim(warped, target_bgr, eval_mask)
        # Shifts beyond base max_shift_px (only allowed for slight aspect mismatch like 1717x916)
        # must deliver a decisive SSIM improvement over identity.
        if rms > max_shift_px and sc < id_score + 0.02:
            continue
        if sc > best_score:
            best_score = sc
            best = (name, M, warped, rms)

    name, M, warped, rms = best
    if name == "identity":
        return "identity", raw_bgr.copy(), 0.0
    valid = cv2.warpAffine(np.ones((h, w), dtype=np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if (valid < 255).any():
        vf = cv2.GaussianBlur(valid.astype(np.float32) / 255.0, (9, 9), 2.0)[:, :, None]
        warped = np.clip(warped.astype(np.float32) * vf + target_bgr.astype(np.float32) * (1.0 - vf), 0, 255).astype(np.uint8)
    return name, warped, rms


def color_lock_lab(src_bgr, ref_bgr, static_mask):
    s_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = static_mask > 0
    if m.mean() < 0.12:
        m = np.ones(static_mask.shape, dtype=bool)
    out = s_lab.copy()
    for ch in range(3):
        sm, ss = float(s_lab[:, :, ch][m].mean()), float(s_lab[:, :, ch][m].std()) + 1e-5
        rm, rs = float(r_lab[:, :, ch][m].mean()), float(r_lab[:, :, ch][m].std()) + 1e-5
        gain = np.clip(rs / ss, 0.86, 1.16) if ch == 0 else np.clip(rs / ss, 0.90, 1.12)
        out[:, :, ch] = (s_lab[:, :, ch] - sm) * gain + rm
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def alpha_blur_mode(motion_mask, aligned_bgr, target_bgr, label="", static_frac=None):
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
    alpha = np.clip(np.maximum(comb.astype(np.float32) / 255.0, outer), 0.0, 1.0)

    # V2.3 whole-frame & broad subject blur relaxation: avoid overly conservative motion masks
    # bleeding original blur back through high-sharpness-gain or low-static regions.
    h, w = target_bgr.shape[:2]
    full = np.ones((h, w), dtype=np.uint8) * 255
    eff_static = float((motion_mask < 35).mean()) if static_frac is None else float(static_frac)
    mot_active = float((motion_mask > 50).mean())
    lbl = (label or "").upper()
    blur_label = lbl in ("BLUR_SEVERE", "BLUR_SUBJECT", "BLUR_MODERATE")
    if blur_label or eff_static < 0.05 or mot_active < 0.10:
        full_mad = masked_mad(aligned_bgr, target_bgr, full)
        full_ssim = masked_ssim(aligned_bgr, target_bgr, full)
        if full_mad < 18.0 and full_ssim > 0.60:
            hft_w = cv2.GaussianBlur(np.abs(cv2.Laplacian(gt, cv2.CV_32F, ksize=3)), (0, 0), 10.0)
            hfa_w = cv2.GaussianBlur(np.abs(cv2.Laplacian(ga, cv2.CV_32F, ksize=3)), (0, 0), 10.0)
            gg = (hfa_w > (hft_w * 1.25 + 1.0)).astype(np.float32)
            gg = cv2.GaussianBlur(cv2.dilate(gg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))), (0, 0), 12.0)
            alpha = np.clip(np.maximum(alpha, gg), 0.0, 1.0)
            if (eff_static < 0.05 and full_ssim > 0.60) or (blur_label and mot_active < 0.10 and full_ssim > 0.60):
                alpha = np.ones((h, w), dtype=np.float32)
    return alpha


def alpha_anatomy_mode(aligned_bgr, target_bgr, defect_boxes, roi_box, protect_boxes):
    h, w = target_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = roi_box if roi_box else (0, 0, w, h)
    roi = np.zeros((h, w), dtype=np.uint8)
    roi[ry1:ry2, rx1:rx2] = 255
    core = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in defect_boxes:
        core[y1:y2, x1:x2] = 255
    la = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lt = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    cd = cv2.GaussianBlur(np.sqrt((la[:, :, 0] - lt[:, :, 0]) ** 2 + 1.3 * (la[:, :, 1] - lt[:, :, 1]) ** 2 + 1.3 * (la[:, :, 2] - lt[:, :, 2]) ** 2), (0, 0), 6.0)
    ga, gt = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ea = cv2.magnitude(cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3))
    et = cv2.magnitude(cv2.Sobel(gt, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gt, cv2.CV_32F, 0, 1, ksize=3))
    ed = cv2.GaussianBlur(np.abs(ea - et), (0, 0), 7.0)
    changed = (((cd > 11.0) | (ed > 28.0)) & (roi > 0)).astype(np.uint8) * 255
    if defect_boxes:
        halo = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (181, 181)))
        changed = cv2.bitwise_and(changed, halo)
    comb = cv2.morphologyEx(np.maximum(core, changed), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    comb = cv2.dilate(comb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    outer = cv2.GaussianBlur(cv2.dilate(comb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))).astype(np.float32) / 255.0, (0, 0), 14.0)
    alpha = np.clip(np.maximum(comb.astype(np.float32) / 255.0, outer), 0.0, 1.0)
    for x1, y1, x2, y2 in protect_boxes:
        pm = np.zeros((h, w), dtype=np.float32)
        pm[y1:y2, x1:x2] = 1.0
        alpha *= (1.0 - cv2.GaussianBlur(pm, (0, 0), 4.0))
    return np.clip(alpha, 0.0, 1.0)


def parse_boxes(spec: str):
    if not spec:
        return []
    return [tuple(int(v) for v in part.split(",")) for part in spec.split(";") if part.strip()]


def main():
    p = argparse.ArgumentParser(description="Align, color-lock, and ShapeLock-composite an AI-redrawn video frame.")
    p.add_argument("--raw", required=True, help="Raw AI redrawn image")
    p.add_argument("--target", required=True, help="Original target frame to preserve shape/BG from")
    p.add_argument("--out", required=True, help="Final composited output PNG path")
    p.add_argument("--mode", choices=["blur", "anatomy"], required=True)
    p.add_argument("--motion-mask", help="Grayscale motion_mask.png (required for --mode blur)")
    p.add_argument("--defect-boxes", default="", help="Semicolon-separated x1,y1,x2,y2 boxes for --mode anatomy")
    p.add_argument("--roi-box", default="", help="Optional x1,y1,x2,y2 outer repair ROI for --mode anatomy")
    p.add_argument("--protect-boxes", default="", help="Optional semicolon-separated x1,y1,x2,y2 boxes (e.g. subtitles) to lock 100% original")
    p.add_argument("--label", default="", help="Optional defect label (e.g. BLUR_SEVERE, BLUR_SUBJECT, BLUR_MODERATE)")
    p.add_argument("--max-shift-px", type=float, default=25.0, help="Max alignment shift (px) before identity fallback on matching-aspect frames")
    p.add_argument("--min-static-frac", type=float, default=0.05, help="Min static mask fraction required for non-identity alignment")
    args = p.parse_args()

    tgt = cv2.imread(args.target)
    raw = cv2.imread(args.raw)
    if tgt is None or raw is None:
        raise RuntimeError("Failed to load target or raw image")
    h, w = tgt.shape[:2]
    source_dims = f"{raw.shape[1]}x{raw.shape[0]}"
    raw, aspect_diff, fit_mode = fit_raw_to_target(raw, tgt)

    defect_boxes = parse_boxes(args.defect_boxes)
    protect_boxes = parse_boxes(args.protect_boxes)
    roi_box = parse_boxes(args.roi_box)[0] if args.roi_box else None

    if args.mode == "blur":
        if not args.motion_mask:
            raise ValueError("--motion-mask is required for --mode blur")
        mm = cv2.imread(args.motion_mask, cv2.IMREAD_GRAYSCALE)
        if mm.shape[:2] != (h, w):
            mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_AREA)
        static_mask = (mm < 35).astype(np.uint8) * 255
    else:
        static_mask = np.ones((h, w), dtype=np.uint8) * 255
        if roi_box:
            x1, y1, x2, y2 = roi_box
            static_mask[y1:y2, x1:x2] = 0
        else:
            for x1, y1, x2, y2 in defect_boxes:
                static_mask[y1:y2, x1:x2] = 0

    static_frac = float((static_mask > 0).mean())
    method, aligned, shift_px = estimate_alignment(
        raw, tgt, static_mask,
        max_shift_px=args.max_shift_px,
        min_static_frac=args.min_static_frac,
        aspect_diff=aspect_diff,
    )
    aligned_cl = color_lock_lab(aligned, tgt, static_mask)

    if args.mode == "blur":
        alpha = alpha_blur_mode(mm, aligned_cl, tgt, label=args.label, static_frac=static_frac)
        for x1, y1, x2, y2 in protect_boxes:
            pm = np.zeros((h, w), dtype=np.float32)
            pm[y1:y2, x1:x2] = 1.0
            alpha *= (1.0 - cv2.GaussianBlur(pm, (0, 0), 4.0))
    else:
        alpha = alpha_anatomy_mode(aligned_cl, tgt, defect_boxes, roi_box, protect_boxes)

    a3 = alpha[:, :, None]
    comp = np.clip(aligned_cl.astype(np.float32) * a3 + tgt.astype(np.float32) * (1.0 - a3), 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, comp)

    metrics = {
        "mode": args.mode,
        "source_dims": source_dims,
        "aspect_diff": round(float(aspect_diff), 5),
        "fit_mode": fit_mode,
        "static_frac": round(static_frac, 4),
        "align_method": method,
        "shift_px": round(shift_px, 3),
        "alpha_mean": round(float(alpha.mean()), 4),
        "raw_static_ssim": round(masked_ssim(raw, tgt, static_mask), 4),
        "final_static_ssim": round(masked_ssim(comp, tgt, static_mask), 4),
        "final_static_mad": round(masked_mad(comp, tgt, static_mask), 3),
        "black_border_introduced": has_introduced_black_border(comp, tgt),
        "out": os.path.abspath(args.out),
    }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
