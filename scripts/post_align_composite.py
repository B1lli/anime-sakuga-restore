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


def warp_sanity(M, w, h):
    a, b, _ = M[0]
    c, d, _ = M[1]
    sx, sy = math.hypot(a, c), math.hypot(b, d)
    rot = math.degrees(math.atan2(c, a))
    pts = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1], [w / 2.0, h / 2.0, 1]], dtype=np.float64)
    rms = float(np.sqrt(np.mean(np.linalg.norm(pts @ M.T - pts[:, :2], axis=1) ** 2)))
    sane = 0.85 <= sx <= 1.15 and 0.85 <= sy <= 1.15 and abs(rot) <= 6.0 and rms <= 120.0
    return sane, rms


def estimate_alignment(raw_bgr, target_bgr, static_mask):
    h, w = target_bgr.shape[:2]
    scale = 0.5
    sw, sh = int(w * scale), int(h * scale)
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
            good = [m for m, n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2) if m.distance < 0.75 * n.distance]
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

    eval_mask = static_mask if (static_mask > 0).mean() >= 0.12 else np.ones((h, w), dtype=np.uint8) * 255
    best, best_score = None, -1e9
    for name, M in candidates:
        sane, rms = warp_sanity(M, w, h)
        if not sane:
            continue
        warped = cv2.warpAffine(raw_bgr, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        sc = masked_ssim(warped, target_bgr, eval_mask)
        if sc > best_score:
            best_score = sc
            best = (name, M, warped, rms)
    name, M, warped, rms = best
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


def alpha_blur_mode(motion_mask, aligned_bgr, target_bgr):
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
    return np.clip(np.maximum(comb.astype(np.float32) / 255.0, outer), 0.0, 1.0)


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
    args = p.parse_args()

    tgt = cv2.imread(args.target)
    raw = cv2.imread(args.raw)
    if tgt is None or raw is None:
        raise RuntimeError("Failed to load target or raw image")
    h, w = tgt.shape[:2]
    if raw.shape[:2] != (h, w):
        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LANCZOS4)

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

    method, aligned, shift_px = estimate_alignment(raw, tgt, static_mask)
    aligned_cl = color_lock_lab(aligned, tgt, static_mask)

    if args.mode == "blur":
        alpha = alpha_blur_mode(mm, aligned_cl, tgt)
    else:
        alpha = alpha_anatomy_mode(aligned_cl, tgt, defect_boxes, roi_box, protect_boxes)

    a3 = alpha[:, :, None]
    comp = np.clip(aligned_cl.astype(np.float32) * a3 + tgt.astype(np.float32) * (1.0 - a3), 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, comp)

    metrics = {
        "mode": args.mode,
        "align_method": method,
        "shift_px": round(shift_px, 3),
        "raw_static_ssim": round(masked_ssim(raw, tgt, static_mask), 4),
        "final_static_ssim": round(masked_ssim(comp, tgt, static_mask), 4),
        "final_static_mad": round(masked_mad(comp, tgt, static_mask), 3),
        "out": os.path.abspath(args.out),
    }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
