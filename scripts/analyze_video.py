#!/usr/bin/env python3
"""
Stage 0 & 1: Full-video frame sharpness, motion, shot segmentation, and anime style detection.
Outputs metrics.json + optional representative frames for visual anime/style confirmation.
"""

import argparse
import json
import os
import time
import sys
import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from soft_focus_detect import (
    _compute_temporal_sigs as _sf_compute_temporal_sigs,
    analyze_frame_features as _sf_analyze_frame,
    classify_soft_focus_records as _sf_classify,
    render_timeline_chart as _sf_render_timeline,
)


def compute_grid_sharpness(gx, gy, rows=4, cols=8):
    h, w = gx.shape
    bh, bw = h // rows, w // cols
    g2 = gx * gx + gy * gy
    vals = []
    for r in range(rows):
        for c in range(cols):
            patch = g2[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            vals.append(float(patch.mean()))
    vals.sort(reverse=True)
    return float(np.mean(vals[:4])), float(np.median(vals))


def estimate_anime_score(bgr_small: np.ndarray) -> dict:
    """
    Lightweight heuristic to estimate whether a frame looks like 2D cel-shaded anime:
    Anime tends to have large flat-gradient interior regions paired with crisp dark ink edges
    and moderately vivid color saturation. Always confirm visually via read_file!
    """
    gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    flat_ratio = float((gmag < 12.0).mean())
    strong_edge_ratio = float((gmag > 85.0).mean())
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    sat_p75 = float(np.percentile(hsv[:, :, 1], 75))
    # Quantized/cel-shaded proxy: bilateral filter difference is small in anime vs textured live-action
    bilat = cv2.bilateralFilter(bgr_small, 7, 50, 50)
    micro_tex = float(np.abs(bgr_small.astype(np.float32) - bilat.astype(np.float32)).mean())

    # Heuristic score in [0, 1]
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


def main():
    parser = argparse.ArgumentParser(description="Analyze AI-generated video for sharpness, motion, shots, and anime style.")
    parser.add_argument("--video", required=True, help="Path to source video")
    parser.add_argument("--out-dir", required=True, help="Output directory for metrics.json and sample frames")
    parser.add_argument("--width", type=int, default=960, help="Analysis width (default 960)")
    parser.add_argument("--height", type=int, default=540, help="Analysis height (default 540)")
    parser.add_argument("--top-crop-frac", type=float, default=0.02, help="Top edge strip excluded from soft-focus analysis")
    parser.add_argument("--sub-band-frac", type=float, default=0.17, help="Bottom subtitle strip excluded from soft-focus analysis")
    parser.add_argument("--skip-soft-focus", action="store_true", help="Skip full-resolution soft-focus/low-res detection")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {args.video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    aw, ah = args.width, args.height
    print(f"Video: {width}x{height} @ {fps:.3f} fps, est frames: {total_est}")

    sample_targets = set()
    if total_est > 10:
        for frac in [0.15, 0.45, 0.75]:
            sample_targets.add(int(total_est * frac))

    metrics = []
    sf_records = []
    anime_samples = []
    prev_gray = None
    prev_hist = None
    t0 = time.time()
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        small = cv2.resize(frame, (aw, ah), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray_f = gray.astype(np.float32)

        if idx in sample_targets:
            cv2.imwrite(os.path.join(args.out_dir, f"style_sample_{idx:05d}.jpg"), small, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            anime_samples.append(estimate_anime_score(small))

        luma_mean = float(gray_f.mean())
        luma_std = float(gray_f.std())
        lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
        lap_var = float(lap.var())

        gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        g2 = gx * gx + gy * gy
        tenengrad = float(g2.mean())
        p95_grad = float(np.percentile(np.sqrt(g2), 95))

        blur1 = cv2.GaussianBlur(gray_f, (0, 0), 1.0)
        blur3 = cv2.GaussianBlur(gray_f, (0, 0), 3.0)
        blur9 = cv2.GaussianBlur(gray_f, (0, 0), 9.0)
        fine_e = float(np.mean((gray_f - blur1) ** 2))
        mid_e = float(np.mean((blur1 - blur3) ** 2))
        coarse_e = float(np.mean((blur3 - blur9) ** 2))
        hf_ratio = fine_e / (coarse_e + 1e-3)
        mf_ratio = mid_e / (coarse_e + 1e-3)

        top4_ten, med_ten = compute_grid_sharpness(gx, gy)

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        if prev_gray is not None:
            diff = np.abs(gray_f - prev_gray)
            motion_mad = float(diff.mean())
            motion_p90 = float(np.percentile(diff, 90))
            hist_corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            thresh = max(8.0, float(np.percentile(diff, 85)))
            mask = diff >= thresh
            if mask.sum() > 200:
                mz_hf = float(np.mean((gray_f[mask] - blur1[mask]) ** 2))
                mz_coarse = float(np.mean((blur3[mask] - blur9[mask]) ** 2))
                mz_hf_ratio = mz_hf / (mz_coarse + 1e-3)
                mz_ten = float(g2[mask].mean())
            else:
                mz_hf_ratio = hf_ratio
                mz_ten = tenengrad
        else:
            motion_mad = 0.0
            motion_p90 = 0.0
            hist_corr = 1.0
            mz_hf_ratio = hf_ratio
            mz_ten = tenengrad

        metrics.append({
            "idx": idx,
            "t": round(idx / fps, 4),
            "luma_mean": round(luma_mean, 2),
            "luma_std": round(luma_std, 2),
            "lap_var": round(lap_var, 2),
            "tenengrad": round(tenengrad, 2),
            "p95_grad": round(p95_grad, 2),
            "hf_ratio": round(hf_ratio, 5),
            "mf_ratio": round(mf_ratio, 5),
            "top4_ten": round(top4_ten, 2),
            "med_ten": round(med_ten, 2),
            "motion_mad": round(motion_mad, 3),
            "motion_p90": round(motion_p90, 2),
            "hist_corr": round(hist_corr, 4),
            "mz_hf_ratio": round(mz_hf_ratio, 5),
            "mz_ten": round(mz_ten, 2),
        })

        if not args.skip_soft_focus:
            sf_records.append(
                _sf_analyze_frame(
                    frame,
                    idx=idx,
                    top_crop_frac=args.top_crop_frac,
                    sub_band_frac=args.sub_band_frac,
                    include_sig=True,
                )
            )

        prev_gray = gray_f
        prev_hist = hist
        idx += 1
        if idx % 500 == 0:
            print(f"Processed {idx} frames ({time.time() - t0:.1f}s)")

    cap.release()
    n = len(metrics)

    # Shot segmentation (including subtle same-palette hard cuts)
    is_cut = [False] * n
    is_cut[0] = True
    for i in range(1, n):
        m = metrics[i]
        if (m["hist_corr"] < 0.65 and m["motion_mad"] > 18.0) or (m["hist_corr"] < 0.45) or (m["motion_mad"] > 45.0 and m["hist_corr"] < 0.80) or (m["hist_corr"] < 0.72 and m["motion_mad"] > 18.0):
            is_cut[i] = True
    for i in range(1, n - 1):
        if not is_cut[i] and metrics[i]["motion_mad"] > 26.0 and metrics[i - 1]["motion_mad"] < 6.0 and metrics[i + 1]["motion_mad"] < 6.0:
            is_cut[i] = True

    shots = []
    cur_s = 0
    for i in range(1, n):
        if is_cut[i]:
            shots.append((cur_s, i - 1))
            cur_s = i
    shots.append((cur_s, n - 1))

    for shot_id, (s, e) in enumerate(shots):
        shot_len = e - s + 1
        hf_arr = np.array([metrics[i]["hf_ratio"] for i in range(s, e + 1)])
        ten_arr = np.array([metrics[i]["tenengrad"] for i in range(s, e + 1)])
        top4_arr = np.array([metrics[i]["top4_ten"] for i in range(s, e + 1)])
        mz_arr = np.array([metrics[i]["mz_hf_ratio"] for i in range(s, e + 1)])
        hf_p75 = float(np.percentile(hf_arr, 75)) + 1e-6
        ten_p75 = float(np.percentile(ten_arr, 75)) + 1e-6
        top4_p75 = float(np.percentile(top4_arr, 75)) + 1e-6

        for k, i in enumerate(range(s, e + 1)):
            lo = max(0, k - 5)
            hi = min(shot_len, k + 6)
            loc_hf = float(np.percentile(hf_arr[lo:hi], 80)) + 1e-6
            loc_ten = float(np.percentile(ten_arr[lo:hi], 80)) + 1e-6
            loc_mz = float(np.percentile(mz_arr[lo:hi], 80)) + 1e-6
            metrics[i]["shot_id"] = shot_id
            metrics[i]["shot_len"] = shot_len
            metrics[i]["is_shot_start"] = (i == s)
            metrics[i]["hf_rel_shot"] = round(metrics[i]["hf_ratio"] / hf_p75, 4)
            metrics[i]["ten_rel_shot"] = round(metrics[i]["tenengrad"] / ten_p75, 4)
            metrics[i]["top4_rel_shot"] = round(metrics[i]["top4_ten"] / top4_p75, 4)
            metrics[i]["hf_rel_loc"] = round(metrics[i]["hf_ratio"] / loc_hf, 4)
            metrics[i]["ten_rel_loc"] = round(metrics[i]["tenengrad"] / loc_ten, 4)
            metrics[i]["mz_rel_loc"] = round(metrics[i]["mz_hf_ratio"] / loc_mz, 4)

    avg_anime = float(np.mean([s["anime_heuristic_score"] for s in anime_samples])) if anime_samples else 0.0
    is_anime_likely = avg_anime >= 0.55

    sf_summary = None
    if not args.skip_soft_focus and sf_records:
        shot_ids_list = [int(m["shot_id"]) for m in metrics]
        _sf_compute_temporal_sigs(sf_records)
        sf_report = _sf_classify(sf_records, fps=fps, shot_ids_override=shot_ids_list)
        sf_report["source"] = os.path.abspath(args.video)
        sf_report["fps"] = round(fps, 6)
        sf_json_path = os.path.join(args.out_dir, "soft_focus_report.json")
        sf_tl_path = os.path.join(args.out_dir, "soft_focus_timeline.jpg")
        with open(sf_json_path, "w") as sf_f:
            json.dump(sf_report, sf_f, ensure_ascii=False)
        _sf_render_timeline(sf_report, sf_tl_path)
        for m, sf_m in zip(metrics, sf_report["frames"]):
            m["soft_focus_class"] = sf_m["soft_focus_class"]
            m["soft_focus_score"] = sf_m["soft_focus_score"]
            m["recommended_route"] = sf_m["recommended_route"]
            m["subj_dog"] = sf_m.get("subj_dog")
            m["subj_ew"] = sf_m.get("subj_ew")
            m["subj_roll3"] = sf_m.get("subj_roll3")
        sf_summary = {
            **sf_report["summary"],
            "baseline": sf_report["baseline"],
            "report_path": sf_json_path,
            "timeline_img": sf_tl_path,
        }

    out_path = os.path.join(args.out_dir, "metrics.json")
    payload = {
        "video": os.path.abspath(args.video),
        "fps": fps,
        "width": width,
        "height": height,
        "num_frames": n,
        "num_shots": len(shots),
        "anime_detection": {
            "avg_score": round(avg_anime, 3),
            "is_anime_likely": is_anime_likely,
            "samples": anime_samples,
            "note": "Always confirm anime style visually via style_sample_*.jpg before prompting user for Anime4K.",
        },
        "soft_focus": sf_summary,
        "shots": shots,
        "frames": metrics,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)

    sf_note = (
        f", soft_focus={sf_summary['soft_focus_frames_count']}f/{sf_summary['soft_focus_shots_count']}shots"
        if sf_summary else ""
    )
    print(f"Done: {n} frames, {len(shots)} shots, anime_likely={is_anime_likely} (score={avg_anime:.2f}){sf_note}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
