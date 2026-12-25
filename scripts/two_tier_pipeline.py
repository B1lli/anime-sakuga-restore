#!/usr/bin/env python3
"""
Production Two-Tier AI Video Refinement Pipeline (Unified State-Machine CLI).

Subcommands:
  profile       Full-video frame profiling, anime detection & Tier-0/1/2 triage boards
  prepare-jobs  Batch lossless triplet kit extraction + NB-4/NB-2/AN-3/AN-2 prompt packs
  postprocess   Static ECC/SIFT alignment, LAB color-lock, ShapeLock/ROI composite & QA gates
  splice        Single-pass streaming master render (Tier 2 > Tier 1 > Tier 0 w/ inheritance > Orig)
  upscale       Official Anime4K v4.0.1 GPU super-resolution via mpv + 1:1 4K crop QA
  compare       Side-by-side 1.0x + 0.35x showcase MP4 with color-coded Tier-0/1/2 badges
  status        Print checkpoint state machine progress for a --run-dir
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure sibling pipeline modules resolve cleanly regardless of cwd
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from compositor import build_postprocess_qa_board, postprocess_frame
from pipeline_core import (
    PipelineState,
    atomic_write_json,
    build_motion_mask,
    build_replacement_map,
    clamp_box,
    compute_grid_sharpness,
    detect_blur_frames,
    enforce_temporal_guards,
    estimate_anime_score,
    extract_frames_single_pass,
    find_same_shot_bookends,
    parse_box,
    parse_boxes,
    parse_labeled_boxes,
    probe_video,
    read_json,
    refine_cuts,
    remux_external_audio,
    resolve_splice_plan,
    verify_video_parity,
)
from prompt_templates import render_prompt, route_tier1, route_tier2
from soft_focus_detect import (
    analyze_frames_dir_soft_focus,
    analyze_video_soft_focus,
    render_timeline_chart as render_soft_focus_timeline,
)
from soft_focus_refine import (
    REALESRGAN_MODEL_DEFAULT,
    refine_soft_focus_frames,
)
from visual_qa import (
    _extract_src_indices_from_plan,
    audit_temporal_integrity,
    build_anime4k_compare_sheet,
    build_comparison_video,
    build_contact_sheet,
    build_tier0_summary_sheet,
    quarantine_frame_maps,
    scan_cross_cut_leaks,
)


ANIME4K_URL = "https://github.com/bloc97/Anime4K/releases/download/v4.0.1/Anime4K_v4.0.zip"
ANIME4K_CACHE = Path.home() / ".cache" / "anime-sakuga-restore" / "anime4k_v4"
ANIME4K_PRESETS = {
    "A": [
        "Anime4K_Clamp_Highlights.glsl",
        "Anime4K_Restore_CNN_M.glsl",
        "Anime4K_Upscale_CNN_x2_M.glsl",
        "Anime4K_AutoDownscalePre_x2.glsl",
        "Anime4K_AutoDownscalePre_x4.glsl",
        "Anime4K_Upscale_CNN_x2_S.glsl",
    ],
    "A+A": [
        "Anime4K_Clamp_Highlights.glsl",
        "Anime4K_Restore_CNN_M.glsl",
        "Anime4K_Upscale_CNN_x2_M.glsl",
        "Anime4K_Restore_CNN_S.glsl",
        "Anime4K_AutoDownscalePre_x2.glsl",
        "Anime4K_AutoDownscalePre_x4.glsl",
        "Anime4K_Upscale_CNN_x2_S.glsl",
    ],
    "B": [
        "Anime4K_Clamp_Highlights.glsl",
        "Anime4K_Restore_CNN_Soft_M.glsl",
        "Anime4K_Upscale_CNN_x2_M.glsl",
        "Anime4K_AutoDownscalePre_x2.glsl",
        "Anime4K_AutoDownscalePre_x4.glsl",
        "Anime4K_Upscale_CNN_x2_S.glsl",
    ],
    "C": [
        "Anime4K_Clamp_Highlights.glsl",
        "Anime4K_Upscale_Denoise_CNN_x2_M.glsl",
        "Anime4K_AutoDownscalePre_x2.glsl",
        "Anime4K_AutoDownscalePre_x4.glsl",
        "Anime4K_Upscale_CNN_x2_S.glsl",
    ],
    "HQ_A": [
        "Anime4K_Clamp_Highlights.glsl",
        "Anime4K_Restore_CNN_VL.glsl",
        "Anime4K_Upscale_CNN_x2_VL.glsl",
        "Anime4K_AutoDownscalePre_x2.glsl",
        "Anime4K_AutoDownscalePre_x4.glsl",
        "Anime4K_Upscale_CNN_x2_M.glsl",
    ],
}


def ensure_anime4k_shaders() -> Path:
    ANIME4K_CACHE.mkdir(parents=True, exist_ok=True)
    if (ANIME4K_CACHE / "Anime4K_Restore_CNN_M.glsl").exists():
        return ANIME4K_CACHE
    zip_path = ANIME4K_CACHE / "Anime4K_v4.0.zip"
    print(f"Downloading Anime4K v4.0.1 shaders to {ANIME4K_CACHE} ...")
    urllib.request.urlretrieve(ANIME4K_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(ANIME4K_CACHE)
    zip_path.unlink(missing_ok=True)
    return ANIME4K_CACHE


def _parse_idx_csv(spec: str) -> List[int]:
    if not spec or not spec.strip():
        return []
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def _load_frame_override_arg(specs: List[str]) -> Dict[int, str]:
    """Parse repeated 'FRAME_IDX=PATH' entries."""
    out: Dict[int, str] = {}
    for s in specs:
        if "=" not in s:
            raise ValueError(f"Expected IDX=PATH override, got: {s}")
        k, v = s.split("=", 1)
        idx = int(k.strip())
        p = Path(v.strip()).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Override image not found for frame #{idx}: {p}")
        out[idx] = str(p)
    return out


# ---------------------------------------------------------------------------
# Subcommand 1: profile
# ---------------------------------------------------------------------------
def _analyze_video_frames(video_path: str, probe: Dict[str, Any], aw: int, ah: int) -> Tuple[Dict[str, Any], Dict[int, np.ndarray]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(probe["fps"] or cap.get(cv2.CAP_PROP_FPS) or 24.0)
    est = int(probe.get("nb_frames") or cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_targets = {int(est * f) for f in (0.15, 0.45, 0.75)} if est > 10 else {0}

    metrics = []
    style_frames: Dict[int, np.ndarray] = {}
    prev_gray = None
    prev_hist = None
    idx = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (aw, ah), interpolation=cv2.INTER_AREA)
        if idx in sample_targets:
            style_frames[idx] = small
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gf = gray.astype(np.float32)

        lap_var = float(cv2.Laplacian(gf, cv2.CV_32F, ksize=3).var())
        gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
        g2 = gx * gx + gy * gy
        tenengrad = float(g2.mean())
        p95_grad = float(np.percentile(np.sqrt(g2), 95))

        b1 = cv2.GaussianBlur(gf, (0, 0), 1.0)
        b3 = cv2.GaussianBlur(gf, (0, 0), 3.0)
        b9 = cv2.GaussianBlur(gf, (0, 0), 9.0)
        fine_e = float(np.mean((gf - b1) ** 2))
        mid_e = float(np.mean((b1 - b3) ** 2))
        coarse_e = float(np.mean((b3 - b9) ** 2))
        hf_ratio = fine_e / (coarse_e + 1e-3)
        mf_ratio = mid_e / (coarse_e + 1e-3)
        top4_ten, med_ten = compute_grid_sharpness(gx, gy)

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        if prev_gray is not None:
            diff = np.abs(gf - prev_gray)
            motion_mad = float(diff.mean())
            motion_p90 = float(np.percentile(diff, 90))
            hist_corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            th = max(8.0, float(np.percentile(diff, 85)))
            mask = diff >= th
            if int(mask.sum()) > 200:
                mz_hf = float(np.mean((gf[mask] - b1[mask]) ** 2))
                mz_c = float(np.mean((b3[mask] - b9[mask]) ** 2))
                mz_hf_ratio = mz_hf / (mz_c + 1e-3)
                mz_ten = float(g2[mask].mean())
            else:
                mz_hf_ratio, mz_ten = hf_ratio, tenengrad
        else:
            motion_mad, motion_p90, hist_corr = 0.0, 0.0, 1.0
            mz_hf_ratio, mz_ten = hf_ratio, tenengrad

        metrics.append({
            "idx": idx,
            "t": round(idx / fps, 4),
            "luma_mean": round(float(gf.mean()), 2),
            "luma_std": round(float(gf.std()), 2),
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
        prev_gray = gf
        prev_hist = hist
        idx += 1
        if idx % 500 == 0:
            print(f"[profile] analyzed {idx} frames ({time.time() - t0:.1f}s)")
    cap.release()
    return {
        "video": str(Path(video_path).resolve()),
        "fps": fps,
        "width": probe["width"],
        "height": probe["height"],
        "num_frames": len(metrics),
        "frames": metrics,
    }, style_frames


def cmd_profile(args: argparse.Namespace) -> None:
    video = str(Path(args.video).resolve())
    run_dir = Path(args.run_dir).resolve()
    prof_dir = run_dir / "profile"
    prof_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_video(video, count_packets=True)
    state = PipelineState(run_dir, source_video=video)

    params = {
        "video": video,
        "metrics_in": str(Path(args.metrics_in).resolve()) if args.metrics_in else None,
        "tier0_report": str(Path(args.tier0_report).resolve()) if args.tier0_report else None,
        "mode": args.mode,
        "hf_loc": args.hf_loc,
        "combo": args.combo,
        "mot": args.mot,
        "sustained_hf": args.sustained_hf,
        "max_hold": args.max_hold,
        "max_fallback_dist": args.max_fallback_dist,
        "max_tier1": args.max_tier1,
        "max_tier2": args.max_tier2,
        "pin_tier1": sorted(_parse_idx_csv(args.pin_tier1)),
        "pin_tier2": sorted(_parse_idx_csv(args.pin_tier2)),
        "skip_soft_focus": bool(args.skip_soft_focus),
        "top_crop_frac": args.top_crop_frac,
        "sub_band_frac": args.sub_band_frac,
    }
    metrics_out = prof_dir / "metrics.json"
    triage_out = prof_dir / "triage_plan.json"
    tier0_out = prof_dir / "tier0_report.json"

    if state.can_resume_stage("profile", params, [metrics_out, triage_out, tier0_out], force=args.force):
        print("[profile] resumable checkpoint hit — skipping (use --force to rerun).")
        return

    state.start_stage("profile", params)
    try:
        if args.metrics_in:
            payload = read_json(args.metrics_in)
            if payload["num_frames"] != len(payload["frames"]):
                payload["num_frames"] = len(payload["frames"])
            if probe.get("nb_frames") and payload["num_frames"] != probe["nb_frames"]:
                raise ValueError(f"metrics_in num_frames ({payload['num_frames']}) != video frames ({probe['nb_frames']})")
            payload["video"] = video
            style_frames: Dict[int, np.ndarray] = {}
            n = payload["num_frames"]
            sample_idxs = [int(n * f) for f in (0.15, 0.45, 0.75)] if n > 10 else [0]
            raw_styles = extract_frames_single_pass(video, sample_idxs)
            for sidx, im in raw_styles.items():
                style_frames[sidx] = cv2.resize(im, (args.width, args.height), interpolation=cv2.INTER_AREA)
            recompute_rel = False
        else:
            payload, style_frames = _analyze_video_frames(video, probe, args.width, args.height)
            recompute_rel = True

        # Anime detection (preserve existing if present, else compute fresh)
        anime_samples = []
        style_paths = []
        for sidx, small in sorted(style_frames.items()):
            sp = prof_dir / f"style_sample_{sidx:05d}.jpg"
            cv2.imwrite(str(sp), small, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            style_paths.append(str(sp))
            anime_samples.append({"idx": sidx, **estimate_anime_score(small)})
        avg_anime = float(np.mean([s["anime_heuristic_score"] for s in anime_samples])) if anime_samples else 0.0
        payload["anime_detection"] = {
            "avg_score": round(avg_anime, 3),
            "is_anime_likely": avg_anime >= 0.55,
            "samples": anime_samples,
            "style_sample_images": style_paths,
            "note": "Always confirm visually before offering optional Anime4K 4K super-resolution.",
        }

        frames = payload["frames"]
        is_cut, shot_ids, shot_lens, shots = refine_cuts(frames, recompute_rel=recompute_rel)
        payload["shots"] = shots
        payload["num_shots"] = len(shots)

        # Tier-0 blur map (reuse read-only if supplied, else compute fresh)
        flagged, reasons = detect_blur_frames(
            frames, is_cut=is_cut, shot_lens=shot_lens,
            hf_loc_th=args.hf_loc, combo_th=args.combo, mot_th=args.mot, sustained_hf_th=args.sustained_hf,
        )
        if args.tier0_report:
            t0_raw = read_json(args.tier0_report)
            frame_map = [int(x) for x in t0_raw["frame_map"]]
            runs = t0_raw.get("runs", [])
            t0_source = str(Path(args.tier0_report).resolve())
            if len(frame_map) != len(frames):
                raise ValueError("tier0_report frame_map length mismatch.")
            frame_map, t0_guard = enforce_temporal_guards(
                frame_map, shot_ids=shot_ids, max_fallback_dist=args.max_fallback_dist, max_hold=args.max_hold
            )
            if t0_guard["reverted_total"] > 0:
                print(f"[profile] WARN: sanitized {t0_guard['reverted_total']} unsafe Tier-0 mapping(s): {t0_guard['reverted_counts']}")
            # Sync flagged with frame_map replacements so bookends avoid held frames
            for i, src in enumerate(frame_map):
                if src != i:
                    flagged[i] = True
        else:
            frame_map, runs = build_replacement_map(
                frames, flagged, shot_ids=shot_ids, mode=args.mode, max_hold=args.max_hold, max_fallback_dist=args.max_fallback_dist
            )
            frame_map, t0_guard = enforce_temporal_guards(
                frame_map, shot_ids=shot_ids, max_fallback_dist=args.max_fallback_dist, max_hold=args.max_hold
            )
            t0_source = "computed"

        cross_cut = t0_guard["cross_cut_violations"]
        if cross_cut != 0:
            raise RuntimeError(f"Tier-0 cross-cut safety invariant violated: {cross_cut} frames!")
        if t0_guard["max_abs_offset"] > args.max_fallback_dist or t0_guard["mono_violations"] != 0 or t0_guard["max_syn_run"] > args.max_hold:
            raise RuntimeError(f"Tier-0 temporal guard invariant violated: {t0_guard}")

        anchor_usage: Dict[int, List[int]] = {}
        for i, src in enumerate(frame_map):
            if src != i:
                anchor_usage.setdefault(src, []).append(i)

        run_len_of: Dict[int, int] = {}
        for a, b, _ in runs:
            L = b - a + 1
            for j in range(a, b + 1):
                run_len_of[j] = L

        # Tier-1 candidate selection (prioritize long blur anchors + severe high-motion blur dips)
        t1_scored: List[Tuple[float, int, str]] = []
        for i, m in enumerate(frames):
            if is_cut[i] or shot_lens[i] < 4 or m["luma_std"] < 14.0:
                continue
            rlen = run_len_of.get(i, 0)
            refs = len(anchor_usage.get(i, []))
            is_severe = flagged[i] and m["hf_rel_loc"] < 0.62 and m["motion_mad"] >= 14.0
            if refs >= 1 or rlen >= 4 or is_severe:
                sc = (25.0 * refs) + (15.0 if rlen >= 4 else 0.0) + max(0.0, 1.0 - m["hf_rel_loc"]) * 40.0 + min(m["motion_mad"], 40.0) * 0.6
                why = []
                if refs >= 1:
                    why.append(f"anchor_x{refs}")
                if rlen >= 4:
                    why.append(f"long_run_{rlen}")
                if is_severe:
                    why.append("severe_blur")
                t1_scored.append((sc, i, "+".join(why)))
        t1_scored.sort(reverse=True)
        # Keep diversity: max 1 auto candidate per shot unless pinned
        tier1_auto: List[int] = []
        seen_t1_shots = set()
        for _, idx, _ in t1_scored:
            sid = shot_ids[idx]
            if sid in seen_t1_shots:
                continue
            seen_t1_shots.add(sid)
            tier1_auto.append(idx)
            if len(tier1_auto) >= args.max_tier1:
                break
        tier1_candidates = sorted(set(tier1_auto) | set(params["pin_tier1"]))

        # Tier-2 sharp-but-action anatomy discovery (distinct shots across timeline)
        per_shot_best: Dict[int, Tuple[float, int]] = {}
        shot_bounds = {sid: (s[0], s[1]) for sid, s in enumerate(shots)}
        for m in frames:
            i = m["idx"]
            sid = m["shot_id"]
            s0, s1 = shot_bounds[sid]
            if i <= s0 + 1 or i >= s1 - 1 or m["shot_len"] < 6:
                continue
            if m["hf_rel_loc"] < 0.68 or m["motion_mad"] < 10.0 or m["luma_mean"] < 32.0:
                continue
            sc = m["motion_mad"] * (1.0 + 0.005 * m["motion_p90"]) * min(m["hf_rel_loc"], 1.15)
            if sid not in per_shot_best or sc > per_shot_best[sid][0]:
                per_shot_best[sid] = (sc, i)
        half = len(frames) // 2
        half_cap = max(1, args.max_tier2 // 2)
        t2_first = sorted([(sc, idx) for sc, idx in per_shot_best.values() if idx < half], reverse=True)[:half_cap]
        t2_second = sorted([(sc, idx) for sc, idx in per_shot_best.values() if idx >= half], reverse=True)[: args.max_tier2 - half_cap]
        tier2_candidates = sorted({idx for _, idx in (t2_first + t2_second)} | set(params["pin_tier2"]))

        t1_set = set(tier1_candidates)
        t2_set = set(tier2_candidates)
        replaced_set = {i for i, src in enumerate(frame_map) if src != i}

        sf_report = None
        sf_out = prof_dir / "soft_focus_report.json"
        sf_tl = prof_dir / "soft_focus_timeline.jpg"
        sf_set = set()
        if not args.skip_soft_focus:
            sf_report = analyze_video_soft_focus(
                video,
                top_crop_frac=args.top_crop_frac,
                sub_band_frac=args.sub_band_frac,
                shot_ids_override=shot_ids,
            )
            atomic_write_json(sf_out, sf_report, indent=None)
            render_soft_focus_timeline(sf_report, sf_tl)
            sf_set = set(int(x) for x in sf_report.get("soft_focus_frames", []))
            for m, sf_m in zip(frames, sf_report["frames"]):
                m["soft_focus_class"] = sf_m["soft_focus_class"]
                m["soft_focus_score"] = sf_m["soft_focus_score"]
                m["recommended_route"] = sf_m["recommended_route"]
            payload["soft_focus"] = sf_report["summary"]

        primary_counts = {
            "KEEP": 0,
            "TIER0_HOLD": 0,
            "TIER0_5_SOFT_FOCUS": 0,
            "TIER1_BLUR_REDRAW": 0,
            "TIER2_ANATOMY_AUDIT": 0,
        }
        per_frame_triage = []
        sf_frames_by_idx = {m["idx"]: m for m in sf_report["frames"]} if sf_report else {}
        for i, m in enumerate(frames):
            is_prot = bool(is_cut[i] or shot_lens[i] < 4 or m["luma_std"] < 14.0)
            sf_m = sf_frames_by_idx.get(i)
            if i in t2_set:
                pcls = "TIER2_ANATOMY_AUDIT"
            elif i in t1_set:
                pcls = "TIER1_BLUR_REDRAW"
            elif i in sf_set:
                pcls = "TIER0_5_SOFT_FOCUS"
            elif i in replaced_set:
                pcls = "TIER0_HOLD"
            else:
                pcls = "KEEP"
            primary_counts[pcls] += 1
            per_frame_triage.append({
                "idx": i,
                "shot_id": shot_ids[i],
                "primary_class": pcls,
                "is_protected": is_prot,
                "soft_focus_class": sf_m["soft_focus_class"] if sf_m else None,
                "soft_focus_score": sf_m["soft_focus_score"] if sf_m else None,
                "recommended_route": sf_m["recommended_route"] if sf_m else None,
                "tier0_anchor": frame_map[i] if i in replaced_set else None,
                "tier0_refs": anchor_usage.get(i, []),
                "blur_reason": reasons[i] or None,
                "run_len": run_len_of.get(i, 0),
            })

        t0_summary = {
            "source": t0_source,
            "total_frames": len(frames),
            "replaced_frames": len(replaced_set),
            "replaced_pct": round(100.0 * len(replaced_set) / max(1, len(frames)), 2),
            "num_runs": len(runs),
            "cross_cut_errors": cross_cut,
            "temporal_guard": t0_guard,
            "multi_ref_anchors": len([a for a, r in anchor_usage.items() if len(r) >= 2]),
            "total_tier0_anchors": len(anchor_usage),
            "mode": args.mode,
        }
        atomic_write_json(metrics_out, payload, indent=None)
        atomic_write_json(tier0_out, {"summary": t0_summary, "frame_map": frame_map, "runs": runs})
        atomic_write_json(triage_out, {
            "video": video,
            "probe": probe,
            "anime_detection": payload["anime_detection"],
            "tier0_summary": t0_summary,
            "primary_counts": primary_counts,
            "tier1_candidates": tier1_candidates,
            "tier2_candidates": tier2_candidates,
            "soft_focus_summary": sf_report["summary"] if sf_report else None,
            "soft_focus_frames": sorted(sf_set),
            "anchor_usage": {str(k): v for k, v in sorted(anchor_usage.items())},
            "frames": per_frame_triage,
        })

        # Visual triage contact sheets
        by_idx = {m["idx"]: m for m in frames}
        t1_badges = {i: (f"T1({len(anchor_usage.get(i, []))}refs)" if i in anchor_usage else "T1 BLUR", (95, 240, 130)) for i in tier1_candidates}
        t2_badges = {i: ("T2 AUDIT", (55, 200, 255)) for i in tier2_candidates}
        t1_sheet = build_contact_sheet(
            video, tier1_candidates, by_idx, prof_dir / "tier1_candidates_sheet.jpg",
            f"TIER-1 BLUR REDRAW CANDIDATES ({len(tier1_candidates)} frames)",
            "Prioritized by Tier-0 anchor fanout + sustained runs>=4 + severe high-motion dips",
            badge_map=t1_badges,
        )
        t2_sheet = build_contact_sheet(
            video, tier2_candidates, by_idx, prof_dir / "tier2_candidates_sheet.jpg",
            f"TIER-2 ANATOMY AUDIT CANDIDATES ({len(tier2_candidates)} sharp high-action frames)",
            "Inspect visually for melted faces, extra/fused limbs, noodle weapons -> route AN-3 / AN-2",
            badge_map=t2_badges,
        )
        t0_sheet = build_tier0_summary_sheet(video, frame_map, by_idx, prof_dir / "tier0_summary_sheet.jpg", max_pairs=8)

        outputs = {"metrics": str(metrics_out), "tier0_report": str(tier0_out), "triage_plan": str(triage_out)}
        if t1_sheet:
            outputs["tier1_sheet"] = t1_sheet
        if t2_sheet:
            outputs["tier2_sheet"] = t2_sheet
        if t0_sheet:
            outputs["tier0_sheet"] = t0_sheet
        if sf_report is not None:
            outputs["soft_focus_report"] = str(sf_out)
            outputs["soft_focus_timeline"] = str(sf_tl)
        summary = {
            "num_frames": len(frames),
            "num_shots": len(shots),
            "is_anime_likely": payload["anime_detection"]["is_anime_likely"],
            "anime_score": payload["anime_detection"]["avg_score"],
            "primary_counts": primary_counts,
            "tier0_replaced_frames": len(replaced_set),
            "tier0_cross_cut_errors": cross_cut,
            "soft_focus_frames": len(sf_set),
            "soft_focus_shots": sf_report["summary"]["soft_focus_shots_count"] if sf_report else 0,
        }
        state.complete_stage("profile", outputs, summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    except Exception as exc:
        state.fail_stage("profile", str(exc))
        raise


# ---------------------------------------------------------------------------
# Subcommand 2: prepare-jobs
# ---------------------------------------------------------------------------
def _draw_defect_callout(target_bgr: np.ndarray, callout_boxes: List[Dict[str, Any]]) -> np.ndarray:
    h, w = target_bgr.shape[:2]
    callout = target_bgr.copy()
    colors = [(0, 255, 255), (0, 140, 255), (255, 255, 0), (255, 80, 255), (40, 255, 140)]
    for k, item in enumerate(callout_boxes):
        x1, y1, x2, y2 = clamp_box(item["box"], w, h)
        raw_col = item.get("color")
        col = tuple(int(c) for c in raw_col) if (isinstance(raw_col, (list, tuple)) and len(raw_col) == 3) else colors[k % len(colors)]
        label = str(item.get("label", f"DEFECT_{k + 1}")).strip()
        cv2.rectangle(callout, (x1, y1), (x2, y2), col, 5)
        cv2.putText(callout, label, (x1 + 6, max(32, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2, cv2.LINE_AA)
    return callout


def cmd_prepare_jobs(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    jobs_root = run_dir / "jobs"
    jobs_root.mkdir(parents=True, exist_ok=True)
    prof_metrics = read_json(run_dir / "profile" / "metrics.json")
    triage = read_json(run_dir / "profile" / "triage_plan.json")
    t0_data = read_json(run_dir / "profile" / "tier0_report.json")

    video = str(Path(args.video).resolve()) if args.video else prof_metrics["video"]
    state = PipelineState(run_dir, source_video=video)
    frames = prof_metrics["frames"]
    by_idx = {m["idx"]: m for m in frames}
    flagged = [src != i for i, src in enumerate(t0_data["frame_map"])]

    specs: List[Dict[str, Any]] = []
    if args.manifest:
        mdata = read_json(args.manifest)
        specs = mdata["jobs"] if isinstance(mdata, dict) else mdata
    else:
        for idx in triage["tier1_candidates"][: args.tier1_top]:
            specs.append({"frame_idx": int(idx), "tier": "tier1"})
        for idx in triage["tier2_candidates"][: args.tier2_top]:
            specs.append({"frame_idx": int(idx), "tier": "tier2"})
        if args.frames:
            for idx in _parse_idx_csv(args.frames):
                specs.append({"frame_idx": int(idx), "tier": args.tier})
    if not specs:
        raise ValueError("No jobs to prepare. Provide --manifest or --tier1-top/--tier2-top/--frames.")

    params = {
        "video": video,
        "manifest": str(Path(args.manifest).resolve()) if args.manifest else None,
        "specs": specs,
        "window": args.window,
    }
    manifest_out = jobs_root / "jobs_manifest.json"
    if state.can_resume_stage("prepare_jobs", params, [manifest_out], force=args.force):
        print("[prepare-jobs] resumable checkpoint hit — skipping (use --force to rerun).")
        return

    state.start_stage("prepare_jobs", params)
    try:
        resolved_specs = []
        needed_frames = set()
        for sp in specs:
            t_idx = int(sp["frame_idx"])
            tier = str(sp["tier"]).lower()
            if tier not in ("tier1", "tier2"):
                raise ValueError(f"Invalid job tier '{tier}' for frame #{t_idx}")
            p_auto, n_auto = find_same_shot_bookends(frames, t_idx, flagged=flagged, window=args.window)
            p_idx = int(sp.get("prev_idx", p_auto))
            n_idx = int(sp.get("next_idx", n_auto))
            if frames[p_idx]["shot_id"] != frames[t_idx]["shot_id"] or frames[n_idx]["shot_id"] != frames[t_idx]["shot_id"]:
                raise ValueError(f"Cross-cut bookend rejected for frame #{t_idx}: prev={p_idx}, next={n_idx}")
            c_idx = sp.get("clean_ref_idx")
            if c_idx is not None:
                c_idx = int(c_idx)
                needed_frames.add(c_idx)
            needed_frames.update([p_idx, t_idx, n_idx])
            resolved_specs.append({**sp, "frame_idx": t_idx, "tier": tier, "prev_idx": p_idx, "next_idx": n_idx, "clean_ref_idx": c_idx})

        fmap = extract_frames_single_pass(video, needed_frames)

        job_records = []
        route_counts: Dict[str, int] = {}
        for sp in resolved_specs:
            t_idx, p_idx, n_idx = sp["frame_idx"], sp["prev_idx"], sp["next_idx"]
            tier = sp["tier"]
            callout_boxes = sp.get("callout_boxes") or []
            if isinstance(callout_boxes, str):
                callout_boxes = parse_labeled_boxes(callout_boxes)

            if tier == "tier1":
                route = route_tier1(by_idx[t_idx], debris=bool(sp.get("debris", False)), override=sp.get("route"))
            else:
                route = route_tier2(callout_boxes=callout_boxes, override=sp.get("route"))
            route_counts[route] = route_counts.get(route, 0) + 1

            jdir = jobs_root / f"{tier}_f{t_idx:05d}"
            jdir.mkdir(parents=True, exist_ok=True)
            p_fr, t_fr, n_fr = fmap[p_idx], fmap[t_idx], fmap[n_idx]

            p_path = jdir / "prev_sharp.png"
            t_path = jdir / "target.png"
            n_path = jdir / "next_sharp.png"
            mm_path = jdir / "motion_mask.png"
            ov_path = jdir / "motion_overlay.png"
            cv2.imwrite(str(p_path), p_fr)
            cv2.imwrite(str(t_path), t_fr)
            cv2.imwrite(str(n_path), n_fr)

            mm = build_motion_mask(t_fr, p_fr, n_fr)
            cv2.imwrite(str(mm_path), mm)
            red = np.zeros_like(t_fr)
            red[:, :, 2] = 255
            ov = (t_fr * (1.0 - (mm[:, :, None] / 255.0) * 0.45) + red * ((mm[:, :, None] / 255.0) * 0.45)).astype(np.uint8)
            cv2.imwrite(str(ov_path), ov)

            callout_path = None
            clean_ref_path = None
            if route == "AN-3":
                if not callout_boxes:
                    raise ValueError(f"AN-3 route for frame #{t_idx} requires callout_boxes.")
                callout_img = _draw_defect_callout(t_fr, callout_boxes)
                callout_path = jdir / "defect_callout.png"
                cv2.imwrite(str(callout_path), callout_img)
                if sp.get("clean_ref_path"):
                    clean_ref_path = Path(sp["clean_ref_path"]).resolve()
                elif sp["clean_ref_idx"] is not None:
                    clean_ref_path = jdir / "clean_ref.png"
                    cv2.imwrite(str(clean_ref_path), fmap[sp["clean_ref_idx"]])
                else:
                    # Auto-pick sharper bookend as clean reference
                    ref_choice = p_idx if by_idx[p_idx]["hf_ratio"] >= by_idx[n_idx]["hf_ratio"] else n_idx
                    clean_ref_path = jdir / "clean_ref.png"
                    cv2.imwrite(str(clean_ref_path), fmap[ref_choice])
                inputs_order = [str(t_path), str(callout_path), str(clean_ref_path)]
                img_names = [t_path.name, callout_path.name, clean_ref_path.name]
            else:
                inputs_order = [str(p_path), str(t_path), str(n_path)]
                img_names = [p_path.name, t_path.name, n_path.name]

            prompt_text = render_prompt(
                route=route,
                image_names=img_names,
                canonical_notes=str(sp.get("canonical_notes", "")),
                defect_notes=str(sp.get("defect_notes", "")),
                callout_boxes=callout_boxes,
            )
            prompt_path = jdir / "prompt.txt"
            prompt_path.write_text(prompt_text, encoding="utf-8")

            rec = {
                "job_key": f"{tier}:{t_idx}",
                "tier": tier,
                "mode": "blur" if tier == "tier1" else "anatomy",
                "route": route,
                "frame_idx": t_idx,
                "shot_id": int(by_idx[t_idx]["shot_id"]),
                "prev_idx": p_idx,
                "next_idx": n_idx,
                "job_dir": str(jdir),
                "inputs_order": inputs_order,
                "target_path": str(t_path),
                "motion_mask_path": str(mm_path),
                "motion_overlay_path": str(ov_path),
                "defect_callout_path": str(callout_path) if callout_path else None,
                "clean_ref_path": str(clean_ref_path) if clean_ref_path else None,
                "prompt_path": str(prompt_path),
                "callout_boxes": callout_boxes,
                "roi_box": sp.get("roi_box"),
                "protect_boxes": sp.get("protect_boxes") or [],
            }
            atomic_write_json(jdir / "job_meta.json", rec)
            job_records.append(rec)
            state.set_job(rec["job_key"], {"status": "prepared", "route": route, "job_dir": str(jdir)})

        payload = {"video": video, "num_jobs": len(job_records), "route_counts": route_counts, "jobs": job_records}
        atomic_write_json(manifest_out, payload)
        state.complete_stage("prepare_jobs", {"jobs_manifest": str(manifest_out)}, {"num_jobs": len(job_records), "route_counts": route_counts})
        print(json.dumps({"num_jobs": len(job_records), "route_counts": route_counts, "manifest": str(manifest_out)}, indent=2))
    except Exception as exc:
        state.fail_stage("prepare_jobs", str(exc))
        raise


# ---------------------------------------------------------------------------
# Subcommand 3: postprocess
# ---------------------------------------------------------------------------
def _postprocess_one_worker(task: Dict[str, Any]) -> Tuple[int, str, Dict[str, Any]]:
    """Top-level picklable worker for multi-core Phase-A2 postprocessing."""
    cv2.setNumThreads(1)
    res = postprocess_frame(
        raw_path=task["raw_path"],
        target_path=task["target_path"],
        out_dir=task["out_dir"],
        mode=task["mode"],
        motion_mask_path=task["mm_path"],
        defect_boxes=task["defect_boxes"],
        roi_box=task["roi_box"],
        protect_boxes=task["protect_boxes"],
        thresholds=task["thresholds"],
        prev_path=task.get("prev_path"),
        next_path=task.get("next_path"),
        label=task.get("label", ""),
        strength_l=float(task.get("strength_l", 0.80)),
        strength_c=float(task.get("strength_c", 0.92)),
        protect_subtitles=bool(task.get("protect_subtitles", False)),
    )
    res["frame_idx"] = task["fidx"]
    res["tier"] = task["tier"]
    res["item_sig"] = task["item_sig"]
    atomic_write_json(Path(task["m_path"]), res)
    return int(task["pos"]), str(task["tag_name"]), res


def cmd_postprocess(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    pp_root = run_dir / "postprocess"
    pp_root.mkdir(parents=True, exist_ok=True)
    state = PipelineState(run_dir)

    items: List[Dict[str, Any]] = []
    if args.batch:
        bdata = read_json(args.batch)
        items = bdata["items"] if isinstance(bdata, dict) else bdata
    else:
        if not (args.raw and args.mode and (args.target or args.job_dir)):
            raise ValueError("Provide --batch OR (--raw, --mode, and --target/--job-dir).")
        items = [{
            "frame_idx": args.frame_idx,
            "mode": args.mode,
            "raw_path": args.raw,
            "target_path": args.target,
            "job_dir": args.job_dir,
            "motion_mask_path": args.motion_mask,
            "defect_boxes": [list(b) for b in parse_boxes(args.defect_boxes)],
            "roi_box": list(parse_box(args.roi_box)) if args.roi_box else None,
            "protect_boxes": [list(b) for b in parse_boxes(args.protect_boxes)],
        }]

    thresholds = {
        "min_ssim_blur": args.min_ssim_blur,
        "max_mad_blur": args.max_mad_blur,
        "min_ssim_anatomy": args.min_ssim_anatomy,
        "max_mad_anatomy": args.max_mad_anatomy,
    }
    requested_workers = int(getattr(args, "workers", 0) or 0)
    state.start_stage("postprocess", {"batch": str(Path(args.batch).resolve()) if args.batch else None, "num_items": len(items), "thresholds": thresholds, "workers": requested_workers})
    try:
        t0_pp = time.monotonic()
        ordered_results: List[Optional[Dict[str, Any]]] = [None] * len(items)
        tasks: List[Dict[str, Any]] = []
        skipped = 0
        for pos, item in enumerate(items):
            mode = str(item["mode"])
            fidx = item.get("frame_idx")
            tier = "tier1" if mode == "blur" else "tier2"
            jmeta = None
            if item.get("job_dir") and (Path(item["job_dir"]) / "job_meta.json").exists():
                jmeta = read_json(Path(item["job_dir"]) / "job_meta.json")
                if fidx is None:
                    fidx = jmeta["frame_idx"]

            target_path = item.get("target_path") or (jmeta["target_path"] if jmeta else None)
            mm_path = item.get("motion_mask_path") or (jmeta["motion_mask_path"] if jmeta else None)
            prev_path = item.get("prev_path")
            next_path = item.get("next_path")
            if jmeta and jmeta.get("inputs_order") and len(jmeta["inputs_order"]) == 3 and jmeta.get("route") != "AN-3":
                prev_path = prev_path or jmeta["inputs_order"][0]
                next_path = next_path or jmeta["inputs_order"][2]
            raw_path = item["raw_path"]
            defect_boxes = item.get("defect_boxes")
            if defect_boxes is None and jmeta and jmeta.get("callout_boxes"):
                defect_boxes = [cb["box"] for cb in jmeta["callout_boxes"]]
            roi_box = item.get("roi_box") if item.get("roi_box") is not None else (jmeta.get("roi_box") if jmeta else None)
            protect_boxes = item.get("protect_boxes") if item.get("protect_boxes") is not None else (jmeta.get("protect_boxes") if jmeta else [])
            label = str(item.get("label") or (jmeta.get("label") if jmeta else "") or "")
            eff_sl = float(args.strength_l if args.strength_l is not None else item.get("strength_l", 0.80))
            eff_sc = float(args.strength_c if args.strength_c is not None else item.get("strength_c", 0.92))
            eff_prot_sub = bool(args.protect_subtitles or item.get("protect_subtitles", False))

            tag_name = str(item.get("tag_name") or (f"{tier}_f{int(fidx):05d}" if fidx is not None else f"{tier}_{Path(raw_path).stem}"))
            out_dir = Path(item.get("out_dir") or (pp_root / tag_name))
            m_path = out_dir / "metrics.json"
            comp_path = out_dir / "composited.png"

            item_sig = {
                "raw": str(Path(raw_path).resolve()),
                "raw_mtime": Path(raw_path).stat().st_mtime_ns,
                "target": str(Path(target_path).resolve()),
                "mode": mode,
                "label": label,
                "strength_l": eff_sl,
                "strength_c": eff_sc,
                "protect_subtitles": eff_prot_sub,
                "defect_boxes": defect_boxes,
                "roi_box": roi_box,
                "protect_boxes": protect_boxes,
                "thresholds": thresholds,
            }
            if not args.force and m_path.exists() and comp_path.exists():
                old = read_json(m_path)
                if old.get("item_sig") == item_sig:
                    ordered_results[pos] = old
                    skipped += 1
                    print(f"[postprocess] skipped cached {tag_name} (gate={old['gate']})")
                    continue

            tasks.append({
                "pos": pos,
                "tag_name": tag_name,
                "fidx": int(fidx) if fidx is not None else None,
                "tier": tier,
                "mode": mode,
                "raw_path": raw_path,
                "target_path": target_path,
                "mm_path": mm_path,
                "prev_path": prev_path,
                "next_path": next_path,
                "label": label,
                "strength_l": eff_sl,
                "strength_c": eff_sc,
                "protect_subtitles": eff_prot_sub,
                "defect_boxes": defect_boxes or [],
                "roi_box": roi_box,
                "protect_boxes": protect_boxes or [],
                "thresholds": thresholds,
                "out_dir": str(out_dir),
                "m_path": str(m_path),
                "item_sig": item_sig,
            })

        n_workers = requested_workers if requested_workers > 0 else min(max(1, os.cpu_count() or 4), max(1, len(tasks)))
        n_workers = max(1, min(n_workers, max(1, len(tasks))))
        if tasks:
            if n_workers > 1 and len(tasks) > 1:
                print(f"[postprocess] parallel dispatch: {len(tasks)} frame(s) across {n_workers} worker processes")
                mp_ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
                    futs = [pool.submit(_postprocess_one_worker, t) for t in tasks]
                    for fut in as_completed(futs):
                        pos, tag_name, res = fut.result()
                        ordered_results[pos] = res
                        fidx = res.get("frame_idx")
                        if fidx is not None:
                            state.set_job(f"{res['tier']}:{int(fidx)}", {
                                "status": f"postprocessed_{res['gate'].lower()}",
                                "gate": res["gate"],
                                "composited": res["outputs"]["composited"],
                                "final_static_ssim": res["final_static_ssim"],
                                "final_static_mad": res["final_static_mad"],
                            })
                        print(f"[postprocess] {tag_name}: gate={res['gate']} align={res['align_method']}({res['alignment_shift_px']:.2f}px) ssim={res['raw_static_ssim']:.4f}->{res['final_static_ssim']:.4f} mad={res['final_static_mad']:.2f}")
            else:
                for t in tasks:
                    pos, tag_name, res = _postprocess_one_worker(t)
                    ordered_results[pos] = res
                    fidx = res.get("frame_idx")
                    if fidx is not None:
                        state.set_job(f"{res['tier']}:{int(fidx)}", {
                            "status": f"postprocessed_{res['gate'].lower()}",
                            "gate": res["gate"],
                            "composited": res["outputs"]["composited"],
                            "final_static_ssim": res["final_static_ssim"],
                            "final_static_mad": res["final_static_mad"],
                        })
                    print(f"[postprocess] {tag_name}: gate={res['gate']} align={res['align_method']}({res['alignment_shift_px']:.2f}px) ssim={res['raw_static_ssim']:.4f}->{res['final_static_ssim']:.4f} mad={res['final_static_mad']:.2f}")

        results = [r for r in ordered_results if r is not None]
        pp_wall_s = round(time.monotonic() - t0_pp, 3)

        qa_board = build_postprocess_qa_board(results, pp_root / "postprocess_qa_2x_board.jpg")
        tier1_pass = {r["frame_idx"]: r["outputs"]["composited"] for r in results if r["tier"] == "tier1" and r["frame_idx"] is not None and r["gate"] != "FAIL"}
        tier2_pass = {r["frame_idx"]: r["outputs"]["composited"] for r in results if r["tier"] == "tier2" and r["frame_idx"] is not None and r["gate"] != "FAIL"}
        gate_counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for r in results:
            gate_counts[r["gate"]] = gate_counts.get(r["gate"], 0) + 1

        manifest_out = pp_root / "postprocess_manifest.json"
        atomic_write_json(manifest_out, {
            "num_items": len(results),
            "skipped_cached": skipped,
            "workers_used": n_workers,
            "wall_time_s": pp_wall_s,
            "gate_counts": gate_counts,
            "qa_board": qa_board,
            "tier1_frames": {str(k): v for k, v in sorted(tier1_pass.items())},
            "tier2_frames": {str(k): v for k, v in sorted(tier2_pass.items())},
            "results": results,
        })
        outputs = {"manifest": str(manifest_out)}
        if qa_board:
            outputs["qa_board"] = qa_board
        summary = {"num_items": len(results), "skipped_cached": skipped, "workers_used": n_workers, "wall_time_s": pp_wall_s, "gate_counts": gate_counts}
        state.complete_stage("postprocess", outputs, summary)
        print(json.dumps(summary, indent=2))
        if gate_counts["FAIL"] > 0 and args.strict_gate:
            raise RuntimeError(f"Postprocess QA gate failed on {gate_counts['FAIL']} frame(s).")
    except Exception as exc:
        state.fail_stage("postprocess", str(exc))
        raise


# ---------------------------------------------------------------------------
# Subcommand 4: splice
# ---------------------------------------------------------------------------
def cmd_splice(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    sp_dir = run_dir / "splice"
    sp_dir.mkdir(parents=True, exist_ok=True)
    video = str(Path(args.video).resolve())
    probe = probe_video(video, count_packets=True)
    state = PipelineState(run_dir, source_video=video)

    t0_path = Path(args.tier0_report).resolve() if args.tier0_report else (run_dir / "profile" / "tier0_report.json")
    tier0_map = None
    if t0_path.exists():
        tier0_map = [int(x) for x in read_json(t0_path)["frame_map"]]

    tier05_map: Dict[int, str] = {}
    tier1_map: Dict[int, str] = {}
    tier2_map: Dict[int, str] = {}
    if args.from_soft_focus:
        sf_m = read_json(args.from_soft_focus)
        for k, v in sf_m.get("frames", {}).items():
            tier05_map[int(k)] = str(Path(v).resolve())
    elif not getattr(args, "no_soft_focus", False):
        auto_sf = run_dir / "soft_focus" / "refined" / "soft_focus_refine_manifest.json"
        if auto_sf.exists():
            sf_m = read_json(auto_sf)
            for k, v in sf_m.get("frames", {}).items():
                tier05_map[int(k)] = str(Path(v).resolve())
            print(f"[splice] auto-loaded Tier-0.5 manifest ({len(tier05_map)} frames): {auto_sf}")
    if args.tier05_json:
        for k, v in read_json(args.tier05_json).items():
            tier05_map[int(k)] = str(Path(v).resolve())
    tier05_map.update(_load_frame_override_arg(args.tier05))
    if args.from_postprocess:
        pp_m = read_json(args.from_postprocess)
        for k, v in pp_m.get("tier1_frames", {}).items():
            tier1_map[int(k)] = str(Path(v).resolve())
        for k, v in pp_m.get("tier2_frames", {}).items():
            tier2_map[int(k)] = str(Path(v).resolve())
    if args.tier1_json:
        for k, v in read_json(args.tier1_json).items():
            tier1_map[int(k)] = str(Path(v).resolve())
    if args.tier2_json:
        for k, v in read_json(args.tier2_json).items():
            tier2_map[int(k)] = str(Path(v).resolve())
    tier1_map.update(_load_frame_override_arg(args.tier1))
    tier2_map.update(_load_frame_override_arg(args.tier2))

    # Determine frame count strictly from ffprobe (fallback to tier0_map length)
    num_frames = probe["nb_frames"] or (len(tier0_map) if tier0_map else 0)
    if num_frames <= 0:
        raise RuntimeError("Could not determine video frame count via ffprobe.")
    if tier0_map is not None and len(tier0_map) != num_frames:
        raise ValueError(f"tier0_map length ({len(tier0_map)}) != source video frame count ({num_frames})")

    out_mp4 = Path(args.output).resolve() if args.output else (sp_dir / "master_refined.mp4")
    manifest_out = sp_dir / "splice_manifest.json"
    temporal_qa_out = sp_dir / "temporal_qa_report.json"
    leak_audit_out = sp_dir / "cross_cut_leak_audit.json"

    shot_ids: Optional[List[int]] = None
    for cand in [
        Path(args.metrics).resolve() if args.metrics else None,
        run_dir / "profile" / "metrics.json",
        run_dir / "profile" / "triage_plan.json",
    ]:
        if cand is not None and cand.exists():
            cdata = read_json(cand)
            cframes = cdata.get("frames") if isinstance(cdata, dict) else None
            if isinstance(cframes, list) and len(cframes) == num_frames and "shot_id" in cframes[0]:
                shot_ids = [int(f["shot_id"]) for f in cframes]
                break

    quarantined_keys = set(_parse_idx_csv(args.quarantine_frames))
    leak_audit = None
    if args.auto_quarantine_leaks and (tier1_map or tier2_map):
        if shot_ids is None:
            raise ValueError("--auto-quarantine-leaks requires per-frame shot_ids via --metrics or <run_dir>/profile/metrics.json.")
        combined_ai: Dict[int, str] = {**tier1_map, **tier2_map}
        leak_audit = scan_cross_cut_leaks(
            orig_source=video,
            ai_frame_paths=combined_ai,
            shot_ids=shot_ids,
            mad_vs_target_th=args.leak_mad_th,
            mad_ratio_th=args.leak_ratio_th,
        )
        atomic_write_json(leak_audit_out, leak_audit)
        quarantined_keys.update(leak_audit["suspect_frames"])
        print(f"[splice] cross-cut leak audit: scanned={leak_audit['scanned_count']} suspects={leak_audit['suspect_frames']}")
    removed_quarantine: List[int] = []
    if quarantined_keys:
        [tier1_map, tier2_map], removed_quarantine = quarantine_frame_maps(sorted(quarantined_keys), tier1_map, tier2_map)
        print(f"[splice] quarantined AI keys at splice time (files untouched): {removed_quarantine}")

    plan, plan_summary = resolve_splice_plan(
        num_frames,
        tier0_map,
        tier1_map,
        tier2_map,
        shot_ids=shot_ids,
        max_fallback_dist=args.max_fallback_dist,
        max_hold=args.max_hold,
        tier05_map=tier05_map,
    )

    audio_source = str(Path(args.audio_source).resolve()) if args.audio_source else ""
    params = {
        "video": video,
        "output": str(out_mp4),
        "crf": args.crf,
        "preset": args.preset,
        "keep_audio": not args.no_audio,
        "audio_source": audio_source or None,
        "allow_audio_trim": bool(args.allow_audio_trim),
        "aac_bitrate": args.aac_bitrate,
        "max_fallback_dist": args.max_fallback_dist,
        "max_hold": args.max_hold,
        "quarantine_frames": sorted(quarantined_keys),
        "auto_quarantine_leaks": bool(args.auto_quarantine_leaks),
        "skip_temporal_qa": bool(args.skip_temporal_qa),
        "tier0_report": str(t0_path) if t0_path.exists() else None,
        "tier05_map": {str(k): v for k, v in sorted(tier05_map.items())},
        "tier1_map": {str(k): v for k, v in sorted(tier1_map.items())},
        "tier2_map": {str(k): v for k, v in sorted(tier2_map.items())},
    }
    if state.can_resume_stage("splice", params, [out_mp4, manifest_out], force=args.force):
        print("[splice] resumable checkpoint hit — skipping (use --force to rerun).")
        return

    state.start_stage("splice", params)
    try:
        # Compute which decoded original frames are actually needed & their last output index
        last_needed_orig: Dict[int, int] = {}
        png_cache: Dict[str, np.ndarray] = {}
        last_needed_png: Dict[str, int] = {}
        for entry in plan:
            oi = entry["out_idx"]
            if entry["png"] is not None:
                p = entry["png"]
                last_needed_png[p] = max(oi, last_needed_png.get(p, -1))
            else:
                si = entry["src_idx"]
                last_needed_orig[si] = max(oi, last_needed_orig.get(si, -1))

        w, h = probe["width"], probe["height"]
        use_external_audio = (not args.no_audio) and bool(audio_source)
        with_embedded_audio = (not args.no_audio) and (not use_external_audio) and probe["has_audio"]
        with_audio = use_external_audio or with_embedded_audio
        encode_target = out_mp4.with_suffix(".silent_tmp.mp4") if use_external_audio else out_mp4
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", probe["r_frame_rate"], "-i", "-",
        ]
        if with_embedded_audio:
            cmd += ["-i", video, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"]
        cmd += [
            "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf),
            "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart", str(encode_target),
        ]

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None

        cap = cv2.VideoCapture(video)
        buf_orig: Dict[int, np.ndarray] = {}
        read_idx = 0
        t0 = time.time()
        max_orig_to_read = max(last_needed_orig.keys()) if last_needed_orig else -1

        for oi, entry in enumerate(plan):
            if entry["png"] is not None:
                p = entry["png"]
                if p not in png_cache:
                    im = cv2.imread(p)
                    if im is None:
                        raise FileNotFoundError(f"Failed to read refined frame PNG: {p}")
                    if im.shape[:2] != (h, w):
                        print(f"[splice] WARN: resizing {p} from {im.shape[1]}x{im.shape[0]} to {w}x{h}")
                        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LANCZOS4)
                    png_cache[p] = im
                frame_out = png_cache[p]
                if last_needed_png[p] <= oi:
                    del png_cache[p]
            else:
                si = entry["src_idx"]
                while read_idx <= si and read_idx <= max_orig_to_read:
                    ok, fr = cap.read()
                    if not ok:
                        raise RuntimeError(f"Unexpected EOF decoding source frame #{read_idx}")
                    if read_idx in last_needed_orig:
                        buf_orig[read_idx] = fr
                    read_idx += 1
                frame_out = buf_orig[si]

            proc.stdin.write(frame_out.tobytes())

            # Evict decoded originals no longer referenced
            for k in [k for k in buf_orig if last_needed_orig[k] <= oi]:
                del buf_orig[k]

            if (oi + 1) % 500 == 0 or oi == num_frames - 1:
                elapsed = max(1e-3, time.time() - t0)
                print(f"[splice] encoded {oi + 1}/{num_frames} frames ({(oi + 1) / elapsed:.1f} fps)")

        cap.release()
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore")
        if proc.wait() != 0:
            if use_external_audio and encode_target.exists():
                encode_target.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg splice failed:\n{err[-1000:]}")

        audio_mux_report = None
        if use_external_audio:
            try:
                audio_mux_report = remux_external_audio(
                    video_path=encode_target,
                    audio_source=audio_source,
                    out_path=out_mp4,
                    allow_audio_trim=bool(args.allow_audio_trim),
                    aac_bitrate=args.aac_bitrate,
                )
            finally:
                encode_target.unlink(missing_ok=True)
            print(
                f"[splice] external audio remuxed ({audio_mux_report['audio_mode']}): "
                f"av_diff={audio_mux_report['av_duration_diff_sec']:.6f}s"
            )

        parity = verify_video_parity(probe, out_mp4, expect_frames=num_frames, expect_audio=with_audio)
        if not parity["ok"]:
            raise RuntimeError(f"ffprobe parity check FAILED: {json.dumps(parity, ensure_ascii=False)}")

        temporal_qa = None
        if not args.skip_temporal_qa:
            temporal_qa = audit_temporal_integrity(
                orig_video=video,
                final_video=out_mp4,
                splice_plan=plan,
                shot_ids=shot_ids,
                max_fallback_dist=args.max_fallback_dist,
                max_hold=args.max_hold,
                out_json=temporal_qa_out,
            )
            if not temporal_qa["ok"]:
                raise RuntimeError(
                    f"TEMPORAL QA GATE FAILED (delivery blocked): {'; '.join(temporal_qa['failures'])}"
                )

        atomic_write_json(manifest_out, {
            "source_video": video,
            "output_video": str(out_mp4),
            "audio_remuxed": with_audio,
            "audio_mux_report": audio_mux_report,
            "quarantined_keys": sorted(quarantined_keys),
            "quarantined_removed_from_maps": removed_quarantine,
            "cross_cut_leak_audit": {
                "scanned_count": leak_audit["scanned_count"],
                "suspect_count": leak_audit["suspect_count"],
                "suspect_frames": leak_audit["suspect_frames"],
                "report_path": str(leak_audit_out),
            } if leak_audit is not None else None,
            "summary": plan_summary,
            "parity": parity,
            "temporal_qa": {
                "ok": temporal_qa["ok"],
                "introduced_freeze_count": temporal_qa["freeze_scan"]["introduced_freeze_count"],
                "report_path": str(temporal_qa_out),
            } if temporal_qa is not None else None,
            "plan": plan,
        })
        state.complete_stage("splice", {"output_video": str(out_mp4), "splice_manifest": str(manifest_out)}, {
            "counts": plan_summary["counts"],
            "inherited_count": plan_summary["inherited_count"],
            "temporal_guard": plan_summary["temporal_guard"],
            "temporal_qa_ok": temporal_qa["ok"] if temporal_qa is not None else None,
            "parity_ok": parity["ok"],
            "output_frames": parity["output_probe"]["nb_frames"],
            "output_duration": parity["output_probe"]["duration"],
        })
        print(json.dumps({
            "output_video": str(out_mp4),
            "counts": plan_summary["counts"],
            "inherited_count": plan_summary["inherited_count"],
            "max_abs_offset": plan_summary["temporal_guard"]["max_abs_offset"],
            "mono_violations": plan_summary["temporal_guard"]["mono_violations"],
            "max_syn_run": plan_summary["temporal_guard"]["max_syn_run"],
            "temporal_qa_ok": temporal_qa["ok"] if temporal_qa is not None else None,
            "parity_ok": parity["ok"],
        }, indent=2))
    except Exception as exc:
        state.fail_stage("splice", str(exc))
        raise


# ---------------------------------------------------------------------------
# Subcommand 5: upscale
# ---------------------------------------------------------------------------
def cmd_upscale(args: argparse.Namespace) -> None:
    if not shutil.which("mpv"):
        raise RuntimeError("mpv is required for GPU Anime4K rendering. Install via: brew install mpv")
    run_dir = Path(args.run_dir).resolve()
    up_dir = run_dir / "upscale"
    up_dir.mkdir(parents=True, exist_ok=True)
    in_path = Path(args.input).resolve()
    src_probe = probe_video(in_path, count_packets=True)
    state = PipelineState(run_dir)

    out_mp4 = Path(args.output).resolve() if args.output else (up_dir / f"{in_path.stem}_anime4k_{args.mode}_{args.target_height}p.mp4")
    cmp_img = Path(args.compare_img).resolve() if args.compare_img else (up_dir / "anime4k_1080p_vs_4k_zoom.jpg")
    report_out = up_dir / "upscale_report.json"

    params = {
        "input": str(in_path),
        "output": str(out_mp4),
        "mode": args.mode,
        "target_height": args.target_height,
        "codec": args.codec,
        "bitrate": args.bitrate,
        "crf": args.crf,
        "start_sec": args.start_sec,
        "duration": args.duration,
        "sample_frames": _parse_idx_csv(args.sample_frames),
    }
    if state.can_resume_stage("upscale", params, [out_mp4, report_out], force=args.force):
        print("[upscale] resumable checkpoint hit — skipping (use --force to rerun).")
        return

    state.start_stage("upscale", params)
    try:
        shader_dir = ensure_anime4k_shaders()
        shader_chain = ":".join(str(shader_dir / s) for s in ANIME4K_PRESETS[args.mode])

        # Optional clip extraction (frame-accurate) for fast QA/smoke preview
        effective_input = in_path
        effective_probe = src_probe
        if args.start_sec is not None or args.duration is not None:
            clip_path = up_dir / "upscale_input_clip.mp4"
            ccmd = ["ffmpeg", "-y"]
            if args.start_sec is not None:
                ccmd += ["-ss", str(args.start_sec)]
            ccmd += ["-i", str(in_path)]
            if args.duration is not None:
                ccmd += ["-t", str(args.duration)]
            ccmd += [
                "-c:v", "libx264", "-preset", "fast", "-crf", "14",
                "-pix_fmt", "yuv420p",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                "-movflags", "+faststart",
            ]
            if src_probe["has_audio"]:
                ccmd += ["-c:a", "aac", "-b:a", "192k"]
            else:
                ccmd += ["-an"]
            ccmd += [str(clip_path)]
            subprocess.run(ccmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            effective_input = clip_path
            effective_probe = probe_video(clip_path, count_packets=True)

        target_h = int(args.target_height)
        target_w = int(round(effective_probe["width"] * (target_h / effective_probe["height"]) / 2.0)) * 2
        print(f"[upscale] Anime4K Mode {args.mode}: {effective_probe['width']}x{effective_probe['height']} -> {target_w}x{target_h} | codec={args.codec}")

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "mpv", str(effective_input),
            "--no-config",
            f"--vf=gpu=w={target_w}:h={target_h}:api=vulkan,format=yuv420p",
            f"--glsl-shaders={shader_chain}",
            "--of=mp4", "--ofopts=movflags=+faststart",
            f"--o={out_mp4}",
        ]
        if not effective_probe["has_audio"]:
            cmd.append("--no-audio")
        else:
            cmd += ["--oac=aac", "--oacopts=b=192k"]
        if args.codec == "h264_vt":
            cmd += ["--ovc=h264_videotoolbox", f"--ovcopts=b={args.bitrate},profile=high,color_primaries=bt709,color_trc=bt709,colorspace=bt709"]
        elif args.codec == "hevc_vt":
            cmd += ["--ovc=hevc_videotoolbox", f"--ovcopts=b={args.bitrate},tag=hvc1,color_primaries=bt709,color_trc=bt709,colorspace=bt709"]
        else:
            cmd += ["--ovc=libx264", f"--ovcopts=crf={args.crf},preset=fast,color_primaries=bt709,color_trc=bt709,colorspace=bt709"]

        t0 = time.time()
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"mpv Anime4K render failed (exit {res.returncode})")
        elapsed = round(time.time() - t0, 2)

        parity = verify_video_parity(
            effective_probe, out_mp4,
            expect_width=target_w, expect_height=target_h,
            expect_frames=effective_probe["nb_frames"],
            expect_audio=effective_probe["has_audio"],
            dur_tol_sec=0.12,
        )

        metrics_frames = None
        if args.metrics and Path(args.metrics).exists():
            metrics_frames = read_json(args.metrics).get("frames")
        elif effective_input == in_path and (run_dir / "profile" / "metrics.json").exists():
            metrics_frames = read_json(run_dir / "profile" / "metrics.json").get("frames")

        saved_cmp = build_anime4k_compare_sheet(
            effective_input, out_mp4, cmp_img,
            sample_indices=_parse_idx_csv(args.sample_frames) or None,
            metrics_frames=metrics_frames,
            mode_label=args.mode,
        )
        atomic_write_json(report_out, {
            "mode": args.mode,
            "codec": args.codec,
            "render_sec": elapsed,
            "effective_input": str(effective_input),
            "output_video": str(out_mp4),
            "compare_img": saved_cmp,
            "parity": parity,
        })
        outputs = {"output_video": str(out_mp4), "upscale_report": str(report_out)}
        if saved_cmp:
            outputs["compare_img"] = saved_cmp
        summary = {"mode": args.mode, "resolution": f"{target_w}x{target_h}", "render_sec": elapsed, "parity_ok": parity["ok"]}
        state.complete_stage("upscale", outputs, summary)
        print(json.dumps(summary, indent=2))
    except Exception as exc:
        state.fail_stage("upscale", str(exc))
        raise


# ---------------------------------------------------------------------------
# Subcommand 6: compare
# ---------------------------------------------------------------------------
def cmd_compare(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    cmp_dir = run_dir / "compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    orig_video = str(Path(args.orig).resolve())
    final_video = str(Path(args.final).resolve())
    manifest_path = Path(args.splice_manifest).resolve() if args.splice_manifest else (run_dir / "splice" / "splice_manifest.json")
    s_data = read_json(manifest_path)
    plan = s_data["plan"]
    probe = probe_video(orig_video, count_packets=False)
    state = PipelineState(run_dir)

    out_mp4 = Path(args.output).resolve() if args.output else (cmp_dir / "comparison_showcase.mp4")
    preview_jpg = cmp_dir / "compare_keyframes_preview.jpg"
    report_out = cmp_dir / "compare_report.json"

    focus = _parse_idx_csv(args.frames)
    params = {
        "orig": orig_video,
        "final": final_video,
        "splice_manifest": str(manifest_path),
        "output": str(out_mp4),
        "focus_frames": focus,
        "radius": args.radius,
        "loops_1x": args.loops_1x,
        "loops_slow": args.loops_slow,
        "slow_factor": args.slow_factor,
    }
    if state.can_resume_stage("compare", params, [out_mp4, report_out], force=args.force):
        print("[compare] resumable checkpoint hit — skipping (use --force to rerun).")
        return

    state.start_stage("compare", params)
    try:
        res = build_comparison_video(
            orig_video=orig_video,
            final_video=final_video,
            splice_plan=plan,
            out_mp4=out_mp4,
            preview_jpg=preview_jpg,
            fps_str=probe["r_frame_rate"],
            fps_float=probe["fps"],
            focus_frames=focus or None,
            radius=args.radius,
            loops_1x=args.loops_1x,
            loops_slow=args.loops_slow,
            slow_factor=args.slow_factor,
        )
        out_probe = probe_video(out_mp4, count_packets=True)
        res["output_probe"] = out_probe
        atomic_write_json(report_out, res)
        outputs = {"video": res["video"], "report": str(report_out)}
        if res.get("preview_jpg"):
            outputs["preview_jpg"] = res["preview_jpg"]
        summary = {"events": len(res["events"]), "output_frames": res["output_frames"], "duration_sec": res["duration_sec"]}
        state.complete_stage("compare", outputs, summary)
        print(json.dumps(summary, indent=2))
    except Exception as exc:
        state.fail_stage("compare", str(exc))
        raise


def cmd_soft_focus_detect(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    sf_dir = run_dir / "soft_focus"
    sf_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json).resolve() if args.out_json else (sf_dir / "soft_focus_report.json")
    tl_img = Path(args.timeline_img).resolve() if args.timeline_img else (sf_dir / "soft_focus_timeline.jpg")

    shot_ids_override = None
    if args.metrics:
        mdata = read_json(args.metrics)
        flist = mdata.get("frames") if isinstance(mdata, dict) else None
        if isinstance(flist, list) and flist and "shot_id" in flist[0]:
            shot_ids_override = [int(f["shot_id"]) for f in flist]

    if args.frames_dir:
        rep = analyze_frames_dir_soft_focus(
            args.frames_dir, fps=args.fps, workers=args.workers,
            top_crop_frac=args.top_crop_frac, sub_band_frac=args.sub_band_frac,
            shot_ids_override=shot_ids_override,
        )
    elif args.video:
        rep = analyze_video_soft_focus(
            args.video,
            top_crop_frac=args.top_crop_frac, sub_band_frac=args.sub_band_frac,
            shot_ids_override=shot_ids_override,
        )
    else:
        raise ValueError("Provide either --video or --frames-dir.")

    atomic_write_json(out_json, rep)
    render_soft_focus_timeline(rep, tl_img)
    print(json.dumps({
        "summary": rep["summary"],
        "out_json": str(out_json),
        "timeline_img": str(tl_img),
    }, indent=2, ensure_ascii=False))


def cmd_soft_focus_refine(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    sf_out = Path(args.out_dir).resolve() if args.out_dir else (run_dir / "soft_focus" / "refined")
    rep_path = Path(args.soft_focus_report).resolve() if args.soft_focus_report else (run_dir / "profile" / "soft_focus_report.json")
    if not rep_path.exists():
        alt = run_dir / "soft_focus" / "soft_focus_report.json"
        if alt.exists():
            rep_path = alt
    if not rep_path.exists():
        raise FileNotFoundError(
            f"soft_focus_report.json not found at {rep_path}. "
            "Run `two_tier_pipeline.py profile` or `soft-focus-detect` first, or pass --soft-focus-report."
        )
    rep = read_json(rep_path)
    target_indices = [int(x) for x in rep.get("soft_focus_frames", [])]
    shot_ids = {int(fm["idx"]): int(fm["shot_id"]) for fm in rep.get("frames", []) if "idx" in fm and "shot_id" in fm}
    if not target_indices:
        sf_out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(sf_out / "soft_focus_refine_manifest.json", {
            "backend": args.backend, "total_target_frames": 0, "unique_computed": 0,
            "held_dup_reused": 0, "frames": {}, "dedup_map": {}, "metrics": {}, "wall_s": 0.0,
        })
        print(json.dumps({"total_target_frames": 0, "note": "No SOFT_FOCUS_LOWRES frames to refine."}, indent=2))
        return

    from soft_focus_refine import _load_frames_from_dir
    from pipeline_core import extract_frames_single_pass as _extract
    if args.frames_dir:
        frames_bgr = _load_frames_from_dir(Path(args.frames_dir), target_indices)
    elif args.video:
        frames_bgr = _extract(args.video, target_indices)
    else:
        raise ValueError("Provide either --video or --frames-dir.")

    man = refine_soft_focus_frames(
        frames_bgr=frames_bgr,
        target_indices=target_indices,
        out_dir=sf_out,
        backend=args.backend,
        shot_ids=shot_ids or None,
        sub_band_frac=args.sub_band_frac,
        protect_boxes=[list(b) for b in parse_boxes(args.protect_boxes)] or None,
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
        "backend": man["backend"],
        "total_target_frames": man["total_target_frames"],
        "unique_computed": man["unique_computed"],
        "held_dup_reused": man["held_dup_reused"],
        "median_lap_gain": man["median_lap_gain"],
        "manifest": str(sf_out / "soft_focus_refine_manifest.json"),
    }, indent=2, ensure_ascii=False))


def cmd_qa_temporal(args: argparse.Namespace) -> None:
    frame_map = None
    shot_ids = None
    if args.plan:
        frame_map, shot_ids = _extract_src_indices_from_plan(read_json(args.plan))
    if args.metrics:
        mdata = read_json(args.metrics)
        if isinstance(mdata.get("frames"), list) and mdata["frames"] and "shot_id" in mdata["frames"][0]:
            shot_ids = [int(f["shot_id"]) for f in mdata["frames"]]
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
        "introduced_freeze_count": report["freeze_scan"]["introduced_freeze_count"],
        "plan_audit_ok": report["plan_audit"]["ok"] if report["plan_audit"] else None,
        "failures": report["failures"],
    }, indent=2, ensure_ascii=False))
    if not report["ok"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Subcommand 7: status
# ---------------------------------------------------------------------------
def cmd_status(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    sp = run_dir / "pipeline_state.json"
    if not sp.exists():
        print(f"No pipeline_state.json found in {run_dir}")
        return
    data = read_json(sp)
    print(f"Pipeline Run: {data['run_dir']}  (v{data['version']}, updated {data['updated_at']})")
    for name, st in data.get("stages", {}).items():
        print(f"  - {name:14s}: {st['status']:10s}  summary={json.dumps(st.get('metrics_summary', {}), ensure_ascii=False)}")
    jobs = data.get("jobs", {})
    if jobs:
        by_st: Dict[str, int] = {}
        for j in jobs.values():
            by_st[j["status"]] = by_st.get(j["status"], 0) + 1
        print(f"  - jobs ledger   : {len(jobs)} total -> {by_st}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Production Two-Tier AI Video Refinement Pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    # profile
    sp = sub.add_parser("profile", help="Full-video analysis, anime detection & triage plan")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--video", required=True)
    sp.add_argument("--metrics-in", default="", help="Optional existing metrics.json to reuse read-only")
    sp.add_argument("--tier0-report", default="", help="Optional existing fix_report.json to reuse read-only")
    sp.add_argument("--width", type=int, default=960)
    sp.add_argument("--height", type=int, default=540)
    sp.add_argument("--mode", choices=["split", "prev"], default="split")
    sp.add_argument("--hf-loc", type=float, default=0.70)
    sp.add_argument("--combo", type=float, default=0.70)
    sp.add_argument("--mot", type=float, default=10.0)
    sp.add_argument("--sustained-hf", type=float, default=0.13)
    sp.add_argument("--max-hold", type=int, default=3)
    sp.add_argument("--max-fallback-dist", type=int, default=2)
    sp.add_argument("--max-tier1", type=int, default=24)
    sp.add_argument("--max-tier2", type=int, default=36)
    sp.add_argument("--pin-tier1", default="")
    sp.add_argument("--pin-tier2", default="")
    sp.add_argument("--top-crop-frac", type=float, default=0.02)
    sp.add_argument("--sub-band-frac", type=float, default=0.17)
    sp.add_argument("--skip-soft-focus", action="store_true")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_profile)

    # prepare-jobs
    sp = sub.add_parser("prepare-jobs", help="Extract triplet kits & generate NB-4/NB-2/AN-3/AN-2 prompts")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--video", default="")
    sp.add_argument("--manifest", default="", help="JSON spec listing jobs with optional callout_boxes/route/notes")
    sp.add_argument("--tier1-top", type=int, default=0)
    sp.add_argument("--tier2-top", type=int, default=0)
    sp.add_argument("--frames", default="")
    sp.add_argument("--tier", choices=["tier1", "tier2"], default="tier1")
    sp.add_argument("--window", type=int, default=10)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_prepare_jobs)

    # postprocess
    sp = sub.add_parser("postprocess", help="Align, color-lock, ShapeLock/ROI composite & QA gate")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--batch", default="", help="JSON batch spec for multiple raw frames")
    sp.add_argument("--frame-idx", type=int, default=None)
    sp.add_argument("--job-dir", default="")
    sp.add_argument("--mode", choices=["blur", "anatomy"], default="")
    sp.add_argument("--raw", default="")
    sp.add_argument("--target", default="")
    sp.add_argument("--motion-mask", default="")
    sp.add_argument("--defect-boxes", default="")
    sp.add_argument("--roi-box", default="")
    sp.add_argument("--protect-boxes", default="")
    sp.add_argument("--min-ssim-blur", type=float, default=0.85)
    sp.add_argument("--max-mad-blur", type=float, default=8.0)
    sp.add_argument("--min-ssim-anatomy", type=float, default=0.94)
    sp.add_argument("--max-mad-anatomy", type=float, default=5.5)
    sp.add_argument("--workers", type=int, default=0, help="Parallel worker processes (0=auto up to CPU count)")
    sp.add_argument("--strength-l", type=float, default=None, help="Override local_color_lock lightness strength (e.g. 0.88 for dark close-ups)")
    sp.add_argument("--strength-c", type=float, default=None, help="Override local_color_lock chroma strength (e.g. 0.94 for dark close-ups)")
    sp.add_argument("--protect-subtitles", action="store_true", help="Preserve burned-in subtitles verbatim")
    sp.add_argument("--strict-gate", action="store_true")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_postprocess)

    # splice
    sp = sub.add_parser("splice", help="Single-pass streaming splice (Tier 2 > Tier 1 > Tier 0 inherit > Orig)")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--video", required=True)
    sp.add_argument("--output", default="")
    sp.add_argument("--tier0-report", default="")
    sp.add_argument("--metrics", default="", help="Optional metrics.json providing shot_id per frame")
    sp.add_argument("--max-fallback-dist", type=int, default=2, help="Max frame distance allowed for Tier-0 hold/inherit")
    sp.add_argument("--max-hold", type=int, default=3, help="Max consecutive identical source frames allowed")
    sp.add_argument("--skip-temporal-qa", action="store_true", help="Skip post-encode orig-vs-final freeze scan gate")
    sp.add_argument("--from-soft-focus", default="", help="soft_focus_refine_manifest.json for Tier-0.5 frames (auto-discovered if present in run-dir)")
    sp.add_argument("--no-soft-focus", action="store_true", help="Disable auto-discovery of run-dir soft_focus_refine_manifest.json")
    sp.add_argument("--tier05-json", default="")
    sp.add_argument("--tier05", action="append", default=[], help="IDX=PNG_PATH Tier-0.5 override (repeatable)")
    sp.add_argument("--from-postprocess", default="")
    sp.add_argument("--tier1-json", default="")
    sp.add_argument("--tier2-json", default="")
    sp.add_argument("--tier1", action="append", default=[], help="IDX=PNG_PATH override (repeatable)")
    sp.add_argument("--tier2", action="append", default=[], help="IDX=PNG_PATH override (repeatable)")
    sp.add_argument("--quarantine-frames", default="", help="Comma-separated AI frame indices to exclude back to original at splice time")
    sp.add_argument("--auto-quarantine-leaks", action="store_true", help="Auto-scan for cross-cut next_sharp/prev_sharp leaks and quarantine at splice time")
    sp.add_argument("--leak-mad-th", type=float, default=28.0)
    sp.add_argument("--leak-ratio-th", type=float, default=0.85)
    sp.add_argument("--audio-source", default="", help="External audio track (.m4a/.mp4/.mkv/.wav/.flac) to remux losslessly onto silent video")
    sp.add_argument("--aac-bitrate", default="256k", help="AAC bitrate used only when external audio codec is non-AAC")
    sp.add_argument("--allow-audio-trim", action="store_true", help="Allow muxing when input audio/video durations differ by >1.0s")
    sp.add_argument("--crf", type=int, default=16)
    sp.add_argument("--preset", default="fast")
    sp.add_argument("--no-audio", action="store_true")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_splice)

    # upscale
    sp = sub.add_parser("upscale", help="Official Anime4K v4.0.1 GPU super-resolution via mpv")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--input", required=True)
    sp.add_argument("--output", default="")
    sp.add_argument("--mode", choices=list(ANIME4K_PRESETS.keys()), default="A")
    sp.add_argument("--target-height", type=int, default=2160)
    sp.add_argument("--codec", choices=["h264_vt", "hevc_vt", "libx264"], default="h264_vt")
    sp.add_argument("--bitrate", default="26M")
    sp.add_argument("--crf", type=int, default=18)
    sp.add_argument("--start-sec", type=float, default=None)
    sp.add_argument("--duration", type=float, default=None)
    sp.add_argument("--metrics", default="")
    sp.add_argument("--sample-frames", default="")
    sp.add_argument("--compare-img", default="")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_upscale)

    # compare
    sp = sub.add_parser("compare", help="Generate 1.0x + 0.35x side-by-side Tier-0/1/2 comparison showcase")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--orig", required=True)
    sp.add_argument("--final", required=True)
    sp.add_argument("--splice-manifest", default="")
    sp.add_argument("--output", default="")
    sp.add_argument("--frames", default="")
    sp.add_argument("--radius", type=int, default=5)
    sp.add_argument("--loops-1x", type=int, default=2)
    sp.add_argument("--loops-slow", type=int, default=2)
    sp.add_argument("--slow-factor", type=float, default=0.35)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_compare)

    # soft-focus-detect
    sp = sub.add_parser("soft-focus-detect", help="Multi-signal de-confounded automatic soft-focus / low-res detection")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--video", default="")
    sp.add_argument("--frames-dir", default="")
    sp.add_argument("--fps", type=float, default=24.0)
    sp.add_argument("--metrics", default="")
    sp.add_argument("--workers", type=int, default=0)
    sp.add_argument("--top-crop-frac", type=float, default=0.02)
    sp.add_argument("--sub-band-frac", type=float, default=0.17)
    sp.add_argument("--out-json", default="")
    sp.add_argument("--timeline-img", default="")
    sp.set_defaults(func=cmd_soft_focus_detect)

    # soft-focus-refine
    sp = sub.add_parser("soft-focus-refine", help="Tier-0.5 deterministic zero-flicker soft-focus refinement")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--video", default="")
    sp.add_argument("--frames-dir", default="")
    sp.add_argument("--soft-focus-report", default="")
    sp.add_argument("--out-dir", default="")
    sp.add_argument("--backend", choices=["auto", "realesrgan", "anime4k"], default="auto")
    sp.add_argument("--realesrgan-bin", default="")
    sp.add_argument("--models-dir", default="")
    sp.add_argument("--model-name", default=REALESRGAN_MODEL_DEFAULT)
    sp.add_argument("--sub-band-frac", type=float, default=0.17)
    sp.add_argument("--protect-boxes", default="", help="Optional semicolon-separated x1,y1,x2,y2 regions to preserve verbatim")
    sp.add_argument("--strength-l", type=float, default=0.80)
    sp.add_argument("--strength-c", type=float, default=0.92)
    sp.add_argument("--dup-mad-th", type=float, default=0.85)
    sp.add_argument("--dup-p98-th", type=float, default=6.0)
    sp.add_argument("--max-hold", type=int, default=3)
    sp.add_argument("--max-fallback-dist", type=int, default=2)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_soft_focus_refine)

    # qa-temporal
    sp = sub.add_parser("qa-temporal", help="Scan output vs orig for pipeline-introduced freezes, offset>2, or backwards jumps")
    sp.add_argument("--orig", required=True)
    sp.add_argument("--final", required=True)
    sp.add_argument("--plan", default="")
    sp.add_argument("--metrics", default="")
    sp.add_argument("--max-fallback-dist", type=int, default=2)
    sp.add_argument("--max-hold", type=int, default=3)
    sp.add_argument("--orig-mad-th", type=float, default=2.0)
    sp.add_argument("--out-mad-th", type=float, default=0.5)
    sp.add_argument("--min-freeze-frames", type=int, default=4)
    sp.add_argument("--analyze-width", type=int, default=480)
    sp.add_argument("--out-json", default="")
    sp.set_defaults(func=cmd_qa_temporal)

    # status
    sp = sub.add_parser("status", help="Inspect pipeline state machine status")
    sp.add_argument("--run-dir", required=True)
    sp.set_defaults(func=cmd_status)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
