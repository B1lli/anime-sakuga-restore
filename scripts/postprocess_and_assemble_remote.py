#!/usr/bin/env python3
"""
Parallel multi-core Stage 2 post-processor + master assembler + comparison generator.
Designed to run on any multi-core Linux/macOS/WSL workstation.
Uses exact skill modules: post_align_composite.py + local_color_lock.py.
"""
import argparse
import concurrent.futures
import json
import multiprocessing
import os
import subprocess
import sys
import time
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import post_align_composite as pac
import local_color_lock as lcl
from pipeline_core import enforce_temporal_guards
from soft_focus_refine import apply_mask_protect
from visual_qa import audit_temporal_integrity, quarantine_frame_maps, scan_cross_cut_leaks


def resolve_frames_with_guards(frames, pp_ok, max_dist=2, max_hold=3, quarantined_keys=None):
    """
    Build final frame resolution map with STRICT same-shot, temporal-distance,
    intra-shot monotonicity, max-hold, and cross-cut leak quarantine guards.
    Quarantined keys are excluded strictly at splice time without touching PNGs on disk.
    """
    if max_dist < 0:
        raise ValueError(f"max_fallback_dist must be >= 0, got {max_dist}")
    if max_hold < 1:
        raise ValueError(f"max_hold must be >= 1, got {max_hold}")
    qset = {int(k) for k in (quarantined_keys or ())}
    if qset:
        [pp_ok], _ = quarantine_frame_maps(sorted(qset), pp_ok)
    frames_by_idx = {int(f["idx"]): f for f in frames}
    shot_ids = [int(f["shot_id"]) for f in frames]
    resolved = {}
    resolved_src = {}
    fallback_stats = Counter()

    for f in frames:
        i = int(f["idx"])
        sid = int(f["shot_id"])
        act = f["action"]
        ai_key = f.get("ai_key")
        src_hint = f.get("src_idx", i)
        if i in qset:
            resolved[i] = ("ORIG_LEAK_QUARANTINE", i)
            resolved_src[i] = ("V1", i)
            fallback_stats["quarantined_leak"] += 1
            continue
        ai_key_valid = (
            ai_key is not None
            and int(ai_key) not in qset
            and ai_key in pp_ok
            and ai_key in frames_by_idx
            and int(frames_by_idx[ai_key]["shot_id"]) == sid
            and abs(int(ai_key) - i) <= max_dist
        )
        t0_src_valid = (
            src_hint is not None
            and src_hint in frames_by_idx
            and int(frames_by_idx[src_hint]["shot_id"]) == sid
            and abs(int(src_hint) - i) <= max_dist
        )

        if i in pp_ok:
            resolved[i] = ("NEW_AI", pp_ok[i])
            resolved_src[i] = ("AI", i)
        elif act == "T1_AI_NEEDED_HOLD" and ai_key_valid:
            ak = int(ai_key)
            resolved[i] = ("AI_INHERIT", pp_ok[ak])
            resolved_src[i] = ("AI", ak)
        elif act == "T0_SHARP_HOLD" and t0_src_valid:
            sh = int(src_hint)
            resolved[i] = ("T0_CLEAN_HOLD", sh)
            resolved_src[i] = ("V1", sh)
        elif act in ("T1_AI_NEEDED_KEY", "T2_ANATOMY_KEY", "T1_AI_NEEDED_HOLD", "T0_SHARP_HOLD"):
            # Missing AI or over-distance/cross-shot hold -> allow only tight neighbor <= max_dist in same shot, else orig
            shot_ai = [
                int(k) for k in pp_ok
                if int(k) in frames_by_idx
                and int(frames_by_idx[int(k)]["shot_id"]) == sid
                and abs(int(k) - i) <= max_dist
            ]
            if shot_ai:
                best_k = min(shot_ai, key=lambda k: (abs(k - i), k))
                resolved[i] = ("AI_FALLBACK_INHERIT", pp_ok[best_k])
                resolved_src[i] = ("AI", best_k)
                fallback_stats["ai_fallback_inherit"] += 1
            else:
                shot_clean = [
                    int(x["idx"]) for x in frames
                    if int(x["shot_id"]) == sid
                    and x.get("final_label") == "CLEAN"
                    and abs(int(x["idx"]) - i) <= max_dist
                ]
                if shot_clean:
                    best_c = min(shot_clean, key=lambda k: (abs(k - i), k))
                    resolved[i] = ("T0_FALLBACK_CLEAN", best_c)
                    resolved_src[i] = ("V1", best_c)
                    fallback_stats["t0_fallback_clean"] += 1
                else:
                    resolved[i] = ("ORIG_FALLBACK", i)
                    resolved_src[i] = ("V1", i)
                    fallback_stats["orig_fallback"] += 1
        else:
            resolved[i] = (act, i)
            resolved_src[i] = ("V1", i)

    raw_indices = [int(resolved_src[int(f["idx"])][1]) for f in frames]
    guarded_indices, guard_stats = enforce_temporal_guards(
        raw_indices, shot_ids=shot_ids, max_fallback_dist=max_dist, max_hold=max_hold
    )
    reverted = guard_stats["reverted_frames"]
    for pos, f in enumerate(frames):
        i = int(f["idx"])
        if guarded_indices[pos] != raw_indices[pos]:
            reason = reverted.get(str(pos), "temporal_guard")
            tag = f"ORIG_{reason.upper()}"
            resolved[i] = (tag, i)
            resolved_src[i] = ("V1", i)
            fallback_stats[f"reverted_by_{reason}"] += 1

    assert guard_stats["max_abs_offset"] <= max_dist, f"TEMPORAL GUARD FAILED: max_abs_offset={guard_stats['max_abs_offset']} > {max_dist}"
    assert guard_stats["mono_violations"] == 0, f"MONOTONICITY GUARD FAILED: {guard_stats['mono_violations']} backwards frame jumps"
    assert guard_stats["cross_cut_violations"] == 0, f"CROSS-CUT GUARD FAILED: {guard_stats['cross_cut_violations']} leaks"
    assert guard_stats["max_syn_run"] <= max_hold, f"HOLD GUARD FAILED: max_syn_run={guard_stats['max_syn_run']} > {max_hold}"
    return resolved, resolved_src, dict(fallback_stats), guard_stats


def get_ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def postprocess_one(args):
    job, raw_path, out_path, alpha_dir = args
    cv2.setNumThreads(1)
    idx = job["frame"]
    if os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
        return {"frame": idx, "ok": True, "cached": True, "out": out_path}

    tgt = cv2.imread(job["target"])
    raw = cv2.imread(raw_path)
    prv = cv2.imread(job["prev"]) if os.path.exists(job["prev"]) else None
    nxt = cv2.imread(job["next"]) if os.path.exists(job["next"]) else None
    if tgt is None or raw is None:
        return {"frame": idx, "ok": False, "err": "missing_tgt_or_raw"}

    h, w = tgt.shape[:2]
    source_dims = f"{raw.shape[1]}x{raw.shape[0]}"
    raw, aspect_diff, fit_mode = pac.fit_raw_to_target(raw, tgt)

    mm = cv2.imread(job["mask"], cv2.IMREAD_GRAYSCALE) if os.path.exists(job["mask"]) else np.ones((h, w), dtype=np.uint8) * 255
    if mm.shape[:2] != (h, w):
        mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_AREA)

    mode = job.get("mode", "blur_nb4")
    label = str(job.get("label", ""))
    max_shift_px = float(job.get("max_shift_px", 25.0))
    min_static_frac = float(job.get("min_static_frac", 0.05))
    if mode == "anatomy":
        static_mask = np.ones((h, w), dtype=np.uint8) * 255
        static_frac = 1.0
        method, aligned, shift_px = pac.estimate_alignment(
            raw, tgt, static_mask,
            max_shift_px=max_shift_px, min_static_frac=min_static_frac, aspect_diff=aspect_diff,
        )
        aligned_cl = pac.color_lock_lab(aligned, tgt, static_mask)
        alpha = pac.alpha_anatomy_mode(aligned_cl, tgt, [], None, [])
    else:
        static_mask = (mm < 35).astype(np.uint8) * 255
        static_frac = float((static_mask > 0).mean())
        method, aligned, shift_px = pac.estimate_alignment(
            raw, tgt, static_mask,
            max_shift_px=max_shift_px, min_static_frac=min_static_frac, aspect_diff=aspect_diff,
        )
        aligned_cl = pac.color_lock_lab(aligned, tgt, static_mask)
        alpha = pac.alpha_blur_mode(mm, aligned_cl, tgt, label=label, static_frac=static_frac)

    a3 = alpha[:, :, None]
    comp_base = np.clip(aligned_cl.astype(np.float32) * a3 + tgt.astype(np.float32) * (1.0 - a3), 0, 255).astype(np.uint8)

    # Foreground local CIE LAB color lock (zero HF blur, zero ink graying, bit-exact alpha==0)
    # Dark close-ups can pass strength_l=0.88, strength_c=0.94 to preserve shadow/blood exposure.
    strength_l = float(job.get("strength_l", 0.80))
    strength_c = float(job.get("strength_c", 0.92))
    alpha_u8 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    try:
        comp_final, cl_info = lcl.local_color_lock_lab(
            comp_base, tgt, fg_alpha=alpha_u8, prev_bgr=prv, next_bgr=nxt,
            mode=str(job.get("color_lock_mode", "auto")),
            strength_l=strength_l, strength_c=strength_c,
        )
    except Exception as e:
        comp_final = comp_base
        cl_info = {"error": str(e)}

    sub_protected = False
    if job.get("protect_subtitles"):
        comp_final, sub_protected, _sub_px = apply_mask_protect(
            comp_final, tgt, protect_boxes=job.get("protect_boxes") or None
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, comp_final, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if alpha_dir:
        os.makedirs(alpha_dir, exist_ok=True)
        cv2.imwrite(os.path.join(alpha_dir, f"f{idx:04d}_alpha.png"), alpha_u8)

    s_mask = static_mask if static_frac >= 0.10 else np.ones((h, w), dtype=np.uint8) * 255
    return {
        "frame": idx,
        "ok": True,
        "cached": False,
        "mode": mode,
        "source_dims": source_dims,
        "aspect_diff": round(float(aspect_diff), 5),
        "fit_mode": fit_mode,
        "static_frac": round(static_frac, 4),
        "align_method": method,
        "shift_px": round(float(shift_px), 3),
        "raw_static_ssim": round(pac.masked_ssim(raw, tgt, s_mask), 4),
        "final_static_ssim": round(pac.masked_ssim(comp_final, tgt, s_mask), 4),
        "final_static_mad": round(pac.masked_mad(comp_final, tgt, s_mask), 3),
        "alpha_mean": round(float(alpha.mean()), 4),
        "sub_protected": sub_protected,
        "black_border_introduced": pac.has_introduced_black_border(comp_final, tgt),
        "color_lock": cl_info if isinstance(cl_info, dict) else {},
        "out": out_path,
    }


def make_sheet(frame_indices, read_fn, out_path, title_fn=None, cols=4, rows=4, tile_w=512, tile_h=288, hdr_h=28):
    canvas = np.full((rows * (tile_h + hdr_h), cols * tile_w, 3), 24, dtype=np.uint8)
    for k, fidx in enumerate(frame_indices):
        r, c = k // cols, k % cols
        x0, y0 = c * tile_w, r * (tile_h + hdr_h)
        im = read_fn(fidx)
        tile = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + hdr_h - 1), (42, 42, 46), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + hdr_h + tile_h - 1), (80, 80, 88), 1)
        canvas[y0 + hdr_h : y0 + hdr_h + tile_h, x0 : x0 + tile_w] = tile
        txt = title_fn(fidx) if title_fn else f"#{fidx:04d}  {fidx/24.0:6.2f}s"
        cv2.putText(canvas, txt, (x0 + 8, y0 + hdr_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 245), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--jobs-manifest", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--composited-dir", required=True)
    ap.add_argument("--v1-video", required=True)
    ap.add_argument("--out-video", required=True)
    ap.add_argument("--out-compare", required=True)
    ap.add_argument("--qa-dir", required=True)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--skip-existing-ai-dir", default="")
    ap.add_argument("--max-fallback-dist", type=int, default=2, help="Max frame distance allowed for AI/clean neighbor fallback (prevents time-jumps)")
    ap.add_argument("--max-hold", type=int, default=3, help="Max consecutive frames allowed to display the same resolved source frame (prevents freezes)")
    ap.add_argument("--quarantine-frames", default="", help="Comma-separated AI frame indices to quarantine back to original frame at splice time")
    ap.add_argument("--auto-quarantine-leaks", action="store_true", help="Automatically scan for cross-cut next_sharp/prev_sharp leaks and quarantine at splice time")
    ap.add_argument("--leak-mad-th", type=float, default=28.0)
    ap.add_argument("--leak-ratio-th", type=float, default=0.85)
    ap.add_argument("--skip-temporal-qa", action="store_true", help="Skip post-encode orig-vs-final freeze QA gate")
    ap.add_argument("--skip-compare", action="store_true", help="Skip comparison showcase video and sheets for fast re-splice")
    ap.add_argument("--protect-subtitles", action="store_true", help="Preserve crisp burned-in subtitles verbatim")
    ap.add_argument("--strength-l", type=float, default=None, help="Override local_color_lock lightness strength (e.g. 0.88 for dark close-ups)")
    ap.add_argument("--strength-c", type=float, default=None, help="Override local_color_lock chroma strength (e.g. 0.94 for dark close-ups)")
    args = ap.parse_args()

    os.makedirs(args.composited_dir, exist_ok=True)
    os.makedirs(args.qa_dir, exist_ok=True)
    led = json.load(open(args.ledger))
    frames = led["frames"]
    jobs = json.load(open(args.jobs_manifest))["jobs"]

    # Step 1: Parallel post-process all generated GPT Image frames
    tasks = []
    alpha_dir = os.path.join(args.composited_dir, "alphas")
    missing_raw = []
    for j in jobs:
        j_eff = dict(j)
        if args.protect_subtitles:
            j_eff["protect_subtitles"] = True
        if args.strength_l is not None:
            j_eff["strength_l"] = args.strength_l
        if args.strength_c is not None:
            j_eff["strength_c"] = args.strength_c
        idx = j_eff["frame"]
        raw_p = os.path.join(args.raw_dir, f"f{idx:04d}.png")
        out_p = os.path.join(args.composited_dir, f"f{idx:04d}_final.png")
        if os.path.exists(raw_p) and os.path.getsize(raw_p) > 50_000:
            tasks.append((j_eff, raw_p, out_p, alpha_dir))
        else:
            missing_raw.append(idx)

    t0 = time.time()
    pp_results = []
    print(f"[PP] post-processing {len(tasks)} frames with {args.workers} workers (missing_raw={len(missing_raw)})", flush=True)
    # Use spawn context to avoid OpenCV + fork BrokenProcessPool deadlocks (V2.5 lesson)
    mp_ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
        for r in ex.map(postprocess_one, tasks):
            pp_results.append(r)
    pp_ok = {r["frame"]: r["out"] for r in pp_results if r.get("ok")}
    print(f"[PP] done {len(pp_ok)}/{len(tasks)} in {time.time()-t0:.1f}s", flush=True)
    with open(os.path.join(args.qa_dir, "postprocess_metrics.json"), "w") as f:
        json.dump({"missing_raw": missing_raw, "results": pp_results}, f, indent=2)

    # Build final frame resolution map with STRICT temporal-distance & max-hold guards!
    # Precedence: new AI (pp_ok) > AI_INHERIT (within max_fallback_dist) > T0_SHARP_HOLD (within max_fallback_dist)
    # > tight neighbor fallback (within max_fallback_dist) > V1 original frame.
    # NEVER borrow a frame > max_fallback_dist away (prevents catastrophic time-jumps like #996->#1040)
    # and NEVER repeat the same source frame > max_hold consecutive frames (prevents visible stutters).
    max_dist = args.max_fallback_dist
    max_hold = args.max_hold
    shot_ids = [int(f["shot_id"]) for f in frames]
    quarantined_keys = {int(x.strip()) for x in args.quarantine_frames.split(",") if x.strip()}
    leak_audit = None
    if args.auto_quarantine_leaks and pp_ok:
        leak_audit = scan_cross_cut_leaks(
            orig_source=args.v1_video,
            ai_frame_paths=pp_ok,
            shot_ids=shot_ids,
            mad_vs_target_th=args.leak_mad_th,
            mad_ratio_th=args.leak_ratio_th,
        )
        quarantined_keys.update(leak_audit["suspect_frames"])
        with open(os.path.join(args.qa_dir, "cross_cut_leak_audit.json"), "w") as f:
            json.dump(leak_audit, f, indent=2)
        print(f"[LEAK_AUDIT] scanned={leak_audit['scanned_count']} suspects={leak_audit['suspect_frames']}", flush=True)
    if quarantined_keys:
        [pp_ok], removed_q = quarantine_frame_maps(sorted(quarantined_keys), pp_ok)
        print(f"[QUARANTINE] isolated AI keys at splice time (disk untouched): {removed_q}", flush=True)
    resolved, resolved_src_idx, fallback_stats, guard_stats = resolve_frames_with_guards(
        frames, pp_ok, max_dist=max_dist, max_hold=max_hold, quarantined_keys=sorted(quarantined_keys)
    )
    max_abs_offset = guard_stats["max_abs_offset"]
    mono_violations = guard_stats["mono_violations"]
    cross_cut_violations = guard_stats["cross_cut_violations"]
    max_syn_run = guard_stats["max_syn_run"]
    final_src_indices = [int(resolved_src_idx[int(f["idx"])][1]) for f in frames]
    print(
        f"[SPLICE] stats={dict(Counter(v[0] for v in resolved.values()))} "
        f"fallbacks={fallback_stats} max_abs_offset={max_abs_offset} "
        f"mono_violations={mono_violations} cross_cut_violations={cross_cut_violations} max_syn_run={max_syn_run}",
        flush=True,
    )

    # Step 2: Stream-render master 1080p via ffmpeg rawvideo pipe (BT.709, high quality CRF 16)
    ffmpeg = get_ffmpeg()
    cap_v1 = cv2.VideoCapture(args.v1_video)
    fps = cap_v1.get(cv2.CAP_PROP_FPS) or 24.0
    w = int(cap_v1.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_v1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = len(frames)

    # Pre-cache V1 frames referenced by T0 holds or comparison
    need_v1_cache = set(range(672, 864))
    for i, (tag, src) in resolved.items():
        if isinstance(src, int) and src != i:
            need_v1_cache.add(src)
    v1_cache = {}
    png_cache = {}

    # Read referenced source frames in one sequential pass so memory stays bounded.
    # Better: pass 1 extracts only need_v1_cache into dict (~1-3 GB), pass 2 streams sequentially!
    t1 = time.time()
    print(f"[SPLICE] caching {len(need_v1_cache)} referenced V1 frames...", flush=True)
    idx = 0
    while True:
        ok, im = cap_v1.read()
        if not ok:
            break
        if idx in need_v1_cache:
            v1_cache[idx] = im
        idx += 1
    cap_v1.release()
    print(f"[SPLICE] read {idx} V1 frames, cached {len(v1_cache)} in {time.time()-t1:.1f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_video)), exist_ok=True)
    ff_cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "24",
        "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-movflags", "+faststart",
        args.out_video,
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)

    # Also build 28s-36s side-by-side comparison video (1.0x then 0.35x slow-mo using frame duplication, zero blending!)
    comp_frames = []
    v2_28_36 = {}

    cap_v1 = cv2.VideoCapture(args.v1_video)
    t2 = time.time()
    written = 0
    for i in range(n):
        ok, im_v1 = cap_v1.read()
        if not ok:
            break
        tag, src = resolved[i]
        if isinstance(src, str):
            if src not in png_cache:
                png_cache[src] = cv2.imread(src)
                if len(png_cache) > 40:
                    png_cache.pop(next(iter(png_cache)))
            im_v2 = png_cache[src]
        else:
            im_v2 = im_v1 if src == i else v1_cache.get(src, im_v1)
        if im_v2.shape[:2] != (h, w):
            im_v2 = cv2.resize(im_v2, (w, h), interpolation=cv2.INTER_LANCZOS4)
        proc.stdin.write(im_v2.tobytes())
        written += 1

        if 672 <= i <= 863:
            v2_28_36[i] = im_v2.copy()
            # Build side-by-side 1920x540 panel for comparison reel
            left = cv2.resize(im_v1, (960, 540), interpolation=cv2.INTER_AREA)
            right = cv2.resize(im_v2, (960, 540), interpolation=cv2.INTER_AREA)
            cv2.putText(left, f"V1  #{i:04d}  {i/24.0:5.2f}s  [{frames[i]['final_label']}]", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 200, 255), 2, cv2.LINE_AA)
            badge_col = (80, 255, 120) if tag in ("NEW_AI", "AI_INHERIT", "T0_CLEAN_HOLD") else (230, 230, 235)
            cv2.putText(right, f"V2  #{i:04d}  {i/24.0:5.2f}s  [{tag}]", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, badge_col, 2, cv2.LINE_AA)
            comp_frames.append(np.hstack([left, right]))

    cap_v1.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed rc={rc}")
    print(f"[SPLICE] encoded {written} frames -> {args.out_video} in {time.time()-t2:.1f}s", flush=True)

    # Step 3: Encode 28s-36s side-by-side comparison video (1.0x + 0.35x slow-mo exact repeat)
    if comp_frames and not args.skip_compare:
        cmp_cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x540", "-r", "24",
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            args.out_compare,
        ]
        cp = subprocess.Popen(cmp_cmd, stdin=subprocess.PIPE)
        # 1.0x real-time
        for fr in comp_frames:
            cp.stdin.write(fr.tobytes())
        # 0.35x slow-mo (~3x repeat)
        for fr in comp_frames:
            for _ in range(3):
                cp.stdin.write(fr.tobytes())
        cp.stdin.close()
        cp.wait()
        print(f"[COMPARE] wrote {args.out_compare}", flush=True)

    # Step 4: Render 12 V2 verification contact sheets for 28.0s-36.0s (#672-#863, 4x4 each)
    if not args.skip_compare:
        s_dir = os.path.join(args.qa_dir, "sheets_v2_28_36")
        os.makedirs(s_dir, exist_ok=True)
        for k, st in enumerate(range(672, 864, 16)):
            en = min(864, st + 16)
            make_sheet(
                list(range(st, en)),
                lambda fidx: v2_28_36[fidx],
                os.path.join(s_dir, f"v2_28_36_{k:02d}_f{st:04d}_{en-1:04d}.jpg"),
                title_fn=lambda fidx: f"#{fidx:04d} {fidx/24.0:5.2f}s {resolved[fidx][0][:10]}",
            )
        # Also make a before/after hero strip of newly redrawn frames (first 24)
        redrawn_ids = sorted(pp_ok.keys())
        if redrawn_ids:
            sel = redrawn_ids[:24]
            rows = len(sel)
            tw, th = 640, 360
            board = np.full((min(rows, 12) * th, tw * 2, 3), 20, dtype=np.uint8)
            for bi, r_idx in enumerate(sel[:12]):
                j_match = [j for j in jobs if j["frame"] == r_idx][0]
                im_tgt = cv2.imread(j_match["target"])
                im_new = cv2.imread(pp_ok[r_idx])
                l = cv2.resize(im_tgt, (tw, th), interpolation=cv2.INTER_AREA)
                r = cv2.resize(im_new, (tw, th), interpolation=cv2.INTER_AREA)
                cv2.putText(l, f"BEFORE #{r_idx:04d} ({frames[r_idx]['final_label']})", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 120, 255), 2, cv2.LINE_AA)
                cv2.putText(r, f"AFTER GPT-Image #{r_idx:04d}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 255, 120), 2, cv2.LINE_AA)
                board[bi * th : (bi + 1) * th, 0:tw] = l
                board[bi * th : (bi + 1) * th, tw : tw * 2] = r
            cv2.imwrite(os.path.join(args.qa_dir, "gpt_image_before_after_top12.jpg"), board, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    manifest = {
        "total_frames_written": written,
        "resolution": [w, h],
        "fps": fps,
        "postprocessed_ok": len(pp_ok),
        "missing_raw": missing_raw,
        "resolved_stats": dict(Counter(v[0] for v in resolved.values())),
        "quarantined_keys": sorted(quarantined_keys),
        "cross_cut_leak_audit": (
            {"scanned_count": leak_audit["scanned_count"], "suspect_count": leak_audit["suspect_count"], "suspect_frames": leak_audit["suspect_frames"]}
            if leak_audit is not None else None
        ),
        "fallbacks": dict(fallback_stats),
        "max_abs_offset": max_abs_offset,
        "mono_violations": mono_violations,
        "cross_cut_violations": cross_cut_violations,
        "max_syn_run": max_syn_run,
        "temporal_guard": guard_stats,
        "resolved_src_idx": final_src_indices,
        "shot_ids": shot_ids,
        "out_video": args.out_video,
        "out_compare": args.out_compare,
    }
    temporal_qa = None
    if not args.skip_temporal_qa:
        qa_json_path = os.path.join(args.qa_dir, "temporal_qa_report.json")
        temporal_qa = audit_temporal_integrity(
            orig_video=args.v1_video,
            final_video=args.out_video,
            frame_map=final_src_indices,
            shot_ids=shot_ids,
            max_fallback_dist=max_dist,
            max_hold=max_hold,
            out_json=qa_json_path,
        )
        manifest["temporal_qa"] = {
            "ok": temporal_qa["ok"],
            "introduced_freeze_count": temporal_qa["freeze_scan"]["introduced_freeze_count"],
            "report_path": qa_json_path,
        }
    with open(os.path.join(args.qa_dir, "splice_v2_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[MANIFEST] {json.dumps(manifest)}", flush=True)
    if temporal_qa is not None and not temporal_qa["ok"]:
        raise RuntimeError(f"TEMPORAL QA GATE FAILED (delivery blocked): {'; '.join(temporal_qa['failures'])}")


if __name__ == "__main__":
    main()
