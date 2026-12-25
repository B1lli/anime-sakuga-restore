#!/usr/bin/env python3
"""
Tier 0: Shot-aware fast-motion blur frame-hold & adaptive decimation processor.
Supports Split-Hold (2+2 anime 拍二 cadence) or strict Prev-Hold, with anti-freeze cap,
optional audio remux, before/after verification sheet, and side-by-side comparison reel.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from pipeline_core import enforce_temporal_guards
from visual_qa import audit_temporal_integrity


def has_audio_stream(video_path: str) -> bool:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=codec_type", "-of", "csv=p=0", video_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return bool(res.stdout.strip())


def detect_blur_frames(frames, hf_loc_th=0.70, combo_th=0.70, mot_th=10.0, sustained_hf_th=0.13):
    n = len(frames)
    flagged = [False] * n
    for i, m in enumerate(frames):
        if m["is_shot_start"] or m["shot_len"] < 4 or m["luma_std"] < 14.0:
            continue
        mot_prev = m["motion_mad"]
        mot_next = frames[i + 1]["motion_mad"] if (i + 1 < n and not frames[i + 1]["is_shot_start"]) else mot_prev
        mot = max(mot_prev, mot_next)
        if mot < mot_th:
            continue
        combo_loc = 0.50 * m["hf_rel_loc"] + 0.30 * m["ten_rel_loc"] + 0.20 * m["mz_rel_loc"]
        cond_local = m["hf_rel_loc"] < hf_loc_th and combo_loc < combo_th
        cond_sustained = (
            m["hf_ratio"] < sustained_hf_th
            and m["hf_rel_shot"] < 0.50
            and m["top4_rel_shot"] < 0.55
            and mot >= mot_th * 1.5
        )
        if cond_local or cond_sustained:
            flagged[i] = True
    return flagged


def build_replacement_map(frames, flagged, mode="split", max_hold=3, max_fallback_dist=2):
    n = len(frames)
    shot_ids = [int(f["shot_id"]) for f in frames]
    frame_map = list(range(n))

    def sharpness_key(idx):
        m = frames[idx]
        return 0.5 * m["hf_ratio"] + 0.3 * (m["tenengrad"] / 1000.0) + 0.2 * m["mz_hf_ratio"]

    runs = []
    i = 0
    while i < n:
        if not flagged[i]:
            i += 1
            continue
        start = i
        sid = shot_ids[i]
        while i + 1 < n and flagged[i + 1] and shot_ids[i + 1] == sid:
            i += 1
        runs.append((start, i, sid))
        i += 1

    for a, b, sid in runs:
        L = b - a + 1
        prev_src = a - 1 if (a - 1 >= 0 and shot_ids[a - 1] == sid and not flagged[a - 1]) else None
        next_src = b + 1 if (b + 1 < n and shot_ids[b + 1] == sid and not flagged[b + 1]) else None

        if L == 1:
            if prev_src is not None:
                frame_map[a] = prev_src
            elif next_src is not None:
                frame_map[a] = next_src
        elif L == 2:
            if mode == "split" and prev_src is not None and next_src is not None:
                frame_map[a], frame_map[a + 1] = prev_src, next_src
            elif prev_src is not None:
                frame_map[a] = frame_map[a + 1] = prev_src
            elif next_src is not None:
                frame_map[a] = frame_map[a + 1] = next_src
        elif L == 3:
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


def render_video(video_path, frame_map, out_path, fps, width, height, crf=16, keep_audio=True):
    n = len(frame_map)
    with_audio = keep_audio and has_audio_stream(video_path)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
    ]
    if with_audio:
        cmd += ["-i", video_path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"]
    cmd += [
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-movflags", "+faststart", out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    cap = cv2.VideoCapture(video_path)
    last_needed = {}
    for out_i, src_i in enumerate(frame_map):
        last_needed[src_i] = max(out_i, last_needed.get(src_i, -1))

    buf = {}
    read_idx = 0
    t0 = time.time()
    for out_i in range(n):
        src_i = frame_map[out_i]
        while read_idx <= src_i:
            ret, fr = cap.read()
            if not ret:
                raise RuntimeError(f"Unexpected EOF at frame {read_idx}")
            if read_idx in last_needed:
                buf[read_idx] = fr
            read_idx += 1
        proc.stdin.write(buf[src_i].tobytes())
        for k in [k for k in buf if last_needed[k] <= out_i]:
            del buf[k]
        if (out_i + 1) % 500 == 0 or out_i == n - 1:
            print(f"Encoded {out_i + 1}/{n} ({(out_i + 1)/(time.time()-t0):.1f} fps)")

    cap.release()
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed:\n{err[-800:]}")


def main():
    parser = argparse.ArgumentParser(description="Shot-aware blur frame-hold processor.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--out-name", default="optimized_deblur_hold.mp4")
    parser.add_argument("--mode", choices=["split", "prev"], default="split")
    parser.add_argument("--hf-loc", type=float, default=0.70)
    parser.add_argument("--combo", type=float, default=0.70)
    parser.add_argument("--mot", type=float, default=10.0)
    parser.add_argument("--sustained-hf", type=float, default=0.13)
    parser.add_argument("--max-hold", type=int, default=3)
    parser.add_argument("--max-fallback-dist", type=int, default=2, help="Max frame distance allowed for neighbor hold/fallback")
    parser.add_argument("--skip-temporal-qa", action="store_true", help="Skip post-render orig-vs-final freeze QA gate")
    parser.add_argument("--crf", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.metrics) as f:
        data = json.load(f)
    frames = data["frames"]
    shot_ids = [int(fr["shot_id"]) for fr in frames]
    flagged = detect_blur_frames(frames, args.hf_loc, args.combo, args.mot, args.sustained_hf)
    frame_map, runs = build_replacement_map(frames, flagged, args.mode, args.max_hold, args.max_fallback_dist)
    frame_map, guard_stats = enforce_temporal_guards(
        frame_map, shot_ids=shot_ids, max_fallback_dist=args.max_fallback_dist, max_hold=args.max_hold
    )

    replaced = [i for i in range(len(frames)) if frame_map[i] != i]
    cross_cut = guard_stats["cross_cut_violations"]
    assert cross_cut == 0, f"Cross-cut leak: {cross_cut}"
    assert guard_stats["max_abs_offset"] <= args.max_fallback_dist, f"Max offset exceeded: {guard_stats['max_abs_offset']}"
    assert guard_stats["mono_violations"] == 0, f"Monotonicity violation: {guard_stats['mono_violations']}"
    assert guard_stats["max_syn_run"] <= args.max_hold, f"Max hold exceeded: {guard_stats['max_syn_run']}"

    summary = {
        "total_frames": len(frames),
        "replaced_frames": len(replaced),
        "replaced_pct": round(100.0 * len(replaced) / len(frames), 2),
        "num_runs": len(runs),
        "cross_cut_errors": cross_cut,
        "temporal_guard": guard_stats,
        "mode": args.mode,
    }
    print(json.dumps(summary, indent=2))
    report_path = os.path.join(args.out_dir, "fix_report.json")
    with open(report_path, "w") as f:
        json.dump({"summary": summary, "frame_map": frame_map, "runs": runs}, f, indent=2)

    out_path = os.path.join(args.out_dir, args.out_name)
    render_video(args.video, frame_map, out_path, data["fps"], data["width"], data["height"], crf=args.crf)
    if not args.skip_temporal_qa:
        qa = audit_temporal_integrity(
            orig_video=args.video,
            final_video=out_path,
            frame_map=frame_map,
            shot_ids=shot_ids,
            max_fallback_dist=args.max_fallback_dist,
            max_hold=args.max_hold,
            out_json=os.path.join(args.out_dir, "temporal_qa_report.json"),
        )
        if not qa["ok"]:
            raise RuntimeError(f"TEMPORAL QA GATE FAILED: {qa['failures']}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
