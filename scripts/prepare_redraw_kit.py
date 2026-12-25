#!/usr/bin/env python3
"""
Extract 1080p triplet kits (prev_sharp, target, next_sharp), soft motion_mask,
motion_overlay, triplet_ref, and optional visual defect_callout maps for AI redrawing.
"""

import argparse
import json
import os
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Prepare triplet reference kits for Tier 1/2 frame redraw.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--prev", type=int, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--next", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--callout-boxes", default="", help="Optional label:x1,y1,x2,y2;... to draw defect_callout.png")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    frames = {}
    for idx in sorted({args.prev, args.target, args.next}):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, fr = cap.read()
        if not ret:
            raise RuntimeError(f"Failed to read frame {idx}")
        frames[idx] = fr
    cap.release()

    p_fr, t_fr, n_fr = frames[args.prev], frames[args.target], frames[args.next]
    cv2.imwrite(os.path.join(args.out_dir, "prev_sharp.png"), p_fr)
    cv2.imwrite(os.path.join(args.out_dir, "target.png"), t_fr)
    cv2.imwrite(os.path.join(args.out_dir, "next_sharp.png"), n_fr)

    pg = cv2.cvtColor(p_fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tg = cv2.cvtColor(t_fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ng = cv2.cvtColor(n_fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff_s = cv2.GaussianBlur(np.maximum(np.abs(tg - pg), np.abs(tg - ng)), (0, 0), 15.0)
    hi = max(25.0, float(np.percentile(diff_s, 88)))
    lo = max(8.0, float(np.percentile(diff_s, 45)))
    mask = np.clip((diff_s - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    cv2.imwrite(os.path.join(args.out_dir, "motion_mask.png"), (mask * 255).astype(np.uint8))

    red = np.zeros_like(t_fr)
    red[:, :, 2] = 255
    overlay = (t_fr * (1 - mask[:, :, None] * 0.45) + red * (mask[:, :, None] * 0.45)).astype(np.uint8)
    cv2.imwrite(os.path.join(args.out_dir, "motion_overlay.png"), overlay)

    if args.callout_boxes:
        callout = t_fr.copy()
        colors = [(0, 255, 255), (0, 140, 255), (255, 255, 0), (255, 80, 255)]
        for k, entry in enumerate(args.callout_boxes.split(";")):
            if not entry.strip():
                continue
            label, coords = entry.split(":", 1)
            x1, y1, x2, y2 = [int(v) for v in coords.split(",")]
            col = colors[k % len(colors)]
            cv2.rectangle(callout, (x1, y1), (x2, y2), col, 5)
            cv2.putText(callout, label.strip(), (x1 + 6, max(32, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(args.out_dir, "defect_callout.png"), callout)

    print(f"Prepared triplet kit in {args.out_dir}")


if __name__ == "__main__":
    main()
