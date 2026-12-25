#!/usr/bin/env python3
"""
Core guard, soft-focus triage, cross-cut leak quarantine, external audio mux,
showcase renderer, and public-repo sanitization unit tests for anime-sakuga-restore.
"""

from __future__ import annotations

import os
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import compositor as cmp
import fix_blur_frames as fbf
import pipeline_core as pc
import post_align_composite as pac
import postprocess_and_assemble_remote as ppar
import prompt_templates as pt
import render_vertical_showcase as rvs
import soft_focus_detect as sfd
import two_tier_pipeline as ttp
import visual_qa as vqa


class TestTemporalFreezeGuards(unittest.TestCase):
    def test_simulated_42s_jump_and_hold_incident(self) -> None:
        # Simulate shot 1 (0..49) where frames 10..19 erroneously tried to borrow #45 (35f jump)
        # and frame 9 was held 5 consecutive times.
        n = 55
        shot_ids = [0] * 50 + [1] * 5
        frames = []
        for i in range(n):
            act = "T0_SHARP_HOLD" if 10 <= i <= 19 else "CLEAN"
            src_hint = 45 if 10 <= i <= 19 else (5 if 5 <= i <= 9 else i)
            frames.append({
                "idx": i,
                "shot_id": shot_ids[i],
                "action": act,
                "src_idx": src_hint,
                "final_label": "CLEAN" if i not in range(10, 20) else "BLUR_SEVERE",
            })
        resolved, resolved_src, _fb, stats = ppar.resolve_frames_with_guards(
            frames, pp_ok={}, max_dist=2, max_hold=3
        )
        src_list = [int(resolved_src[i][1]) for i in range(n)]
        self.assertLessEqual(stats["max_abs_offset"], 2)
        self.assertEqual(stats["mono_violations"], 0)
        self.assertEqual(stats["cross_cut_violations"], 0)
        self.assertLessEqual(stats["max_syn_run"], 3)
        for i in range(10, 20):
            self.assertNotEqual(src_list[i], 45)
        self.assertTrue(vqa.verify_temporal_invariants(src_list, shot_ids=shot_ids, max_fallback_dist=2, max_hold=3)["ok"])

    def test_fixed_point_monotonicity_after_hold_cap(self) -> None:
        # Classic edge case: [0, 1, 1, 1, 1, 2] capped at max_hold=3 -> index 4 reverts to 4 -> monotone valid
        raw = [0, 1, 1, 1, 1, 2]
        guarded, stats = pc.enforce_temporal_guards(raw, shot_ids=[0] * 6, max_fallback_dist=2, max_hold=3)
        self.assertEqual(stats["mono_violations"], 0)
        self.assertLessEqual(stats["max_syn_run"], 3)
        self.assertLessEqual(stats["max_abs_offset"], 2)
        self.assertEqual(guarded, [0, 1, 1, 1, 4, 5])

    def test_cross_cut_and_transitive_chain_blocked(self) -> None:
        shot_ids = [0, 0, 0, 1, 1, 1]
        raw_t0 = [0, 0, 4, 2, 4, 5]
        self.assertEqual(pc.follow_tier0_anchor(2, raw_t0, max_dist=2, shot_ids=shot_ids), 2)
        plan, summary = pc.resolve_splice_plan(6, raw_t0, tier1_map={}, tier2_map={}, shot_ids=shot_ids, max_fallback_dist=2, max_hold=3)
        self.assertEqual(summary["temporal_guard"]["cross_cut_violations"], 0)
        self.assertEqual(plan[2]["src_idx"], 2)
        self.assertEqual(plan[3]["src_idx"], 3)

    def test_build_replacement_maps_both_modules(self) -> None:
        frames = [
            {"idx": i, "shot_id": 0 if i < 20 else 1, "hf_ratio": 0.4 if i % 5 else 0.1, "tenengrad": 500.0, "mz_hf_ratio": 0.3}
            for i in range(30)
        ]
        flagged = [i in set(range(4, 16)) | {19, 20, 21} for i in range(30)]
        for mode in ("split", "prev"):
            m1, _ = pc.build_replacement_map(frames, flagged, mode=mode, max_hold=3, max_fallback_dist=2)
            m2, _ = fbf.build_replacement_map(frames, flagged, mode=mode, max_hold=3, max_fallback_dist=2)
            self.assertTrue(pc.verify_temporal_invariants(m1, [f["shot_id"] for f in frames], 2, 3)["ok"])
            self.assertTrue(pc.verify_temporal_invariants(m2, [f["shot_id"] for f in frames], 2, 3)["ok"])

    def test_randomized_fuzz_100_trials(self) -> None:
        rng = random.Random(42)
        for _ in range(100):
            n = rng.randint(10, 40)
            cuts = sorted(rng.sample(range(1, n), k=rng.randint(0, 3)))
            shot_ids = []
            sid = 0
            for i in range(n):
                if i in cuts:
                    sid += 1
                shot_ids.append(sid)
            raw = [max(0, min(n - 1, i + rng.randint(-6, 6))) for i in range(n)]
            guarded, stats = pc.enforce_temporal_guards(raw, shot_ids=shot_ids, max_fallback_dist=2, max_hold=3)
            self.assertTrue(pc.verify_temporal_invariants(guarded, shot_ids=shot_ids, max_fallback_dist=2, max_hold=3)["ok"])
            self.assertEqual(stats["cross_cut_violations"], 0)
            self.assertEqual(stats["mono_violations"], 0)

    def test_end_to_end_freeze_gate_blocks_4f_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig_p = Path(td) / "orig.mp4"
            bad_p = Path(td) / "bad.mp4"
            good_p = Path(td) / "good.mp4"
            w, h, n = 160, 90, 16
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            wo = cv2.VideoWriter(str(orig_p), fourcc, 24.0, (w, h))
            wb = cv2.VideoWriter(str(bad_p), fourcc, 24.0, (w, h))
            wg = cv2.VideoWriter(str(good_p), fourcc, 24.0, (w, h))
            frames = []
            for i in range(n):
                im = np.zeros((h, w, 3), dtype=np.uint8)
                x = 12 + i * 8
                cv2.rectangle(im, (x, 20), (x + 28, 70), (220, 220, 220), -1)
                frames.append(im)
                wo.write(im)
                wg.write(frames[4] if i in (5, 6) else im)  # 3f hold total (#4,#5,#6) -> legal
                wb.write(frames[4] if i in (5, 6, 7) else im)  # 4f freeze (#4,#5,#6,#7) -> BLOCKED
            wo.release()
            wb.release()
            wg.release()
            rep_bad = vqa.audit_temporal_integrity(orig_p, bad_p, max_fallback_dist=2, max_hold=3)
            self.assertFalse(rep_bad["ok"])
            self.assertGreaterEqual(rep_bad["freeze_scan"]["introduced_freeze_count"], 1)
            rep_good = vqa.audit_temporal_integrity(orig_p, good_p, max_fallback_dist=2, max_hold=3)
            self.assertTrue(rep_good["ok"], msg=f"Unexpected failure: {rep_good['failures']}")


class TestSoftFocusSevenClasses(unittest.TestCase):
    @staticmethod
    def _rec(idx: int, **overrides) -> dict:
        base = {
            "idx": idx,
            "ok": True,
            "n_tiles": 3,
            "luma_mean": 110.0,
            "luma_std": 45.0,
            "bw_ratio": 0.05,
            "crimson_ratio": 0.0,
            "edge_p99": 120.0,
            "subj_lap3": 16000.0,
            "subj_dog": 0.34,
            "subj_roll3": 0.40,
            "subj_roll1": 0.38,
            "subj_ew": 1.65,
            "subj_coh": 0.25,
            "dof_ratio": 1.5,
            "mot_prev": 3.0,
            "hist_corr_prev": 0.99,
            "frame_mad_prev": 2.0,
        }
        base.update(overrides)
        return base

    def test_all_seven_classes_detected(self) -> None:
        records = []
        shot_ids = []
        idx = 0
        # 0: ORIG_CLEAN (6 frames)
        for _ in range(6):
            records.append(self._rec(idx))
            shot_ids.append(0)
            idx += 1
        # 1: SOFT_FOCUS_LOWRES (6 frames)
        for _ in range(6):
            records.append(self._rec(idx, subj_lap3=1800.0, subj_dog=0.11, subj_roll3=0.22, subj_roll1=0.20, subj_ew=2.85, mot_prev=2.5))
            shot_ids.append(1)
            idx += 1
        # 2: BLUR_MOTION (6 frames inside sharp shot with strong directional smear dip)
        for k in range(6):
            if k == 3:
                records.append(self._rec(idx, subj_lap3=2500.0, subj_dog=0.16, subj_roll3=0.33, subj_roll1=0.30, subj_ew=2.45, subj_coh=0.78, mot_prev=36.0))
            else:
                records.append(self._rec(idx))
            shot_ids.append(2)
            idx += 1
        # 3: KEEP_DOF_SHARP (6 frames with high bokeh DoF ratio)
        for _ in range(6):
            records.append(self._rec(idx, dof_ratio=12.0, subj_dog=0.30, subj_ew=1.75))
            shot_ids.append(3)
            idx += 1
        # 4: PROTECT_IMPACT_FRAME (2-frame B/W flash shot matching exact detector fields)
        for _ in range(2):
            records.append(self._rec(idx, bw_ext=0.88, mid_frac=0.08, sat_p75=20.0, luma_std=72.0, bright_frac=0.45, dark_frac=0.43, subj_lap3=3000.0, subj_dog=0.12))
            shot_ids.append(4)
            idx += 1
        # 5: PROTECT_FLAT_FADE (4 frames)
        for _ in range(4):
            records.append(self._rec(idx, luma_mean=4.0, luma_std=2.0, subj_lap3=10.0, subj_dog=0.01, subj_ew=0.0))
            shot_ids.append(5)
            idx += 1
        # 6: PROTECT_LOW_DETAIL (4 frames with insufficient active tiles)
        for _ in range(4):
            records.append(self._rec(idx, n_tiles=1, subj_ew=1.9, luma_mean=90.0, luma_std=30.0))
            shot_ids.append(6)
            idx += 1

        rep = sfd.classify_soft_focus_records(records, fps=24.0, shot_ids_override=shot_ids)
        counts = rep["summary"]["class_counts"]
        expected = {
            "ORIG_CLEAN",
            "SOFT_FOCUS_LOWRES",
            "BLUR_MOTION",
            "KEEP_DOF_SHARP",
            "PROTECT_IMPACT_FRAME",
            "PROTECT_FLAT_FADE",
            "PROTECT_LOW_DETAIL",
        }
        self.assertTrue(expected.issubset(set(counts.keys())), msg=f"Missing classes: {expected - set(counts.keys())}; got {counts}")
        self.assertEqual(rep["soft_focus_frames"], [6, 7, 8, 9, 10, 11])


class TestCrossCutLeakScanAndQuarantine(unittest.TestCase):
    def test_detects_next_sharp_leak_and_quarantines_safely(self) -> None:
        h, w = 90, 160
        dark_shot = np.full((h, w, 3), 18, dtype=np.uint8)
        cv2.circle(dark_shot, (40, 45), 18, (200, 100, 30), -1)
        bright_next_shot = np.full((h, w, 3), 235, dtype=np.uint8)
        cv2.rectangle(bright_next_shot, (90, 10), (140, 80), (40, 40, 180), -1)

        orig = {0: dark_shot, 1: dark_shot, 2: bright_next_shot, 3: bright_next_shot}
        shot_ids = [0, 0, 1, 1]
        # Frame 1 leaked bright_next_shot with tiny noise; frame 0 is clean restoration of dark_shot
        leaked_ai = np.clip(bright_next_shot.astype(np.int16) - 4, 0, 255).astype(np.uint8)
        clean_ai = np.clip(dark_shot.astype(np.int16) + 3, 0, 255).astype(np.uint8)

        rep = vqa.scan_cross_cut_leaks(orig, {0: clean_ai, 1: leaked_ai}, shot_ids=shot_ids)
        self.assertEqual(rep["suspect_count"], 1)
        self.assertEqual(rep["suspect_frames"], [1])

        t1 = {0: "/tmp/f0.png", 1: "/tmp/f1.png"}
        t2 = {1: "/tmp/f1_t2.png"}
        [ct1, ct2], removed = vqa.quarantine_frame_maps(rep["suspect_frames"], t1, t2)
        self.assertEqual(removed, [1])
        self.assertIn(0, ct1)
        self.assertNotIn(1, ct1)
        self.assertNotIn(1, ct2)

        # Remote resolver also quarantines key & blocks AI_INHERIT referencing it
        frames = [
            {"idx": 0, "shot_id": 0, "action": "T1_AI_NEEDED_KEY", "final_label": "BLUR_SEVERE"},
            {"idx": 1, "shot_id": 0, "action": "T1_AI_NEEDED_KEY", "final_label": "BLUR_SEVERE"},
            {"idx": 2, "shot_id": 0, "action": "T1_AI_NEEDED_HOLD", "ai_key": 1, "final_label": "BLUR_SEVERE"},
        ]
        res, _rsrc, _fb, _gs = ppar.resolve_frames_with_guards(
            frames, pp_ok={0: "/tmp/f0.png", 1: "/tmp/f1.png"}, max_dist=2, max_hold=3, quarantined_keys=[1]
        )
        self.assertEqual(res[1][0], "ORIG_LEAK_QUARANTINE")
        self.assertNotEqual(res[2][0], "AI_INHERIT")


class TestAudioMuxAndShowcaseCLI(unittest.TestCase):
    def test_build_audio_mux_command_aac_vs_nonaac(self) -> None:
        cmd_aac = pc.build_audio_mux_command("in.mp4", "aud.m4a", "out.mp4", audio_codec="aac")
        self.assertIn("-c:a", cmd_aac)
        self.assertEqual(cmd_aac[cmd_aac.index("-c:a") + 1], "copy")
        self.assertIn("+faststart", cmd_aac)
        self.assertIn("-shortest", cmd_aac)

        cmd_opus = pc.build_audio_mux_command("in.mp4", "aud.opus", "out.mp4", audio_codec="opus")
        self.assertEqual(cmd_opus[cmd_opus.index("-c:a") + 1], "aac")
        self.assertEqual(cmd_opus[cmd_opus.index("-b:a") + 1], "256k")

    def test_splice_cli_accepts_new_flags(self) -> None:
        parser = ttp.build_parser()
        args = parser.parse_args([
            "splice", "--run-dir", "work/run", "--video", "silent.m4s",
            "--audio-source", "track.m4a", "--quarantine-frames", "12,34",
            "--auto-quarantine-leaks", "--aac-bitrate", "256k", "--allow-audio-trim",
        ])
        self.assertEqual(args.audio_source, "track.m4a")
        self.assertEqual(args.quarantine_frames, "12,34")
        self.assertTrue(args.auto_quarantine_leaks)
        self.assertTrue(args.allow_audio_trim)

    def test_showcase_parser_fonts_and_shot_aware_crop(self) -> None:
        parser = rvs.build_parser()
        args = parser.parse_args([
            "--orig", "orig.mp4", "--enhanced", "enh.mp4",
            "--start-sec", "2.0", "--end-sec", "5.0",
            "--audio", "bgm.m4a",
            "--out-1x", "out_1x.mp4", "--out-slowmo", "out_slow.mp4",
            "--title", "Demo", "--subtitle", "Sub", "--shot-aware-crop",
        ])
        self.assertTrue(args.shot_aware_crop)
        self.assertEqual(args.audio, "bgm.m4a")
        self.assertEqual(args.slowmo_repeat, 3)

        # Cross-platform font discovery returns strings or None without raising
        fm, fl = rvs.discover_fonts()
        self.assertTrue(fm is None or os.path.isfile(fm))
        self.assertTrue(fl is None or os.path.isfile(fl))

        # Shot-aware crop splits two visually distinct colored shots cleanly
        f_left = np.full((180, 320, 3), (180, 40, 20), dtype=np.uint8)
        cv2.rectangle(f_left, (20, 40), (90, 140), (255, 255, 255), 3)
        f_right = np.full((180, 320, 3), (20, 90, 220), dtype=np.uint8)
        cv2.rectangle(f_right, (220, 40), (300, 140), (0, 0, 0), 3)
        cmap, segs = rvs.compute_shot_aware_crop_map([f_left, f_left, f_right, f_right], start_f=10)
        self.assertEqual(len(segs), 2)
        self.assertLess(cmap[10][0], cmap[12][0])

        panel = rvs.extract_square_panel(np.zeros((2160, 3840, 3), dtype=np.uint8), x0_orig=420, orig_w=1920, orig_h=1080)
        self.assertEqual(panel.shape, (1080, 1080, 3))

    def test_v11_pipeline_parity_cli_args(self) -> None:
        parser = ttp.build_parser()
        a_sf = parser.parse_args([
            "soft-focus-refine", "--run-dir", "work/run", "--video", "in.mp4",
            "--backend", "auto", "--strength-l", "0.88", "--strength-c", "0.94",
            "--protect-boxes", "10,20,100,60",
        ])
        self.assertEqual(a_sf.strength_l, 0.88)
        self.assertEqual(a_sf.strength_c, 0.94)
        self.assertEqual(a_sf.protect_boxes, "10,20,100,60")

        a_pp = parser.parse_args([
            "postprocess", "--run-dir", "work/run", "--batch", "b.json",
            "--workers", "0", "--strength-l", "0.88", "--strength-c", "0.94",
            "--protect-subtitles",
        ])
        self.assertTrue(a_pp.protect_subtitles)
        self.assertEqual(a_pp.strength_l, 0.88)

        a_sp = parser.parse_args([
            "splice", "--run-dir", "work/run", "--video", "in.mp4",
            "--from-soft-focus", "sf.json", "--auto-quarantine-leaks",
            "--audio-source", "aud.m4a", "--no-soft-focus",
        ])
        self.assertTrue(a_sp.no_soft_focus)
        self.assertEqual(a_sp.from_soft_focus, "sf.json")


class TestV26ParityGuards(unittest.TestCase):
    @staticmethod
    def _textured_frame(h: int = 180, w: int = 320) -> np.ndarray:
        img = np.full((h, w, 3), 90, dtype=np.uint8)
        cv2.rectangle(img, (40, 30), (140, 140), (200, 120, 60), -1)
        cv2.circle(img, (230, 90), 42, (60, 180, 220), -1)
        for x in range(10, w, 32):
            cv2.line(img, (x, 0), (x, h), (35, 35, 45), 2)
        for y in range(15, h, 32):
            cv2.line(img, (0, y), (w, y), (220, 220, 220), 1)
        return img

    def test_low_static_mask_forces_identity_no_tear(self) -> None:
        tgt = self._textured_frame()
        # Simulate shifted raw frame (would produce large ~60px shift if unguarded, like #0822)
        M_shift = np.float32([[1.0, 0.0, 60.0], [0.0, 1.0, 0.0]])
        raw_shifted = cv2.warpAffine(tgt, M_shift, (tgt.shape[1], tgt.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        tiny_static = np.zeros(tgt.shape[:2], dtype=np.uint8)
        tiny_static[0:4, 0:20] = 255  # < 1% static coverage

        m1, _w1, s1 = pac.estimate_alignment(raw_shifted, tgt, tiny_static)
        m2, _w2, s2 = cmp.estimate_alignment(raw_shifted, tgt, tiny_static)
        self.assertEqual(m1, "identity")
        self.assertEqual(s1, 0.0)
        self.assertEqual(m2, "identity")
        self.assertEqual(s2, 0.0)

    def test_large_shift_rejected_on_matching_aspect_frame(self) -> None:
        # Use non-periodic shapes so ECC cannot alias onto a repeated grid stripe
        rng = np.random.default_rng(7)
        tgt = np.full((180, 320, 3), 80, dtype=np.uint8)
        for _ in range(18):
            cx, cy = int(rng.integers(20, 300)), int(rng.integers(20, 160))
            rad = int(rng.integers(8, 28))
            col = tuple(int(v) for v in rng.integers(30, 245, size=3))
            cv2.circle(tgt, (cx, cy), rad, col, -1)
        M_big = np.float32([[1.0, 0.0, 48.0], [0.0, 1.0, 0.0]])
        raw_big = cv2.warpAffine(tgt, M_big, (tgt.shape[1], tgt.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        full_static = np.full(tgt.shape[:2], 255, dtype=np.uint8)

        m1, _w1, s1 = pac.estimate_alignment(raw_big, tgt, full_static, max_shift_px=25.0, aspect_diff=0.0)
        m2, _w2, s2 = cmp.estimate_alignment(raw_big, tgt, full_static, max_shift_px=25.0, aspect_diff=0.0)
        self.assertEqual(m1, "identity")
        self.assertLessEqual(s1, 25.0)
        self.assertEqual(m2, "identity")
        self.assertLessEqual(s2, 25.0)
        sane_bad, rms_bad = pac.warp_sanity(M_big.astype(np.float64), tgt.shape[1], tgt.shape[0], max_shift_px=25.0)
        self.assertFalse(sane_bad)
        self.assertGreater(rms_bad, 45.0)

    def test_non_16x9_aspect_fit_and_black_bar_guard(self) -> None:
        tgt = self._textured_frame(h=180, w=320)
        # Simulate mild wide aspect return (1717x916 scaled proportionally: ~286x153 -> 1.869 AR)
        wider = cv2.resize(tgt, (337, 180), interpolation=cv2.INTER_LANCZOS4)
        # Add artificial black letterbox bars on top/bottom
        barred = np.zeros((208, 337, 3), dtype=np.uint8)
        barred[14:194, :] = wider

        fitted, ar_diff, mode = pac.fit_raw_to_target(barred, tgt)
        self.assertEqual(fitted.shape, tgt.shape)
        self.assertGreater(ar_diff, 0.02)
        self.assertIn("bar_stripped", mode)
        self.assertFalse(pac.has_introduced_black_border(fitted, tgt))

        # Verify black-border detector catches newly added black letterbox bars
        with_black = tgt.copy()
        with_black[:16, :] = 0
        self.assertTrue(pac.has_introduced_black_border(with_black, tgt))

    def test_whole_frame_blur_alpha_relaxed_for_subject_and_moderate(self) -> None:
        sharp = self._textured_frame()
        blur = cv2.GaussianBlur(sharp, (9, 9), 2.0)
        sparse_mm = np.zeros(sharp.shape[:2], dtype=np.uint8)
        sparse_mm[80:90, 150:160] = 120  # < 1% active motion mask

        for lbl in ("BLUR_SEVERE", "BLUR_SUBJECT", "BLUR_MODERATE"):
            a1 = pac.alpha_blur_mode(sparse_mm, sharp, blur, label=lbl, static_frac=0.99)
            a2 = cmp.alpha_blur_mode(sparse_mm, sharp, blur, label=lbl, static_frac=0.99)
            self.assertGreaterEqual(float(a1.mean()), 0.95, msg=f"pac alpha too low for {lbl}")
            self.assertGreaterEqual(float(a2.mean()), 0.95, msg=f"cmp alpha too low for {lbl}")

    def test_dual_model_recall_first_consensus(self) -> None:
        self.assertEqual(pc.resolve_dual_model_consensus("BLUR_SUBJECT", "CLEAN", recall_first=True), "BLUR_SUBJECT")
        self.assertEqual(pc.resolve_dual_model_consensus("BLUR_MODERATE", "CLEAN", recall_first=True), "BLUR_MODERATE")
        self.assertEqual(pc.resolve_dual_model_consensus("BLUR_SUBJECT", "CLEAN", recall_first=False), "CLEAN")
        self.assertEqual(pc.resolve_dual_model_consensus("CLEAN", "IMPACT_FRAME_KEEP", recall_first=True), "IMPACT_FRAME_KEEP")
        self.assertEqual(pc.resolve_dual_model_consensus("BLUR_SEVERE", "BLUR_SEVERE", is_flat=True, recall_first=True), "CLEAN")
        self.assertEqual(pc.resolve_dual_model_consensus("BLUR_SUBJECT", "CLEAN", is_existing_ai=True, recall_first=True), "CLEAN")

    def test_prompt_templates_anti_hallucination_and_target_only(self) -> None:
        self.assertEqual(pt.route_tier1({}, target_only=True), "NB-TAR")
        for route in ("NB-4", "NB-2", "NB-TAR"):
            txt = pt.render_prompt(route, ["p.png", "t.png", "n.png"])
            self.assertIn("earrings", txt.lower())
            self.assertIn("pure black", txt.lower())
            self.assertIn("subtitle", txt.lower())
        an3 = pt.render_prompt("AN-3", ["t.png", "c.png", "r.png"])
        self.assertIn("earrings", an3.lower())
        an2 = pt.render_prompt("AN-2", ["p.png", "t.png", "n.png"])
        self.assertIn("earrings", an2.lower())

    def test_all_soft_short_clip_detected_with_dog_floor(self) -> None:
        # Regression test: short clip containing only soft-focus footage (raw_dog_p75 ~ 0.14)
        # must still trigger SOFT_FOCUS_LOWRES instead of being silenced by dog_rel_th * 0.25 = 0.12.
        records = [
            TestSoftFocusSevenClasses._rec(
                i, subj_lap3=1850.0, subj_dog=0.135, subj_roll3=0.20, subj_roll1=0.17, subj_ew=2.95, mot_prev=1.8
            )
            for i in range(16)
        ]
        rep = sfd.classify_soft_focus_records(records, fps=24.0, shot_ids_override=[0] * 16)
        self.assertEqual(rep["summary"]["soft_focus_shots_count"], 1)
        self.assertEqual(rep["summary"]["soft_focus_frames_count"], 16)


def _j(*parts: str) -> str:
    return "".join(parts)


class TestPublicSanitization(unittest.TestCase):
    def test_no_private_or_personal_leaks_in_repo(self) -> None:
        patterns = [
            ("users_path", re.compile(_j("/", "Users", "/", "billy"))),
            ("home_path", re.compile(_j("/", "home", "/", "b1l", "li"), re.IGNORECASE)),
            ("local_user", re.compile(_j("billy", "_m6"), re.IGNORECASE)),
            ("host_win_cpu", re.compile(_j("9800", "x3d"), re.IGNORECASE)),
            ("host_offload", re.compile(_j("offload", "-", "win"), re.IGNORECASE)),
            ("host_laptop", re.compile(_j("m4", "-", "air"), re.IGNORECASE)),
            ("gpu_tier", re.compile(_j(r"\b", "40", "90", r"\b"))),
            ("ip_192", re.compile(_j("192", r"\.", "168", r"\."))),
            ("ip_10_x", re.compile(_j("10", r"\.", "48", r"\."))),
            ("ip_198_x", re.compile(_j("198", r"\.", "18", r"\."))),
            ("local_proxy_port", re.compile(_j("17", "890"))),
            ("codex_gw", re.compile(_j("codex", "-", "gw"), re.IGNORECASE)),
            ("sandbox_key", re.compile(_j("sandbox", "-", "key"), re.IGNORECASE)),
            ("lark_ou", re.compile(_j(r"\b", "ou", "_"))),
            ("lark_oc", re.compile(_j(r"\b", "oc", "_"))),
            ("lark_om", re.compile(_j(r"\b", "om", "_"))),
            ("sk_key", re.compile(_j(r"\b", "sk", "-"))),
            ("bearer", re.compile(_j("Bear", "er "))),
            ("auth_json", re.compile(_j("auth", r"\.", "json"), re.IGNORECASE)),
            ("internal_sol", re.compile(_j("gpt-5", r"\.", "6-", "sol"), re.IGNORECASE)),
            ("internal_astra", re.compile(_j("gpt-6", r"\.", "3-", "astra"), re.IGNORECASE)),
            ("acct_himi", re.compile(_j(r"\b", "hi", "mi", r"\b"), re.IGNORECASE)),
            ("ip_title_1", re.compile(_j("咒术", "回战"))),
            ("ip_title_2", re.compile(_j("新宿", "决战"))),
            ("ip_title_3", re.compile(_j("特效", "小哥"))),
            ("old_skill", re.compile(_j("ai-video", "-", "optimize"), re.IGNORECASE)),
        ]
        hits = []
        for p in REPO_ROOT.rglob("*"):
            if ".git" in p.parts or "__pycache__" in p.parts or not p.is_file():
                continue
            if p.suffix.lower() not in (".py", ".md", ".txt", ".json", ".toml", ".yml", ".yaml", ""):
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            for label, rx in patterns:
                for m in rx.finditer(text):
                    ln = text.count("\n", 0, m.start()) + 1
                    hits.append(f"{p.relative_to(REPO_ROOT)}:L{ln} [{label}]")
        self.assertEqual(hits, [], msg="Sanitization leaks found:\n" + "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
