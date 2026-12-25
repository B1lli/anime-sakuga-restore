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

import fix_blur_frames as fbf
import pipeline_core as pc
import postprocess_and_assemble_remote as ppar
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
