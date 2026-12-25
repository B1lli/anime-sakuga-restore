---
name: anime-sakuga-restore
description: >-
  End-to-end AI anime video restoration & sakuga cleanup workflow for clips generated
  or degraded by fast-motion waxy blur, soft-focus/low-resolution (~480p-540p) shots,
  multi-limb ghosting, melted faces, or deformed anatomy. Covers full-video motion and
  sharpness profiling, de-confounded automatic soft-focus detection, Tier-0.5 zero-flicker
  deterministic SR refinement, shot-aware frame-hold & adaptive decimation, surgical AI
  blur-frame redraw, animation-director ("作监修型") sharp-frame anatomy correction with
  exaggeration preservation, sub-pixel alignment + LAB color-lock + ShapeLock compositing,
  four temporal freeze guards, cross-cut next_sharp leak quarantine, lossless external
  audio remuxing, optional Anime4K 4K super-resolution, and 9:21 vertical stacked-square
  showcase rendering. Use whenever the user wants to deblur, restore, detect/sharpen
  soft-focus shots, fix broken anime limbs/faces, guard against temporal freezes, upscale
  to 4K, or render before/after comparison videos.
---

# Anime Sakuga Restoration Workflow (`anime-sakuga-restore`)

A battle-tested 5-stage (+ Tier-0.5) pipeline for restoring AI-generated anime and action video artifacts while preserving original framing, camera continuity, audio-video sync, and intentional artistic exaggeration.

> **Core Principle**: Visual inspection (`read_file` on contact sheets and 2× detail zooms) drives every threshold and redraw decision. Never run blind heuristics or trust raw image-generator outputs without sub-pixel alignment, color locking, cross-cut leak auditing, and temporal freeze QA.

---

## Stage 0 — Video Profiling & Anime Detection

1. Inspect the source video with `ffprobe` (resolution, exact `r_frame_rate`, frame count, duration, color space, audio stream presence).
2. Run [analyze_video.py](./scripts/analyze_video.py) to compute per-frame sharpness (`hf_ratio`, `tenengrad`, `top4_ten`, moving-zone `mz_hf_ratio`), bidirectional motion (`motion_mad`), shot boundaries, sample frames, and **automatic de-confounded soft-focus detection** (outputs `soft_focus_report.json` + `soft_focus_timeline.jpg`; pass `--skip-soft-focus` to opt out).
3. **Anime Detection & Optional Anime4K Prompt**:
   - Visually inspect 2–3 representative frames together with the script's anime heuristic (`is_anime_likely`).
   - **If the video is identified as anime / 2D cel-shaded animation**, ask the user whether they want to run **optional Anime4K 4K super-resolution** (e.g., Mode A for AI anime restoration + 4K upscale, or Mode C+A for already sharp 1080p lineart -> 4K) at the end of optimization. Do NOT silently run Anime4K on a new task unless requested.

---

## Stage 1 — Visual Calibration & Defect Triage

Extract labeled multi-frame contact sheets (severe dips, sustained low-HF bursts, and borderline frames around `hf_rel_loc` `0.65–0.80`) and inspect them visually:

- **3-Way Automatic Defect Triage (NEVER confuse Soft-Focus with Motion Blur!)**:

| Defect Class | Physical Signature (De-Confounded Top-3 Subject Tiles) | Route |
|---|---|---|
| **Motion / Broken Blur** (`BLUR_SEVERE` / `BLUR_SUBJECT` / `BLUR_MOTION`) | High motion/smear or localized dip inside a sharp shot; broken/ghosted anatomy | **Tier 0** (hold) or **Tier 1** (AI redraw) |
| **Soft-Focus / Low-Res** (`SOFT_FOCUS_LOWRES`) | Intact ink lines, ~480p–540p softness: collapsed DoG HF/MF (`<=0.165`) & Lap/P75 (`<=0.25x`), low multi-scale rolloff, widened Marziliano `edge_width_px >= 2.35px` (sustained across shot) | **Tier 0.5** Zero-Flicker Deterministic SR (`soft_focus_refine.py`; NEVER independent per-frame AI redraw!) |
| **Impact / Fade / DoF-Sharp / Clean** (`PROTECT_*`, `KEEP_DOF_SHARP`, `ORIG_CLEAN`) | B/W or crimson-black impact flash, flat fade, sharp foreground with bokeh background, or crisp 1080p lineart | **Keep untouched** |

- **De-Confounded Soft-Focus Detection ([soft_focus_detect.py](./scripts/soft_focus_detect.py))**: Strips bottom `17%` subtitle band (prevents razor-sharp hard subtitles from masking soft footage), top `2%` edge + black letterbox bars, filters impact/fade frames purely from pixels, and isolates the Top-3 sharpest active ink tiles in a `4×3` grid (prevents shallow-DoF background bokeh from triggering false positives).
  ```bash
  python3 scripts/soft_focus_detect.py --video input_anime.mp4 --out-json work/soft_focus_report.json --timeline-img work/soft_focus_timeline.jpg
  ```
- **Sharp-but-anatomically-broken frames (`hf_rel_loc >= 0.70`)**: Passed blur detection, yet exhibit melted faces, fused/extra limbs, garbled hands, or noodle weapons. Route to Tier 2 ("作监修型").
- **Protected frames (NEVER drop/replace)**: Shot start frames (`is_cut`), dark/fade frames (`luma_std < 14`), 1–3 frame sakuga impact flashes (`shot_len < 4`), and subtitle text regions (`--protect-box`).
- **Optional Full-Film Dual-Model Vision Triage**: When heuristic thresholds miss sustained mid-motion blurs (e.g., long whip-pan fights where local median HF drops), tile all frames into 4×4 labeled contact sheets and run parallel dual-model vision auditing on a remote worker for high severe-blur recall with near-zero impact-frame false positives.

---

## Stage 2 — Tier 0: Fast Shot-Aware Frame-Hold & Adaptive Decimation (Zero API Cost)

Use for fast full-video cleanup or anime-style crispness (`拍二` / `拍三` cadence):

```bash
python3 scripts/fix_blur_frames.py \
  --video input_anime.mp4 \
  --metrics work/metrics.json \
  --out-dir work/tier0_out \
  --mode split \
  --hf-loc 0.70 --combo 0.70 --mot 10.0 --max-hold 3
```

- `--mode split` (default for 24fps): Turns 2-frame blur dips `[S0, B1, B2, S3]` into even `2+2` anime `拍二` (`[S0, S0, S3, S3]`) instead of lurchy `3+1`. Use `--mode prev` if strict backward-only fill is required.
- Guarantees: `cross_cut_errors == 0`, `max_actual_hold <= 3`, exact original frame count & duration, plus automatic `before_after_verify.jpg` and 1.0×/0.5× side-by-side comparison reel.

---

## Stage 2.5 — Tier 0.5: Zero-Flicker Deterministic Soft-Focus Refinement

Use on `SOFT_FOCUS_LOWRES` shots detected by `soft_focus_detect.py` / `profile` (intact lines rendered soft like 480p–540p). Generative per-frame AI redraws boil/flicker on `拍二`/`拍三` shots and alter DoF; use deterministic backends instead:

```bash
python3 scripts/soft_focus_refine.py \
  --video input_anime.mp4 \
  --soft-focus-report work/soft_focus_report.json \
  --out-dir work/soft_focus_refined \
  --backend auto
```

- `--backend auto|realesrgan|anime4k`: Prefers **`realesrgan`** (`realesrgan-x4plus-anime` 4× -> Lanczos4 native res) when installed, else falls back cleanly to **`anime4k`** (`P2_UL_Darken_ThinHQ` shader chain via `mpv`).
- **Built-in Safeguards**: Resolution-relative white-with-outline subtitle mask preservation, `local_color_lock` (`m2b`) anti-drift lock, same-shot `拍二`/`拍三` duplicate-frame deduplication (`MAD < 0.85`, `max_hold <= 3`), and strict same-frame `src_idx == i` temporal guard compliance.

---

## Stage 3 — Tier 1: Surgical Blur-Frame AI Redraw

Read [prompts_blur_redraw.md](./references/prompts_blur_redraw.md) before invoking the generator.

1. **Prepare Triplet Kit**: Run [prepare_redraw_kit.py](./scripts/prepare_redraw_kit.py) for target frame(s) to extract lossless `prev_sharp.png`, `target_blur.png`, `next_sharp.png`, `motion_mask.png`, and `motion_overlay.png`.
2. **Generate with Triplet Temporal Conditioning**:
   - **Barrier-Free Sliding-Window Scheduler ([batch_redraw_workflow.py](./scripts/batch_redraw_workflow.py))**: Starts at `C* = 8` (AIMD bounds `[3, 12]`), refills immediately on completion, retries transient `503`/`429`/`TIMEOUT` with jittered exponential backoff + AIMD MD (`max(3, cur // 2)`) / AI (`+1`), and circuit-breaks immediately on multi-hour rolling quota `429` dumping remaining jobs to `rework_queue.json`.
   - **Decoupled 3-Phase SOP**: *Phase A1* (Gen) -> *Phase A2* (`two_tier_pipeline.py postprocess --workers 0`, multi-core `ProcessPoolExecutor`) -> *Phase B* (one-shot batched visual QA on `postprocess_qa_2x_board.jpg`) -> *Phase C* (targeted rework via `rework_from`).
   - **Dual-Engine Routing**: Use `batch_redraw_workflow.py` for complex multi-limb topology and tight pixel lock, or `scripts/gpt_image_pool.py` (isolated per-worker `CODEX_HOME` multi-profile sharding via `--acct-dirs`) for high-resolution full-film batches (`--jpeg-q 90` to shrink uploads 8–10×).
   - **Anti-Pose-Leak Contract (Mandatory)**: Explicitly instruct the generator to NEVER insert characters, heads, or limbs from Image 1/3 absent in Image 2. For empty whip-pan bridge frames, pass `--target-only-frames <idx,...>`.
   - **Default Winner (`NB-4`)**: `[prev_sharp, target_blur, next_sharp]` — lock framing/pose strictly to Image 2, borrow lineart identity from Images 1 & 3, and apply subtle hand-drawn anime directional motion streaks on fast edges.
   - **Full-Frame Debris Fallback (`NB-2`)**: Crisp sakuga restoration when the entire frame is chaotic shattering debris/particles.
3. **Mandatory Post-Processing (`--mode blur`)**: Run [post_align_composite.py](./scripts/post_align_composite.py) in `blur` mode (static `ECC/SIFT` sub-pixel alignment + CIE LAB color/exposure lock + deblur-gain-aware ShapeLock composite).
4. **Foreground Local Color Lock ([local_color_lock.py](./scripts/local_color_lock.py))**:
   ```bash
   python3 scripts/local_color_lock.py \
     --aligned aligned_raw.png --target target.png --alpha alpha.png \
     --prev prev_sharp.png --next next_sharp.png \
     --mode auto --out final_colorlock.png
   ```
   - `mode=auto` selects `m3` (DIS optical-flow warped `prev/next` sharp color guard + ink-masked multi-scale CIE LAB lock + Guided Filter) when `prev/next` are provided, else `m2b` (target-only). Zero HF blur, zero black-ink graying, bit-exact `alpha==0` static background lock.

---

## Stage 4 — Tier 2: Sharp-but-Broken Anatomy Correction ("作监修型")

Read [prompts_anatomy_director.md](./references/prompts_anatomy_director.md) for templates and routing.

- **Localized Defects** (melted face, fused fingers, giant fist, bent weapon) -> **`AN-3`** (`[target_deformed, defect_callout_box, best_clean_ref]`).
- **Global Multi-Limb / Multi-Fighter Collapses** -> **`AN-2`** (`[prev_sharp, target_deformed, next_sharp]`).
- **Post-Processing**: Run [post_align_composite.py](./scripts/post_align_composite.py) in `anatomy` mode (+ `--protect-box` for subtitles), then optionally [local_color_lock.py](./scripts/local_color_lock.py). Inspect **2× zoomed crops** of every repaired face, hand, and joint.

---

## Stage 4.5 — Optional Directional Vector Motion Blur (RSMB-Level)

When restored `0°` frames look slightly pasted inside fast 24fps cuts, apply occlusion-gated centered bidirectional optical-flow directional streaks via [vector_motion_blur.py](./scripts/vector_motion_blur.py) (default `--shutter 135 --samples 25 --kernel cosine --method dis_ultra_occ --anti-bleed 0.88 --outer-trail 0.70 --focal-box "x1,y1,x2,y2"`).

---

## Stage 5 — Optional Anime4K Super-Resolution (Anime Only)

Read [anime4k_presets.md](./references/anime4k_presets.md) for mode selection.

```bash
python3 scripts/anime4k_upscale.py \
  --input optimized_video.mp4 \
  --output optimized_video_4k_anime4k.mp4 \
  --mode A \
  --target-height 2160 \
  --compare-img work/anime4k_1080p_vs_4k_zoom.jpg
```

- Auto-downloads official Anime4K v4.0.1 GLSL shaders to `~/.cache/anime-sakuga-restore/anime4k_v4/` on first run.
- GPU rendering via `mpv` (`libplacebo` + Vulkan/MoltenVK) preserving exact frame count, fps, BT.709 color tags, and original audio.

---

## Temporal Guards, Cross-Cut Leak Quarantine & External Audio Remux

Every splice path (`pipeline_core.py`, `fix_blur_frames.py`, `two_tier_pipeline.py splice`, and `postprocess_and_assemble_remote.py`) enforces **4 Hard Temporal Invariants** (via `enforce_temporal_guards()` fixed-point loop) to prevent multi-frame freezes and time-jumps:

1. **Max Borrow Distance**: `abs(src_idx - target_idx) <= max_fallback_dist` (default **`2`**) and same `shot_id`; wider gaps revert to original frame `target_idx`.
2. **Intra-Shot Monotonicity**: `src_idx[i] >= src_idx[i-1]` within every shot (re-checked after hold capping to prevent jitter).
3. **Max Synthetic Hold**: Identical resolved `src_idx` repeats at most `max_hold` (default **`3`**) consecutive frames; the 4th frame reverts to original frame `i`.
4. **Post-Render Full-Film Freeze/Jump Gate**: `visual_qa.py` scans orig vs final frame-by-frame and **FAILs (exit 1)** on any pipeline-introduced `>=4`-frame freeze (`orig MAD >= 2.0` & `final MAD < 0.5`), `max_abs_offset > 2`, cross-cut, or backwards jump.

### Cross-Cut `next_sharp` Leak Scan & Safe Quarantine (`visual_qa.py`)

AI generators occasionally leak an adjacent shot's composition (`next_sharp` / `prev_sharp`) across a hard cut. Detect and isolate them **strictly at splice time** (zero mutation of raw or composited PNGs on disk):

```bash
# Standalone cross-cut leak audit (compares AI frame vs target MAD and neighbor-shot MAD)
python3 scripts/visual_qa.py --orig input_anime.mp4 --metrics work/metrics.json \
  --ai-map-json work/ai_map.json --leak-mad-th 28.0 --leak-ratio-th 0.85 \
  --out-json work/cross_cut_leak_audit.json

# Quarantine suspected keys safely during splice (either explicit or automatic)
python3 scripts/two_tier_pipeline.py splice --run-dir work/run --video input_anime.mp4 \
  --from-postprocess work/run/postprocess/postprocess_manifest.json \
  --auto-quarantine-leaks --quarantine-frames "120,340"
```

### External Lossless Audio Remux (`--audio-source`)

When the source video is a silent stream (e.g., `.m4s`) and audio lives in a separate `.m4a` or media container:

```bash
python3 scripts/two_tier_pipeline.py splice --run-dir work/run --video input_video_silent.m4s \
  --audio-source source_audio.m4a --output master_with_audio.mp4
```

- Validates input duration alignment before muxing (override with `--allow-audio-trim`).
- Uses `-c:v copy -c:a copy -movflags +faststart -shortest` for AAC tracks, or automatically transcodes non-AAC tracks to `-c:a aac -b:a 256k`.
- Re-probes final output with `ffprobe` and verifies A/V duration difference is strictly **`< 0.1s`**.

---

## 9:21 Stacked-Square Vertical Showcase Renderer (`render_vertical_showcase.py`)

Generate mobile-friendly `1080×2520` (`9:21`) stacked-square before/after videos (1.0× real-time with audio + 1.0s card + exact integer-repeat 0.33× slow-mo with zero frame blending, BT.709 tv-range, `+faststart`):

```bash
python3 scripts/render_vertical_showcase.py \
  --orig input_anime.mp4 \
  --enhanced master_4k_anime4k.mp4 \
  --start-sec 10 --end-sec 20 \
  --audio source_audio.m4a \
  --out-1x showcase_1x_9x21.mp4 \
  --out-slowmo showcase_slowmo_9x21.mp4 \
  --title "Anime Restoration · 10s–20s" \
  --subtitle "Frame-by-frame cleanup · Zero-freeze guard · Anime4K 4K" \
  --shot-aware-crop
```

- Auto-discovers CJK/Latin fonts across macOS, Linux, and Windows (plus `fc-match` fallback).
- `--shot-aware-crop` detects shot boundaries and locks one steady motion/ink-salient square window per shot (zero jitter); override via `--crop-segments-json`.

---

## Unified Production CLI (`scripts/two_tier_pipeline.py`)

| Subcommand | Purpose |
|---|---|
| `profile` | Full-video analysis, anime detection, auto soft-focus detection, Tier-0/0.5/1/2 triage |
| `soft-focus-detect` | Standalone de-confounded multi-signal soft-focus / low-res scanner |
| `soft-focus-refine` | Tier-0.5 deterministic zero-flicker SR (`auto\|realesrgan\|anime4k`) |
| `prepare-jobs` | Single-pass lossless triplet kit extraction + `NB-4`/`NB-2`/`AN-3`/`AN-2` prompts |
| `postprocess` | Multi-core alignment + CIE LAB color lock + `blur`/`anatomy` composite + QA board |
| `splice` | Streaming master render (`T2 > T1 > T0.5 > T0 > Orig`), `--quarantine-frames` / `--auto-quarantine-leaks`, `--audio-source`, Temporal QA gate |
| `qa-temporal` | Standalone post-render freeze & jump gate (exit 1 on introduced `>=4f` freezes / jumps) |
| `upscale` | Official Anime4K v4.0.1 GPU super-resolution via `mpv` + 1:1 4K zoom compare |
| `compare` | Side-by-side 1.0× + 0.35× showcase reel with color-coded tier badges |
| `status` | Inspect checkpointed stage statuses in `<run_dir>/pipeline_state.json` |

---

## Stage 6 — Final Verification & Delivery Checklist

1. `ffprobe` confirms exact frame count, fps, resolution, duration parity, BT.709 tags, `+faststart`, and `< 0.1s` A/V delta.
2. **Temporal Integrity Gate PASS** (`temporal_qa_report.json`): `introduced_freeze_count == 0`, `max_abs_offset <= 2`, `mono_violations == 0`, `cross_cut_violations == 0`, `max_syn_run <= 3`.
3. **Cross-Cut Leak Audit PASS**: all suspected `next_sharp`/`prev_sharp` leaks quarantined strictly at splice time without mutating raw generated PNGs.
4. For Tier 1/2 redraws: 2× zoom QA board verified visually (`static_ssim`, `static_mad`).
5. For Anime4K: `anime4k_1080p_vs_4k_zoom.jpg` verified visually showing crisp lineart without ringing.
6. Feedback, issues, and feature requests: https://github.com/B1lli/anime-sakuga-restore/issues
