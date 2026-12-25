# anime-sakuga-restore

> [English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![OpenCV + FFmpeg](https://img.shields.io/badge/Stack-OpenCV%20%7C%20FFmpeg%20%7C%20Anime4K-2ea44f.svg)]()

**Battle-tested Agent Skill & CLI toolkit for restoring AI-generated anime & sakuga action videos.**

Fix fast-motion waxy blur, detect and sharpen soft-focus (`~480p–540p`) shots with zero flicker, surgically repair melted faces and broken anatomy while preserving intentional exaggeration, eliminate cross-cut `next_sharp` leaks, enforce four hard temporal freeze guards, remux external audio losslessly, upscale via Anime4K 4K, and render crisp `9:21` mobile showcase videos.

---

## Architecture

```mermaid
flowchart LR
    V["input_anime.mp4 / .m4s"] --> P["Stage 0–1: profile<br/>Motion / HF / Shot Cuts<br/>De-confounded Soft-Focus"]
    P --> T0["Tier 0: fix_blur_frames<br/>Shot-aware hold (<=3f)"]
    P --> T05["Tier 0.5: soft_focus_refine<br/>Real-ESRGAN / Anime4K<br/>Zero-flicker deterministic SR"]
    P --> T1["Tier 1: AI Blur Redraw<br/>Triplet NB-4 / NB-2"]
    P --> T2["Tier 2: Anatomy Director<br/>Callout AN-3 / Triplet AN-2"]
    T1 --> PP["Postprocess<br/>ECC/SIFT Align + LAB Color Lock<br/>+ ShapeLock Composite"]
    T2 --> PP
    PP --> Q["Cross-Cut Leak Scanner<br/>Quarantine next_sharp leaks"]
    T0 --> SP["splice (T2 > T1 > T0.5 > T0 > Orig)<br/>4 Temporal Freeze Guards<br/>+ Lossless --audio-source Mux"]
    T05 --> SP
    Q --> SP
    SP --> QA["visual_qa.py Gate<br/>Freeze / Offset / Mono / Cut"]
    QA --> UP["Optional: Anime4K 4K<br/>&amp; 9:21 Vertical Showcase"]
```

---

## What Makes It Different

- **De-Confounded Soft-Focus Detection (`soft_focus_detect.py`)**: Strips subtitle bands (`17%`), letterbox bars, impact flashes, and flat fades; isolates the Top-3 sharpest ink tiles so shallow-DoF background bokeh never triggers false positives. Routes soft-focus shots to **Tier-0.5 deterministic SR** instead of flickering per-frame AI redraws.
- **Tier-1 / Tier-2 Surgical AI Redraw + Anti-Tear & Borderless Compositing**: Triplet conditioning (`[prev_sharp, target, next_sharp]`), recall-first dual-model consensus (`resolve_dual_model_consensus`), anti-hallucination & dark-shadow exposure lock (`NB-4`/`NB-2`/`NB-TAR`/`AN-3`/`AN-2`), low-static (`< 5%`) / large-shift (`> 25px`) `identity` alignment fallback, non-`16:9` borderless `fit_raw_to_target()`, whole-frame blur alpha relaxation, `local_color_lock` (`m3`/`m2b`, `ink_abs_dL ≈ 0.0`, bit-exact `alpha==0` static background), and `spawn`-safe multi-core postprocessing.
- **Four Hard Temporal Freeze Guards (`enforce_temporal_guards()`)**:
  1. Max borrow distance `abs(src_idx - target_idx) <= 2` within the same `shot_id`.
  2. Intra-shot strict non-decreasing monotonicity (`src_idx[i] >= src_idx[i-1]`, re-checked after hold capping).
  3. Max consecutive synthetic hold `<= 3` frames (4th frame reverts to original).
  4. Post-render full-film `visual_qa.py` gate failing (exit `1`) on any pipeline-introduced `>=4`-frame freeze (`orig MAD >= 2.0` & `final MAD < 0.5`), out-of-window offset, cross-cut, or backwards jump.
- **Cross-Cut `next_sharp` Leak Scan & Safe Quarantine**: Automatically compares AI-redrawn frames against both their target original frame and adjacent shot boundary frames (`MAD` ratio + cut difference) to catch cross-shot leaks and isolate them strictly at splice time (`--quarantine-frames` / `--auto-quarantine-leaks`) — never mutating generated PNGs on disk.
- **Lossless External Audio Remux (`--audio-source`)**: Supports silent `.m4s` video sources paired with external `.m4a` / `.mp4` / `.mkv` / `.wav` / `.flac` audio tracks. Verifies duration alignment, uses `-c:v copy -c:a copy -movflags +faststart -shortest` for AAC (auto-transcodes non-AAC to AAC `256k`), and checks post-mux `ffprobe` A/V delta `< 0.1s`.
- **`9:21` (`1080×2520`) Vertical Stacked-Square Showcase Renderer (`render_vertical_showcase.py`)**: Outputs `1.0×` real-time + optional `1.0s` transition card + exact integer-repeat `0.33×` slow-mo (zero frame blending), cross-platform CJK/Latin font auto-discovery, optional `--shot-aware-crop`, strict `BT.709` tv-range, and `+faststart`.

---

## Install as an Agent Skill

```bash
# Antigravity
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.gemini/config/skills/anime-sakuga-restore

# Claude Code
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.claude/skills/anime-sakuga-restore

# Cursor / Codex CLI (copy or symlink into your skills directory)
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.codex/skills/anime-sakuga-restore
```

### Runtime Dependencies

- Python 3.9+ with `opencv-python`, `numpy`, `pillow`
- `ffmpeg` & `ffprobe` in `PATH`
- Optional: `mpv` (Vulkan/MoltenVK) for Anime4K v4.0.1 4K upscaling, `realesrgan-ncnn-vulkan` for Real-ESRGAN Tier-0.5 refinement

---

## Quick Start CLI

```bash
# 1) Profile video + auto soft-focus detection
python3 scripts/two_tier_pipeline.py profile --run-dir work/run --video input_anime.mp4

# 2) Tier-0.5 zero-flicker soft-focus refinement (DEFAULT for SOFT_FOCUS_LOWRES shots!)
#    Uses realesrgan-x4plus-anime (4x -> Lanczos4) or Anime4K P2_UL_Darken_ThinHQ
#    + subtitle protection + local_color_lock(m2b). Never use independent per-frame AI redraw!
python3 scripts/two_tier_pipeline.py soft-focus-refine --run-dir work/run --video input_anime.mp4 --backend auto

# 3) Prepare Tier-1/2 redraw triplet kits & postprocess in parallel (spawn-safe + local_color_lock)
python3 scripts/two_tier_pipeline.py prepare-jobs --run-dir work/run --manifest jobs_spec.json
python3 scripts/two_tier_pipeline.py postprocess --run-dir work/run --batch batch_spec.json --workers 0 --protect-subtitles

# 4) Standalone cross-cut next_sharp leak audit
python3 scripts/visual_qa.py --orig input_anime.mp4 --metrics work/run/profile/metrics.json \
  --ai-map-json work/ai_map.json --out-json work/cross_cut_leak_audit.json

# 5) Splice with Tier-0.5 auto-discovery, auto leak quarantine, temporal freeze guards & external lossless audio
python3 scripts/two_tier_pipeline.py splice --run-dir work/run --video input_video_silent.m4s \
  --from-soft-focus work/run/soft_focus/refined/soft_focus_refine_manifest.json \
  --from-postprocess work/run/postprocess/postprocess_manifest.json \
  --auto-quarantine-leaks --audio-source source_audio.m4a --output master_1080p.mp4

# 6) Default Anime4K Mode A 4K super-resolution (anime only)
python3 scripts/anime4k_upscale.py --input master_1080p.mp4 --output master_4k.mp4 \
  --mode A --target-height 2160 --compare-img work/anime4k_1080p_vs_4k_zoom.jpg

# 7) Render 9:21 (1080x2520) stacked-square before/after showcase videos
python3 scripts/render_vertical_showcase.py \
  --orig input_anime.mp4 --enhanced master_4k.mp4 \
  --start-sec 10 --end-sec 20 --audio source_audio.m4a \
  --out-1x showcase_1x_9x21.mp4 --out-slowmo showcase_slowmo_9x21.mp4 \
  --title "Anime Restoration · 10s–20s" --shot-aware-crop
```

---

## Testing

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v
```

`tests/test_core_guards.py` validates:
- All 4 temporal freeze invariants (including a simulated multi-frame jump/freeze incident and 100 randomized fuzz cases).
- All 7 synthetic soft-focus classification routes (`ORIG_CLEAN`, `SOFT_FOCUS_LOWRES`, `BLUR_MOTION`, `KEEP_DOF_SHARP`, `PROTECT_IMPACT_FRAME`, `PROTECT_FLAT_FADE`, `PROTECT_LOW_DETAIL`).
- Cross-cut `next_sharp` leak detection & non-destructive splice-time quarantine.
- External audio mux command builder (lossless AAC copy vs non-AAC 256k transcode) & `splice --audio-source` CLI parsing.
- `render_vertical_showcase.py` CLI parsing, cross-platform font discovery, shot-aware crop detection, and `1080×2520` panel extraction.
- Repository sanitization hygiene check (no personal paths, private IPs, tokens, or hardcoded titles).

---

## License

[MIT](LICENSE) © 2026 B1lli
