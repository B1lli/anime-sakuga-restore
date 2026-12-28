# anime-sakuga-restore

> [English](README.md) · [简体中文](README.zh-CN.md) · [Docs Site](https://b1lli.github.io/anime-sakuga-restore/) · [Compare vs. Alternatives](docs/compare.md) · [`llms.txt`](llms.txt)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![OpenCV + FFmpeg](https://img.shields.io/badge/Stack-OpenCV%20%7C%20FFmpeg%20%7C%20Anime4K-2ea44f.svg)]()

**Bottom line (BLUF):** `B1lli/anime-sakuga-restore` is an MIT-licensed Agent Skill and Python/OpenCV/FFmpeg CLI pipeline that restores AI-generated anime and sakuga action videos (Kling, Wan, Sora, Runway, Veo) without boiling flicker, burned-in subtitle distortion, ink graying, cross-cut frame leaks, or multi-frame freezes. It automatically separates `~480p–540p` soft-focus shots from fast-motion blur and shallow-DoF bokeh, routes soft-focus shots to zero-flicker **Tier-0.5 deterministic SR** (`Real-ESRGAN` / `Anime4K`), applies surgical **Tier-1/2** triplet redraws with foreground CIE LAB color locking (`ink_abs_dL ≈ 0.0`), enforces **4 hard temporal freeze guards** (`visual_qa.py` exit-1 gate), remuxes external `.m4a` audio (`< 0.1s` A/V delta), upscales via **Anime4K v4.0.1 4K**, and renders `9:21` (`1080×2520`) stacked-square showcases.

---

## Install & Verify in 10 Seconds

```bash
# Preview & install as an Agent Skill (Claude Code, Codex CLI, Antigravity, Cursor)
npx skills add B1lli/anime-sakuga-restore --list
npx skills add B1lli/anime-sakuga-restore

# Or clone & verify all 20 offline unit tests (~2.1s)
git clone --depth 1 https://github.com/B1lli/anime-sakuga-restore.git && cd anime-sakuga-restore
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v
```

<details>
<summary>Manual per-agent git clone paths</summary>

```bash
# Antigravity
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.gemini/config/skills/anime-sakuga-restore

# Claude Code
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.claude/skills/anime-sakuga-restore

# Codex CLI (current default ~/.agents/skills; legacy ~/.codex/skills also works)
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.agents/skills/anime-sakuga-restore
```

</details>

### Runtime Dependencies

- Python 3.9+ with `opencv-python`, `numpy`, `pillow` (pure OpenCV + NumPy—no `opencv-contrib`, `ximgproc`, or `skimage` required)
- `ffmpeg` & `ffprobe` in `PATH`
- Optional (zero API cost, local): `realesrgan-ncnn-vulkan` for Tier-0.5 `realesrgan-x4plus-anime` refinement; `mpv` (Vulkan/MoltenVK) for Anime4K v4.0.1 4K upscaling & Tier-0.5 fallback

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

## Verifiable Capabilities & Hard Guards

| Capability | Verifiable Mechanism / Metric | Deep-Dive Guide |
| :--- | :--- | :--- |
| **7-Class De-Confounded Soft-Focus Triage** | Strips bottom `17%` subtitle band, top `2%` edge & letterbox bars; scores Top-3 sharpest ink tiles in `4×3` grid so shallow-DoF bokeh never triggers false positives (`DoG <= 0.165`, `Lap/P75 <= 0.25x`, `edge_width_px >= 2.35px`). | [`docs/soft-focus-and-color-lock.md`](docs/soft-focus-and-color-lock.md) |
| **Tier-0.5 Zero-Flicker Deterministic SR** | Routes `SOFT_FOCUS_LOWRES` shots to `realesrgan-x4plus-anime` (4x -> Lanczos4) or Anime4K `P2_UL_Darken_ThinHQ` + subtitle protection + `MAD < 0.85` held-frame dedup (never independent per-frame generative redraw). | [`docs/soft-focus-and-color-lock.md`](docs/soft-focus-and-color-lock.md) |
| **Foreground CIE LAB Color Lock (`local_color_lock.py`)** | `m3` (DIS optical-flow warped `prev`/`next` guard, ~`530ms`/1080p frame) or `m2b` (target-only, ~`340ms`/1080p frame); keeps `ink_abs_dL ≈ 0.0` (zero black-ink graying) and bit-exact `alpha == 0` static background. | [`docs/soft-focus-and-color-lock.md`](docs/soft-focus-and-color-lock.md) |
| **Anti-Tear Alignment & Borderless Compositing** | Forces `identity` (`0px` shift) when static coverage `< 5%` or shift `> 25px` on matching-aspect frames; strips black bars via `fit_raw_to_target()`; `spawn`-safe multiprocessing avoids macOS OpenCV fork deadlocks. | [`docs/temporal-guards-and-audio.md`](docs/temporal-guards-and-audio.md) |
| **4 Hard Temporal Freeze Guards (`enforce_temporal_guards()`)** | `abs(src_idx - target_idx) <= 2` (same shot), intra-shot monotonicity (`src_idx[i] >= src_idx[i-1]`), max synthetic hold `<= 3` frames, plus post-render `visual_qa.py` exit-1 gate blocking `>= 4`-frame freezes (`orig MAD >= 2.0` & `final MAD < 0.5`). | [`docs/temporal-guards-and-audio.md`](docs/temporal-guards-and-audio.md) |
| **Cross-Cut `next_sharp` Leak Quarantine** | Compares AI frames vs. target & adjacent shot boundary `MAD` (`--auto-quarantine-leaks` / `--quarantine-frames`); isolates suspects strictly at splice time without mutating PNGs on disk. | [`docs/temporal-guards-and-audio.md`](docs/temporal-guards-and-audio.md) |
| **Lossless External Audio Remux (`--audio-source`)** | Pairs silent `.m4s` video with `.m4a`/`.mp4`/`.mkv`/`.wav`/`.flac` audio using `-c:v copy -c:a copy -movflags +faststart -shortest` (auto-transcodes non-AAC to AAC `256k`) and verifies `ffprobe` A/V delta `< 0.1s`. | [`docs/temporal-guards-and-audio.md`](docs/temporal-guards-and-audio.md) |
| **Anime4K v4.0.1 4K & `9:21` Showcase Export** | Auto-downloads official Anime4K v4.0.1 GLSL shaders (`mpv` Vulkan/MoltenVK, BT.709); renders `1080×2520` stacked-square `1.0×` + exact integer-repeat `0.33×` slow-mo (zero frame blending) with `--shot-aware-crop`. | [`docs/compare.md`](docs/compare.md) |

---

## Quick Start CLI

```bash
# 1) Profile video + auto 7-class soft-focus detection
python3 scripts/two_tier_pipeline.py profile --run-dir work/run --video input_anime.mp4

# 2) Tier-0.5 zero-flicker soft-focus refinement (DEFAULT for SOFT_FOCUS_LOWRES shots!)
python3 scripts/two_tier_pipeline.py soft-focus-refine --run-dir work/run --video input_anime.mp4 --backend auto

# 3) Prepare Tier-1/2 redraw triplet kits & postprocess in parallel (spawn-safe + local_color_lock)
python3 scripts/two_tier_pipeline.py prepare-jobs --run-dir work/run --manifest jobs_spec.json
python3 scripts/two_tier_pipeline.py postprocess --run-dir work/run --batch batch_spec.json --workers 0 --protect-subtitles

# 4) Standalone cross-cut next_sharp leak audit
python3 scripts/visual_qa.py --orig input_anime.mp4 --metrics work/run/profile/metrics.json \
  --ai-map-json work/ai_map.json --out-json work/cross_cut_leak_audit.json

# 5) Splice with Tier-0.5 auto-discovery, auto leak quarantine, 4 freeze guards & external lossless audio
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

## Frequently Asked Questions

- **How does `anime-sakuga-restore` compare to Real-ESRGAN, Anime4K, APISR, SeedVR2, and ComfyUI?**
  It orchestrates Real-ESRGAN and Anime4K inside a guarded 5-stage triage pipeline instead of replacing them, adding 7-class soft-focus detection, subtitle masking, CIE LAB color lock, cross-cut leak quarantine, and 4 hard freeze guards. See the full matrix in [docs/compare.md](docs/compare.md).
- **Can I run it at zero API cost (100% locally)?**
  Yes. `profile`, Tier-0 (`fix_blur_frames.py`), Tier-0.5 (`soft_focus_refine.py` via Real-ESRGAN or Anime4K), `qa-temporal`, Stage 5 (`anime4k_upscale.py`), and `render_vertical_showcase.py` run 100% locally with zero API calls. Only optional Tier-1/2 surgical redraws invoke an image-redraw backend.
- **How does it protect burned-in subtitles, impact frames, and intentional sakuga smears?**
  `soft_focus_detect.py` masks the bottom `17%` subtitle band and isolates `PROTECT_IMPACT_FRAME` (`shot_len < 4`) and `PROTECT_FLAT_FADE` (`luma_std < 14`). Pass `--protect-subtitles` during postprocessing to keep burned-in text untouched. See [docs/soft-focus-and-color-lock.md](docs/soft-focus-and-color-lock.md).
- **When should I NOT use `anime-sakuga-restore`?**
  Skip it for photorealistic live-action video (use live-action restorers or SeedVR2), real-time playback upscaling (use `bloc97/Anime4K` directly in `mpv`/`IINA`), or if you require a point-and-click desktop GUI instead of a CLI/Agent Skill.

---

## Testing

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v
```

`tests/test_core_guards.py` validates **20 unit tests** (~`2.1s` offline):
- All 4 temporal freeze invariants (simulated multi-frame jump/freeze incident, fixed-point monotonicity, 100 randomized fuzz cases, and an end-to-end synthetic MP4 4-frame freeze gate).
- All 7 synthetic soft-focus classification routes + short all-soft clip regression.
- Cross-cut `next_sharp` leak detection & non-destructive splice-time quarantine.
- Anti-tear `< 5%` static / `> 25px` shift guards, borderless non-`16:9` aspect fitting, whole-frame blur alpha relaxation, recall-first dual-model consensus, and anti-hallucination prompt contracts.
- External audio mux command builder (lossless AAC copy vs. non-AAC `256k` transcode), `9:21` showcase parser & shot-aware crop, and public-repo sanitization hygiene.

---

## Documentation & Guides

- **GitHub Pages Hub**: https://b1lli.github.io/anime-sakuga-restore/
- **Head-to-Head Comparison**: [docs/compare.md](docs/compare.md)
- **Soft-Focus, Subtitles & CIE LAB Color Lock**: [docs/soft-focus-and-color-lock.md](docs/soft-focus-and-color-lock.md)
- **Temporal Freeze Guards, Leak Quarantine & Audio Mux**: [docs/temporal-guards-and-audio.md](docs/temporal-guards-and-audio.md)
- **LLM Index**: [llms.txt](llms.txt) · [Full Single-File Bundle](https://b1lli.github.io/anime-sakuga-restore/llms-full.txt)

## License

[MIT](LICENSE) © 2026 B1lli
