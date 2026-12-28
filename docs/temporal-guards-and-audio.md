# Temporal Freeze Guards, Cross-Cut Leak Quarantine, Lossless Audio Mux & 9:21 Showcase Export

*Last reviewed: 2026-12-28 · Applies to `B1lli/anime-sakuga-restore` (`v1.1+`, MIT)*

**Short answer (BLUF):** Every splice path in `B1lli/anime-sakuga-restore` enforces **4 hard temporal freeze guards** (`abs(src_idx - target_idx) <= 2` within the same `shot_id`, intra-shot monotonicity `src_idx[i] >= src_idx[i-1]`, max synthetic hold `<= 3` consecutive frames, and a post-render `visual_qa.py` gate that exits `1` on any pipeline-introduced `>=4`-frame freeze, out-of-window borrow, cross-cut, or backwards jump). It also quarantines cross-cut `next_sharp` AI leaks strictly at splice time without mutating PNGs, remuxes silent `.m4s` + external `.m4a` tracks with verified `< 0.1s` A/V delta, and renders `9:21` (`1080×2520`) stacked-square comparison videos with zero frame blending.

---

## How do the 4 hard temporal freeze guards prevent multi-frame freezes and backwards jumps?

Naive frame-hold deblurring and AI frame replacement scripts routinely introduce 4+ frame freezes, borrow sharp frames from 20–40 frames away (creating visible time jumps), or leak across hard shot cuts. `pipeline_core.enforce_temporal_guards()` runs a fixed-point enforcement loop across `pipeline_core.py`, `fix_blur_frames.py`, `two_tier_pipeline.py splice`, and `postprocess_and_assemble_remote.py`:

| Guard | Mathematical Invariant | Enforcement Action |
| :--- | :--- | :--- |
| **1. Max Borrow Distance** | `abs(src_idx - target_idx) <= 2` (same `shot_id`) | Wider gaps or cross-shot references revert to original frame `target_idx` |
| **2. Intra-Shot Monotonicity** | `src_idx[i] >= src_idx[i-1]` within every shot | Re-checked in fixed-point loop *after* hold capping to prevent backwards jitter |
| **3. Max Synthetic Hold** | Identical resolved `src_idx` repeats `<= 3` consecutive frames | The 4th consecutive synthetic hold reverts to original frame `i` |
| **4. Post-Render Visual QA Gate** | `visual_qa.py` compares orig vs final frame-by-frame | **Exits `1` (FAIL)** on any pipeline-introduced `>=4`-frame freeze (`orig MAD >= 2.0` & `final MAD < 0.5`), `max_abs_offset > 2`, cross-cut, or backwards jump |

```bash
# Run standalone post-render temporal freeze & jump gate
python3 scripts/two_tier_pipeline.py qa-temporal \
  --orig input_anime.mp4 \
  --final master_1080p.mp4 \
  --metrics work/run/profile/metrics.json
```

---

## How do I fix blurry 24fps sakuga fight frames "on twos" without breaking shot boundaries or impact flashes?

Use **Tier-0 shot-aware split frame-holding** (`fix_blur_frames.py --mode split`) when you want zero-API-cost cleanup that respects anime `拍二` (on-twos) cadence:

- A 2-frame blur dip `[S0, B1, B2, S3]` inside one shot becomes an even `2+2` hold `[S0, S0, S3, S3]` instead of an uneven `3+1` lurch.
- **Hard-protected frames (never dropped or replaced):** shot start frames (`is_cut`), flat dark/white fades (`luma_std < 14`), 1–3 frame sakuga impact flashes (`shot_len < 4`), and protected subtitle boxes.
- **Intentional exaggeration preservation:** Tier-2 anatomy director prompts (`AN-3` localized callout, `AN-2` triplet) explicitly preserve intentional sakuga smear exaggeration and stylized perspective while fixing melted faces, fused fingers, and broken limbs.

```bash
python3 scripts/fix_blur_frames.py \
  --video input_anime.mp4 \
  --metrics work/run/profile/metrics.json \
  --out-dir work/tier0_out \
  --mode split --hf-loc 0.70 --combo 0.70 --mot 10.0 --max-hold 3
```

---

## How do I catch cross-cut `next_sharp` leaks and prevent alignment seam tears or black bars?

### 1. Non-Destructive Cross-Cut Leak Quarantine (`visual_qa.py` + `splice`)
Triplet-conditioned AI redraws (`[prev_sharp, target, next_sharp]`) occasionally leak composition from an adjacent shot across a hard cut. `visual_qa.py` compares each AI-redrawn frame's `MAD` against its target original frame vs. neighboring shot boundary frames (`--leak-mad-th 28.0 --leak-ratio-th 0.85`). Suspects are quarantined **strictly at splice time** (`--auto-quarantine-leaks` or `--quarantine-frames "120,340"`), reverting to the original frame (and blocking `AI_INHERIT` from copying quarantined keys) **without mutating raw or composited PNGs on disk**.

### 2. Anti-Tear Alignment & Borderless Non-16:9 Fit Guards
- **Low-static / large-shift guard**: When static background coverage is `< 5%` (`--min-static-frac 0.05`) or an ECC/SIFT warp shifts `> 25px` (`--max-shift-px 25.0`) on matching-aspect frames, `post_align_composite.py` and `compositor.py` fall back to **`identity` (`0px` shift)**—eliminating blurry left/right seam tears.
- **Borderless aspect-ratio guard**: When an AI image generator returns slightly non-`16:9` dimensions or adds black bars, `fit_raw_to_target()` strips artificial letterbox bars, selects the higher-SSIM borderless fit (direct resize vs. centered cover-crop), and rejects any warp that introduces black borders.
- **macOS multiprocessing deadlock guard**: `two_tier_pipeline.py postprocess --workers 0` enforces `multiprocessing` `spawn` context + `cv2.setNumThreads(1)` to avoid OpenCV `fork()` deadlocks on macOS.

---

## How do I automate lossless external audio remuxing (`.m4s` + `.m4a`) with strict A/V sync checks?

Many web-downloaded anime streams split video (silent `.m4s`) and audio (`.m4a` / `.mp4` / `.mkv` / `.wav` / `.flac`). Pass `--audio-source` directly to `splice`:

```bash
python3 scripts/two_tier_pipeline.py splice \
  --run-dir work/run \
  --video input_video_silent.m4s \
  --from-soft-focus work/run/soft_focus/refined/soft_focus_refine_manifest.json \
  --from-postprocess work/run/postprocess/postprocess_manifest.json \
  --auto-quarantine-leaks \
  --audio-source source_audio.m4a \
  --output master_1080p.mp4
```

- Verifies input duration alignment before muxing (override explicitly with `--allow-audio-trim`).
- Uses lossless `-c:v copy -c:a copy -movflags +faststart -shortest` for AAC streams, or automatically transcodes non-AAC inputs (`opus`, `wav`, `flac`) to `-c:a aac -b:a 256k`.
- Re-probes the rendered output via `ffprobe` and enforces A/V duration delta **`< 0.1s`**.

---

## How do I render `9:21` stacked-square before/after slow-motion comparison videos?

`render_vertical_showcase.py` renders mobile-ready `1080×2520` (`9:21`) stacked-square comparison videos (`1080×1080` original on top, `1080×1080` restored on bottom, `160px` header bar):

```bash
python3 scripts/render_vertical_showcase.py \
  --orig input_anime.mp4 \
  --enhanced master_4k.mp4 \
  --start-sec 10 --end-sec 20 \
  --audio source_audio.m4a \
  --out-1x showcase_1x_9x21.mp4 \
  --out-slowmo showcase_slowmo_9x21.mp4 \
  --title "Anime Restoration · 10s–20s" \
  --shot-aware-crop
```

- Outputs `1.0×` real-time (with audio) + optional `1.0s` transition card + **exact integer-repeat `0.33×` slow-mo (`--slowmo-repeat 3`, zero frame blending)** so viewers can audit every cel line frame-by-frame.
- `--shot-aware-crop` detects shot cuts and locks one steady motion/ink-salient square crop per shot (zero pan jitter).
- Cross-platform CJK/Latin font auto-discovery (macOS, Linux, Windows, `fc-match` fallback), strict `BT.709` tv-range H.264, and `+faststart`.

---

## How can I verify all guards locally (offline)?

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v
```

`tests/test_core_guards.py` runs **20 offline unit tests** (in ~`2.1s`), including 100 randomized fuzz trials of `enforce_temporal_guards()`, an end-to-end synthetic MP4 freeze-gate test blocking a 4-frame freeze, cross-cut leak quarantine tests, AAC vs. non-AAC mux command verification, and `1080×2520` shot-aware showcase panel tests.

---

**Next:** [Head-to-Head Comparison (`docs/compare.md`)](compare.md) · [Soft-Focus & CIE LAB Color Lock (`docs/soft-focus-and-color-lock.md`)](soft-focus-and-color-lock.md) · [Back to README](../README.md)
