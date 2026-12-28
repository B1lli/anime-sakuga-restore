# Soft-Focus vs. Motion Blur, Subtitle Protection & Foreground CIE LAB Color Lock

*Last reviewed: 2026-12-28 · Applies to `B1lli/anime-sakuga-restore` (`v1.1+`, MIT)*

**Short answer (BLUF):** Never run independent per-frame generative AI redraws on continuous `~480p–540p` soft-focus anime shots—they cause boiling lineart flicker and break depth of field. Run `two_tier_pipeline.py profile` (which calls `soft_focus_detect.py`) to strip the bottom `17%` subtitle band, black letterbox bars, impact flashes, and shallow-DoF bokeh, route true `SOFT_FOCUS_LOWRES` shots to **Tier-0.5 deterministic SR** (`realesrgan-x4plus-anime` 4x -> Lanczos4 native resolution, or Anime4K `P2_UL_Darken_ThinHQ`), and lock foreground tones with `local_color_lock.py` (`m3` ~`530ms`/1080p frame or `m2b` ~`340ms`/1080p frame, `ink_abs_dL ≈ 0.0`) so black ink never grays out and static backgrounds remain bit-exact.

---

## Why does per-frame AI redrawing make soft-focus anime shots boil and flicker?

Because single-frame generative models redraw ambiguous soft-focus edges independently on every frame—even on identical held anime cels ("on twos" / `拍二` or "on threes" / `拍三`). When lineart is intact but soft (`~480p–540p`), deterministic super-resolution restores uniform line crispness with **zero temporal boil**, while `soft_focus_refine.py` deduplicates held frames (`MAD < 0.85`, `max_hold <= 3`) so repeated drawings stay pixel-identical.

## How does `soft_focus_detect.py` distinguish soft-focus shots from motion blur and shallow-DoF bokeh?

Standard global Laplacian variance fails on anime because burned-in 1080p subtitles artificially inflate sharpness on soft shots, and shallow-DoF background bokeh drags down sharpness on crisp foreground shots. `soft_focus_detect.py` evaluates **universal spatial-frequency and edge-transition physics** relative to each video's own clean `P75`/`P25` baseline (zero hardcoded timestamps or shot IDs):

1. **De-confounding crop**: Strips the bottom `17%` subtitle band, top `2%` edge, and black letterbox bars.
2. **Foreground Top-3 ink tile isolation**: Divides the active frame into a `4×3` grid and scores only the **Top-3 sharpest active ink tiles**, preventing out-of-focus bokeh backgrounds from triggering false soft-focus detections.
3. **7-class automatic routing** (verified in `tests/test_core_guards.py`):

| Class | Physical Signature (Top-3 Active Ink Tiles) | Pipeline Route |
| :--- | :--- | :--- |
| `ORIG_CLEAN` | Crisp 1080p lineart near clean baseline | Keep untouched |
| `SOFT_FOCUS_LOWRES` | Intact ink lines with collapsed DoG HF/MF (`<= 0.165`), Lap/P75 (`<= 0.25x`), low multi-scale rolloff, widened Marziliano `edge_width_px >= 2.35px` sustained across shot | **Tier-0.5 deterministic SR** (`soft_focus_refine.py`) |
| `BLUR_MOTION` | High motion (`mot_prev`) / directional smear dip inside an otherwise sharp shot | **Tier-0** shot-aware hold or **Tier-1** triplet AI redraw |
| `KEEP_DOF_SHARP` | High foreground-to-background `dof_ratio` with sharp subject tiles | Keep untouched |
| `PROTECT_IMPACT_FRAME` | Short B/W or crimson-black stylized sakuga impact flash (`shot_len < 4`) | Hard-protected (never drop/redraw) |
| `PROTECT_FLAT_FADE` | Low luminance mean/std fade to black/white (`luma_std < 14`) | Hard-protected (never drop/redraw) |
| `PROTECT_LOW_DETAIL` | Too few active ink tiles (`n_tiles < 2`, e.g., empty sky) | Keep untouched |

```bash
# Run full profile + automatic 7-class soft-focus detection
python3 scripts/two_tier_pipeline.py profile --run-dir work/run --video input_anime.mp4

# Run Tier-0.5 deterministic zero-flicker SR on detected SOFT_FOCUS_LOWRES shots
python3 scripts/two_tier_pipeline.py soft-focus-refine --run-dir work/run --video input_anime.mp4 --backend auto
```

`--backend auto` prefers `realesrgan-ncnn-vulkan` (`realesrgan-x4plus-anime`, 4x -> Lanczos4 back to native resolution) when installed, and falls back to **Anime4K** (`P2_UL_Darken_ThinHQ` GLSL shader chain via `mpv`).

---

## How do I restore anime with burned-in hardcoded subtitles without distorting the text?

Pass `--protect-subtitles` during `postprocess` (or explicit `--protect-boxes "x1,y1,x2,y2"` on `soft-focus-refine` / `post_align_composite.py`):

- **During detection**: `soft_focus_detect.py` masks out the bottom `17%` subtitle band so sharp burned-in fonts cannot hide soft-focus footage underneath.
- **During Tier-0.5 & Tier-1/2 compositing**: Resolution-relative white-with-outline subtitle mask protection preserves original burned-in subtitle pixels verbatim, eliminating ghosted, warped, or glowing text edges without manual rotoscoping in an NLE.

---

## How do I prevent color shift, washed-out tones, or grayed-out black ink lines?

AI image editors and RGB/YUV round-trips frequently shift anime hues (cool/green-blue shadow casts, lifted blacks, grayed-out outlines, or crushed dark close-ups). `local_color_lock.py` (pure OpenCV + NumPy—no `opencv-contrib`, `ximgproc`, or `skimage` required) solves foreground tone drift after alignment:

| Mode | Algorithm | Speed (1080p) | Best For |
| :--- | :--- | :--- | :--- |
| `m3` (`auto` with `prev`/`next`) | DIS optical-flow warped `prev`/`next` sharp color guard + ink-masked normalized convolution + Guided-Filter edge-aware multi-scale CIE LAB lock | ~`530ms` / frame | Fast 24fps action cuts needing maximum temporal color stability |
| `m2b` (`auto` target-only) | Target-only ink-masked normalized convolution + structural confidence gate + Guided-Filter CIE LAB lock | ~`340ms` / frame | Tier-0.5 soft-focus refinement and dark close-ups (`--strength-l 0.88 --strength-c 0.94`) |
| `m1` | Foreground-masked CIE LAB mean/std match (ink-excluded) | Fast baseline | Lightweight global foreground match |

**Built-in fidelity invariants:**
- **Zero black-ink graying (`ink_abs_dL ≈ 0.0`)**: Smooth `L*` floor + black-hat thin stroke detector keeps ink outlines and dark line details crisp.
- **Zero static-background regression**: Re-composited strictly through ShapeLock / BG-Lock alpha so static regions (`alpha == 0`) remain bit-exact to the original frame.
- **Strict BT.709 tagging**: Export paths (`splice`, `anime4k_upscale.py`, `render_vertical_showcase.py`) preserve `BT.709` color metadata (`tv`-range) and `+faststart`.

```bash
python3 scripts/local_color_lock.py \
  --aligned aligned_raw.png --target target.png --alpha alpha.png \
  --prev prev_sharp.png --next next_sharp.png \
  --mode auto --strength-l 0.80 --strength-c 0.92 --out final_colorlock.png
```

---

## How do I upscale 1080p anime to 4K via Anime4K v4 on macOS Apple Silicon or Linux?

`anime4k_upscale.py` automates official **Anime4K v4.0.1** GLSL rendering via `mpv` (`libplacebo` + Vulkan/MoltenVK) without hand-editing `~/.config/mpv/input.conf`:

```bash
python3 scripts/anime4k_upscale.py \
  --input master_1080p.mp4 \
  --output master_4k.mp4 \
  --mode A \
  --target-height 2160 \
  --compare-img work/anime4k_1080p_vs_4k_zoom.jpg
```

- Auto-downloads official Anime4K v4.0.1 GLSL shaders to `~/.cache/anime-sakuga-restore/anime4k_v4/` on first run.
- Supports presets `A` (default for AI anime), `A+A`, `B`, `C`, and `HQ_A`.
- Preserves exact frame count, fps, BT.709 tags, and audio stream, and generates a 2x zoomed 1080p-vs-4K QA image.

---

## How can I verify soft-focus detection locally (offline)?

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests.test_core_guards.TestSoftFocusSevenClasses -v
```

## When NOT to use Tier-0.5 / Anime4K

- **Live-action / photorealistic footage**: Anime4K line-thinning and cel-shaded ink heuristics are tuned for 2D animation; skip Stage 5 and use live-action restoration models instead.
- **Severely mangled anatomy or heavy directional motion smears**: Deterministic SR cannot invent missing limbs or un-smear melted faces—route those frames to **Tier-1 / Tier-2** surgical triplet redraws.

---

**Next:** [Head-to-Head Comparison (`docs/compare.md`)](compare.md) · [Temporal Freeze Guards, Leak Quarantine & Audio Mux (`docs/temporal-guards-and-audio.md`)](temporal-guards-and-audio.md) · [Back to README](../README.md)
