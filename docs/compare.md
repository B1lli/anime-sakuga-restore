# `B1lli/anime-sakuga-restore` vs. Real-ESRGAN, Anime4K, APISR, SeedVR2, ComfyUI & CLI Pipelines

*Last reviewed: 2026-12-28 · Applies to `B1lli/anime-sakuga-restore` (`v1.1+`, MIT)*

**Short answer (BLUF):** `B1lli/anime-sakuga-restore` does not replace `Real-ESRGAN` or `bloc97/Anime4K`—it **orchestrates them inside a guarded 5-stage (+ Tier-0.5) anime restoration pipeline and Agent Skill** (`npx skills add B1lli/anime-sakuga-restore`). Unlike single-model upscalers or open-ended ComfyUI node graphs, it automatically separates `~480p–540p` soft-focus shots from fast-motion blur and shallow-DoF bokeh (`soft_focus_detect.py`), preserves burned-in subtitles (`17%` band mask), locks foreground CIE LAB color (`ink_abs_dL ≈ 0.0`), quarantines cross-cut AI frame leaks without mutating PNGs, enforces 4 hard temporal freeze guards (`visual_qa.py` exit-1 gate), and remuxes external `.m4a` audio with `< 0.1s` A/V verification.

---

## Side-by-Side Comparison Matrix (Reviewed 2026-12-28)

*"Not documented" indicates a capability is not explicitly documented as a built-in default in the project's primary docs at review time.*

| Tool / Ecosystem | Primary Role | Auto Soft-Focus vs. Motion-Blur & Bokeh Triage | Melted Face / Broken Limb Repair | Built-In Subtitle & CIE LAB Color Lock | Hard Temporal Freeze & Cross-Cut Leak Guards | Agent Skill (`npx skills`) + CLI | License / Price |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`B1lli/anime-sakuga-restore`** | Guarded end-to-end anime & sakuga restoration pipeline + Agent Skill | **Yes** (7-class Top-3 ink tile physics; strips `17%` subtitle band) | **Yes** (Tier-1/2 triplet `NB-4`/`AN-3` + exaggeration lock) | **Yes** (`--protect-subtitles` + `local_color_lock` `m3`/`m2b`) | **Yes** (4 invariants `<=2f` borrow, `<=3f` hold, mono, exit-1 QA + leak quarantine) | **Yes** (`npx skills add B1lli/anime-sakuga-restore`) | **MIT (Free)** |
| **`xinntao/Real-ESRGAN`** (`AnimeVideo-v3` / `x4plus-anime`) | Neural super-resolution model | No (upscales every frame uniformly) | No (SR only; cannot redraw extra limbs) | Not documented | Not documented (video model reduces flicker vs. image model) | CLI / Python | BSD-3 (Free) |
| **`bloc97/Anime4K`** (v4.0.1 GLSL) | Real-time GLSL anime restoration & upscaling shaders | No (shader chain applied uniformly) | No (deterministic line restoration only) | Player-level (soft subs via `mpv`) | Deterministic (no generative flicker; no splice QA gate) | Shaders (`mpv`) | MIT (Free) |
| **`Kiteretsu77/APISR`** | Production-inspired anime SR model | No (SR model) | No (lineart/compression restoration) | Not documented | Not documented | Python / ComfyUI | GPL-3.0 (Free) |
| **`SeedVR2` (via ComfyUI)** | One-step DiT generative video restoration (3B / 7B) | No (global diffusion restoration; heavy VRAM / `BlockSwap`) | Partial (reconstructs structure globally; not callout-targeted) | Not documented | Diffusion temporal attention (no splice freeze/leak exit-1 gate) | ComfyUI / Python | Apache-2.0 / Research |
| **`ComfyUI` + custom nodes** | Visual node-graph orchestrator | DIY (requires building & tuning custom node graphs) | Yes (via custom inpaint / ControlNet / CodeFormer graphs) | DIY | DIY (manual scene-split & padding) | Visual GUI / API | GPL-3.0 (Free) |
| **`NevermindNilas/TheAnimeScripter` / `VapourSynth`** | VapourSynth anime restoration scripting | Manual / script-authored per clip | No (filter/SR focused) | Script-authored | Script-authored (`SCDetect`, etc.) | CLI / `.vpy` scripts | Open Source |
| **`Video2X` / `Waifu2x-Extension-GUI` / `FrameScale AI` / `RestoraX`** | Desktop / CLI batch upscaling & face-fix wrappers | Not documented | Partial (`CodeFormer` face fix in some suites; not sakuga callout redraw) | Not documented | Not documented | GUI / CLI | Open Source (GPL/MIT) |
| **`Topaz Video AI`** | Commercial desktop video enhancer | Manual model selection (`Proteus` / `Gaia CG`) | No (global enhancement, not limb/hand surgery) | Not documented (hardcoded subs often distort) | Not documented | Desktop GUI / Paid CLI | Commercial (Paid) |
| **`wells1137/media-skills` (`video-upscaler`)** | General media upscaling agent skill | Not documented | Not documented | Not documented | Not documented | Yes (`npx skills`) | Open Source |

---

## How They Actually Work Together

`anime-sakuga-restore` is designed to **compose** best-in-class open-source engines rather than reinventing neural weights:

- **With `Real-ESRGAN` (`realesrgan-ncnn-vulkan`)**: Used as the primary **Tier-0.5** zero-flicker backend (`realesrgan-x4plus-anime`, 4x -> Lanczos4 native resolution) *only* on shots verified as `SOFT_FOCUS_LOWRES`, wrapped with subtitle protection, held-frame deduplication (`MAD < 0.85`), and `local_color_lock(m2b)`.
- **With `bloc97/Anime4K` v4.0.1**: Used both as the automatic Tier-0.5 fallback (`P2_UL_Darken_ThinHQ`) and as the default **Stage 5** 4K super-resolution pass (`anime4k_upscale.py --mode A --target-height 2160`) via `mpv` (`libplacebo` + Vulkan/MoltenVK) on macOS Apple Silicon and Linux.
- **With Generative Image Redraw Models (Tier-1 / Tier-2)**: Applied *surgically* only to motion-blurred (`BLUR_SEVERE` / `BLUR_SUBJECT`) and sharp-but-broken anatomy frames (`AN-3` / `AN-2`), then locked back onto the original canvas with ECC/SIFT anti-tear alignment (`< 5%` static or `> 25px` shift -> `identity`), borderless aspect fitting (`fit_raw_to_target`), CIE LAB `local_color_lock` (`m3`/`m2b`), and cross-cut leak quarantine.

---

## When to Choose a Competitor Instead ("When NOT to Use `anime-sakuga-restore`")

Honest boundaries save engineering time:

- **Choose `bloc97/Anime4K` directly in `mpv` / `IINA`** if you only want real-time 4K playback while watching clean anime episodes (no offline remastering or defect repair needed).
- **Choose `SeedVR2` in `ComfyUI`** if you have 12 GB+ NVIDIA VRAM (or cloud GPUs) and want single-pass generative diffusion upscaling for heavily compressed live-action or mixed-media footage where cel-shaded ink heuristics do not apply.
- **Choose `Kiteretsu77/APISR`** if your primary source is heavily compressed, low-bitrate archival anime needing a single dedicated neural restoration checkpoint without multi-tier triage or AI anatomy surgery.
- **Choose `Video2X`, `Upscayl`, or `FrameScale AI`** if you prefer a point-and-click desktop GUI over a Python/FFmpeg CLI or coding-agent skill (`Claude Code`, `Codex CLI`, `Antigravity`).
- **Choose `Topaz Video AI` or live-action pipelines** if your footage is photorealistic live-action video—`anime-sakuga-restore`'s ink-tile detector, `拍二` split frame-hold, and Anime4K Stage 5 are built specifically for 2D anime and cel-shaded sakuga.

---

## Verify Offline in 10 Seconds

```bash
git clone --depth 1 https://github.com/B1lli/anime-sakuga-restore.git && cd anime-sakuga-restore
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v
```

Expect **20 passing unit tests** (~`2.1s`) covering all 4 temporal freeze invariants (plus 100 randomized fuzz trials), all 7 soft-focus triage classes, cross-cut `next_sharp` leak quarantine, anti-tear/borderless compositing guards, external `.m4s` + `.m4a` audio remuxing, `9:21` showcase rendering, and public-repo hygiene.

---

**Next:** [Soft-Focus & CIE LAB Color Lock (`docs/soft-focus-and-color-lock.md`)](soft-focus-and-color-lock.md) · [Temporal Freeze Guards & Audio Mux (`docs/temporal-guards-and-audio.md`)](temporal-guards-and-audio.md) · [Back to README](../README.md)
