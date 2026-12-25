# Blur-Frame Surgical Redraw Prompt & Conditioning Reference (Tier 1)

Validated across 24fps AI-generated anime action sequences (close-quarters combat, debris punches, whip-pan city chases, and high-speed dashes).

## Conditioning & Operational Rules
- **Image Count**: Always prefer **3-image Triplet Conditioning** (`[Image 1: prev_sharp, Image 2: target_blur, Image 3: next_sharp]`). Single-frame deblurring (`NB-1`) causes off-model faces and invented poses.
- **Concurrency & Scheduling**: Never use the obsolete 2–3 call wave cap. Dispatch batches through `run_workflow` with [batch_redraw_workflow.py](../scripts/batch_redraw_workflow.py) using a **barrier-free sliding window + AIMD controller** starting at **`C* = 8`** (`min_c = 3`, `max_c = 12`). Empirically, `C = 3/6/12` produced **0 HTTP 503 errors across 22 calls** and completed **8 simultaneous images in `143.17s` (`3.353 ok_img/min`, `1.81×` vs `C=3`)** before hitting the rolling 5-hour quota pool cap (`HTTP 429 RESOURCE_EXHAUSTED`, verified by `C=1` canary).
- **Decoupled Fast-Contract SOP**: Instruct each `image-generator` worker to execute ONE direct `generate_image` call (never inspect its own output or retry internally), stage outputs into `<out_dir>/raw/`, then run `two_tier_pipeline.py postprocess --workers 0` (`3.84×` speedup on 12 cores: `22.66s -> 5.90s`) and review ALL frames once via `postprocess_qa_2x_board.jpg`. Transient `503`/`429`/`TIMEOUT` retry with jittered exponential backoff + AIMD MD (`max(3, cur // 2)`); multi-hour quota `429` circuit-breaks immediately and writes `rework_queue.json`.
- **Re-probe Note**: When running with higher rolling quota headroom, re-run `C=12, 20` and binary search to confirm whether `C*` can be raised above `8`.
- **Anti-Pose-Leak, Character-Count & Close-Up Fidelity Contract (Mandatory)**:
  - NEVER insert characters, duplicate heads, or limbs from Image 1/3 absent in Image 2 (for empty whip-pan bridge frames, always pass `--target-only-frames <idx,...>` or use route `NB-TAR`).
  - Strictly forbid hallucinating earrings, piercings, jewelry, accessories, extra tattoos, stray hair strands, extra sweat drops, or expression changes absent in Image 2.
  - **Dark-Region & Shadow Exposure Preservation**: Explicitly forbid crushing dark shadows, charred clothing, or blood/skin midtones into pure black chunks. Pair close-ups with `local_color_lock(mode="m2b", strength_l=0.88, strength_c=0.94)` (keeps `ink_abs_dL ≈ 0.0` and prevents shadow jumps across consecutive frames).
  - **Subtitle Lock**: Preserve burned-in subtitles verbatim (add NO subtitle if absent), and pass `--protect-subtitles` during postprocessing.
- **Recall-First Blur Triage & Whole-Frame Alpha**: When using dual vision models, apply `resolve_dual_model_consensus(..., recall_first=True)` so borderline `BLUR_SUBJECT`/`BLUR_MODERATE` frames are not silently overruled by a single `CLEAN` vote while `IMPACT_FRAME_KEEP` and `PROTECT_FLAT_FADE` stay strictly protected. For whole-frame blur or low-static frames (`static_mask < 5%`), `post_align_composite.py` forces `identity` alignment (preventing border tearing) and relaxes `alpha_blur_mode` to accept high sharpness-gain regions (`alpha_coverage ≈ 0.96–1.00`).
- **Mild Aspect-Ratio Mismatch Guard**: If the generator returns slightly non-`16:9` dimensions (e.g., `1717×916`), `fit_raw_to_target()` strips artificial black bars and chooses the higher-SSIM borderless fit (direct resize vs centered cover-crop), rejecting warp candidates that introduce black borders.
- **Post-Processing Mandatory & Linux `spawn` Stability**: Raw generator outputs drift by `0.7–3.0px` and shift exposure slightly. Always pass raw outputs through `scripts/post_align_composite.py --mode blur` (or `scripts/two_tier_pipeline.py postprocess --workers 0`, which runs `local_color_lock` automatically using `multiprocessing` `spawn` context + `cv2.setNumThreads(1)` to prevent OpenCV+fork `BrokenProcessPool` deadlocks).

---

## Winning Template 1 — `NB-4` (Default: Triplet + Subtle Natural Anime Motion Streaks)

Best for 75%+ of fast-motion blur frames (close-ups, CQC, multi-limb ghosting, lateral sprints). Restores crisp faces/torsos while keeping authentic hand-drawn 2D sakuga speed-lines so 24fps splice-back feels completely natural.

```text
Generate an edited 16:9 widescreen anime frame by surgically restoring Image 2 using Image 1 and Image 3 as crisp character/style reference sheets, combining crisp character ink lineart with subtle natural anime directional motion streaks.

Input images (exactly 3, in this exact order):
- Image 1 (PREVIOUS crisp frame, reference only): <prev_sharp.png>
- Image 2 (TARGET blurry frame to restore): <target_blur.png>
- Image 3 (NEXT crisp frame, reference only): <next_sharp.png>

Exact editing instructions:
- Re-render ONLY the exact moment, camera framing, background geometry, lighting, color grade, and character pose/positions of Image 2 in 16:9 widescreen. Keep every non-distorted region and overall silhouette locked to Image 2; do NOT copy Image 1's or Image 3's pose.
- Use Image 1 and Image 3 strictly as character-sheet and lineart-sharpness references for exact faces, eyes, hair, tattoos, clothing, and gritty 2D ink line weight.
- Eliminate ALL AI waxy smearing, melted faces, and multi-limb double-ghosting blobs from Image 2. Strictly preserve true character anatomy — NEVER trace blurry double-ghost smears into extra limbs.
- Render character faces, eyes, hair, and core torsos with crisp 2D anime ink lineart, while applying ONLY subtle, physically coherent hand-drawn directional motion streaks / sakuga speed-lines along the fastest-moving limb edges and flying impact debris so it splices seamlessly into 24fps animation.
- Zero framing shift, zero crop, exact color temperature and exposure match to Image 2; do NOT over-sharpen naturally depth-of-field or fast-pan blurred backgrounds.
```

---

## Winning Template 2 — `NB-2` (Fallback: Triplet Crisp Sakuga for Chaotic Debris / Full-Frame Smear)

Use when the entire frame is chaotic shattering glass/debris/particles (e.g., `case2_f0825_punch`) where `NB-4`'s motion-streak phrasing can loosen silhouette lock.

```text
Generate an edited 16:9 widescreen crisp anime keyframe restoring Image 2 using Image 1 and Image 3 strictly as character and lineart sharpness references.

Input images (exactly 3, in this exact order):
- Image 1 (PREVIOUS crisp frame): <prev_sharp.png>
- Image 2 (TARGET blurry frame to restore): <target_blur.png>
- Image 3 (NEXT crisp frame): <next_sharp.png>

Exact editing instructions:
- Re-render the exact timestamp, camera angle, composition, lighting, and mid-motion pose of Image 2. Do NOT copy Image 1's or Image 3's pose.
- Replace all AI watercolor mush and waxy motion smear with clean, sharp 2D anime ink linework matching Image 1 and Image 3's exact character design, canonical limb count, and sharp debris shards.
- Preserve out-of-focus background bokeh exactly as in Image 2; do NOT artificially sharpen distant blurred backgrounds.
- Zero zoom drift, zero crop, exact color palette and brightness match to Image 2.
```

---

## Diagnosed Failure Modes to Watch For in Visual Audit
1. **Ghost-Blob Over-Tracing**: On double-exposure multi-limb blur (e.g., fighter waving arms rapidly), over-strict "trace every contour of Image 2" turns ghost smears into extra solid arms -> explicitly add canonical limb count & forbid tracing ghost blobs.
2. **Blur Bleed-Back in Post-Composite**: Naive frame-diff masks leave interior holes on uniform-color skin/clothing -> solved automatically by `post_align_composite.py --mode blur` using `deblur_gain` gating.
3. **Background Over-Sharpening**: Generator sharpens intentional bokeh or fast-pan sky -> solved both in prompt and by static-mask BG-lock in `post_align_composite.py`.
