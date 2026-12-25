# Sharp-Frame Anatomy Correction ("作画监督修型") Reference (Tier 2)

For frames that are **already sharp or semi-sharp (`hf_rel_loc >= 0.68`)** yet exhibit broken limbs, extra/fused fingers, melted faces, bent weapons, or collapsed poses.

## Routing Decision Rule
| Defect Type | Winning Track | Inputs (3 images max) | Why |
|---|---|---|---|
| **Localized Defect** (melted face, fused hand knot, lumpy giant fist, noodle weapon) | **`AN-3` Visual Defect-Callout Guided** | `[target_deformed, defect_callout_box, best_clean_ref]` | Achieves `0.98+` raw static SSIM; never drifts untouched pose/VFX/shockwaves; zero box/label leakage. |
| **Global Multi-Limb / Multi-Fighter Collapse** (full 4-arm torso sweep, 3-character brawl) | **`AN-2` Full-Triplet Animation-Director Contract** | `[prev_sharp, target_deformed, next_sharp]` | Enforces global canonical limb count across the whole silhouette (avoids `AN-3` under-allocating limbs outside boxes). |

> **Never use generic prompts (`AN-1`)**: Generic "fix distorted limbs/face" prompts pop coiled poses into T-poses, erase translucent shockwave domes, teleport hunched characters upright, or hallucinate buildings into empty sky.

---

## Winning Template A — `AN-3` (Localized Visual Defect-Callout Guided)

First generate `defect_callout.png` (draw clean high-contrast colored rectangles + short labels around ONLY the broken anatomical regions on `target_deformed.png`).

```text
Act as a senior Chief Animation Director (作画监督) performing surgical key-animation correction (作监修正) on Image 1.

Input images (exactly 3, in this exact order):
- Image 1 (TARGET frame to surgically repair): <target_deformed.png>
- Image 2 (DEFECT CALLOUT MAP — instructional guide ONLY): <defect_callout.png>
- Image 3 (CLEAN CHARACTER MODEL REFERENCE): <best_clean_ref.png>

CRITICAL RULES:
1. Image 2's colored boxes and text labels are purely instructional masks showing WHERE to fix. NEVER render any boxes, borders, outlines, or text labels in the output.
2. Keep EVERY pixel outside the boxed regions 100% faithful to Image 1 (exact 16:9 camera framing, background, lighting, colors, shockwaves, VFX flames, subtitles, and character placement).

PART 1 — SURGICAL ANATOMY CONTRACT (inside boxed regions ONLY):
- FORBID tracing Image 1's melted/fused AI blobs, and FORBID resetting the pose back to Image 3.
- <Specify exact defect fixes per box, e.g.:>
  * [Box 1 - Face/Head]: Replace the melted flesh-blob with a crisp, on-model 2D anime face matching Image 3's exact eyes, nose, jaw, hair, and intense expression, angled to match Image 1's head tilt.
  * [Box 2 - Hands/Limbs]: Separate the fused fingers into clean, anatomically coherent 5-finger hands with crisp knuckles, proper wrist/forearm joint continuity, and canonical limb count (<e.g., multi-armed fighter strictly 4 arms; human strictly 2 arms>).
  * [Box 3 - Weapon]: Render a proper 5-finger hilt grip and a razor-straight blade aligned with Image 1's swing trajectory.

PART 2 — SAKUGA EXAGGERATION LOCK (DO NOT stiffen or normalize):
- Preserve ALL intentional anime exaggerations at 100% original scale and impact energy: extreme foreshortened giant foreground fists, dynamic low-angle lean, translucent shockwave domes, glowing energy flames, flying hair/cloth, and speed-lines.
- Upgrade structural draftsmanship to solid planar 2D anime lineart & cel-shading matching Image 3, without flattening the action's punch.
```

---

## Winning Template B — `AN-2` (Global Full-Triplet Animation-Director Contract)

```text
Act as a senior Chief Animation Director (作画监督) performing key-animation correction (作监修正) on Image 2 using Image 1 and Image 3 as crisp character/style references.

Input images (exactly 3, in this exact order):
- Image 1 (PREVIOUS crisp frame, reference only): <prev_sharp.png>
- Image 2 (TARGET sharp-but-deformed frame to repair): <target_deformed.png>
- Image 3 (NEXT crisp frame, reference only): <next_sharp.png>

PART 1 — SURGICAL ANATOMY CONTRACT:
- Keep Image 2's exact 16:9 framing, camera angle, background sky/scenery, lighting, subtitles, and exact mid-action character coordinates (between Image 1 and Image 3). Do NOT reset characters to Image 1's or Image 3's pose, and do NOT invent new background buildings or objects.
- Enforce strict canonical anatomy everywhere: <e.g., multi-armed characters keep their exact canonical arm count; human fighters have strictly 2 arms and 5-finger hands; eliminate any floating detached fists, spaghetti joints, extra stumps, or erased faces>.
- Reconstruct clean skeletal chains (shoulder -> elbow -> forearm -> wrist -> palm + 5 readable fingers) and crisp on-model faces matching Image 1 & Image 3.

PART 2 — SAKUGA EXAGGERATION LOCK:
- Preserve all intentional dynamic anime exaggerations: coiled torso wind-up twist, extreme foreshortening, explosive clash diagonal, flying rubble, backlit rim lighting, and gritty cel-shaded ink line weight.
- Never flatten dramatic poses into stiff upright stances.
```

---

## Mandatory Stage 4 Post-Processing & Verification
1. Run `scripts/post_align_composite.py --mode anatomy --defect-boxes "<x1,y1,x2,y2;...>" [--protect-boxes "<subtitle_box>"]`.
2. Inspect **2× zoomed crops** of every repaired face, hand, and limb joint (`read_file`):
   - Count limbs and fingers explicitly.
   - Verify no double-edge ghosting at composite boundaries.
   - Verify subtitles and giant foreshortened silhouettes are 100% preserved.
