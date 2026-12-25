#!/usr/bin/env python3
"""
Prompt routing and template generator for Tier-1 (blur redraw) and Tier-2 (anatomy director).
Strictly synchronized with references/prompts_blur_redraw.md and references/prompts_anatomy_director.md.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def route_tier1(frame_metrics: Dict[str, Any], debris: bool = False, target_only: bool = False, override: Optional[str] = None) -> str:
    if override in ("NB-4", "NB-2", "NB-TAR"):
        return override
    if target_only:
        return "NB-TAR"
    if debris:
        return "NB-2"
    mad = float(frame_metrics.get("motion_mad", 0.0))
    p90 = float(frame_metrics.get("motion_p90", 0.0))
    hf_loc = float(frame_metrics.get("hf_rel_loc", 1.0))
    # Full-frame chaotic debris / shattering smear heuristic
    if mad >= 32.0 and p90 >= 95.0 and hf_loc < 0.50:
        return "NB-2"
    return "NB-4"


def route_tier2(callout_boxes: Optional[List[Dict[str, Any]]] = None, override: Optional[str] = None) -> str:
    if override in ("AN-3", "AN-2"):
        return override
    if callout_boxes and len(callout_boxes) > 0:
        return "AN-3"
    return "AN-2"


def render_prompt(
    route: str,
    image_names: List[str],
    canonical_notes: str = "",
    defect_notes: str = "",
    callout_boxes: Optional[List[Dict[str, Any]]] = None,
) -> str:
    img1 = image_names[0] if len(image_names) > 0 else "image1.png"
    img2 = image_names[1] if len(image_names) > 1 else "image2.png"
    img3 = image_names[2] if len(image_names) > 2 else "image3.png"

    canonical_clause = (
        canonical_notes.strip()
        if canonical_notes.strip()
        else "Maintain strict canonical limb and finger counts (human fighters strictly 2 arms and 5-finger hands; multi-armed characters keep their exact canonical arm count); eliminate floating detached fists, extra stumps, spaghetti joints, or melted faces."
    )

    fidelity_lock_clause = (
        "- STRICT ANTI-HALLUCINATION & COUNT LOCK: Do NOT invent or add earrings, piercings, jewelry, accessories, "
        "extra tattoos, stray hair strands, extra sweat drops, duplicate characters/heads, or changed expressions "
        "that are NOT visibly present in Image 2.\n"
        "- DARK-SHADOW & SUBTITLE FIDELITY: Keep dark shadows, charred clothing, and blood/skin midtones at the "
        "exact same brightness and soft smoky transition as Image 2 (do NOT crush dark areas into pure black chunks). "
        "If burned-in subtitles exist in Image 2, preserve them verbatim in place; add NO subtitle if absent.\n"
    )

    if route == "NB-TAR":
        extra = f"\n- Extra shot guidance: {defect_notes.strip()}" if defect_notes.strip() else ""
        return (
            "Generate an edited 16:9 widescreen anime frame sharpening ONLY what is actually visible in Image 1 "
            "(target-only mode for empty whip-pan bridge frames or standalone close-up lineart refinement).\n\n"
            f"Input image (exactly 1): {img1}\n\n"
            "Exact editing instructions:\n"
            "- Preserve the exact framing, camera angle, background bokeh, lighting, color grade, and motion direction of Image 1.\n"
            "- Do NOT invent, add, or hallucinate any characters, duplicate heads, limbs, faces, earrings, piercings, accessories, extra tattoos, stray hair strands, or silhouettes absent from Image 1.\n"
            "- Keep dark shadows, charred surfaces, and blood/skin tones at the EXACT same brightness and soft smoky transition as Image 1 — do NOT crush dark areas into pure black chunks.\n"
            "- Upgrade soft/waxy AI artifacts into crisp 2D anime ink lineart (or clean directional speed streaks on whip-pan bridges). Keep subtitles verbatim if present; add NO subtitle if absent.\n"
            "- Zero zoom drift, zero crop, exact exposure and hue match to Image 1."
            f"{extra}\n"
        )

    if route == "NB-4":
        extra = f"\n- Extra shot guidance: {defect_notes.strip()}" if defect_notes.strip() else ""
        return (
            "Generate an edited 16:9 widescreen anime frame by surgically restoring Image 2 using Image 1 and Image 3 as crisp character/style reference sheets, combining crisp character ink lineart with subtle natural anime directional motion streaks.\n\n"
            "Input images (exactly 3, in this exact order):\n"
            f"- Image 1 (PREVIOUS crisp frame, reference only): {img1}\n"
            f"- Image 2 (TARGET blurry frame to restore): {img2}\n"
            f"- Image 3 (NEXT crisp frame, reference only): {img3}\n\n"
            "Exact editing instructions:\n"
            "- Re-render ONLY the exact moment, camera framing, background geometry, lighting, color grade, and character pose/positions of Image 2 in 16:9 widescreen. Keep every non-distorted region and overall silhouette locked to Image 2; do NOT copy Image 1's or Image 3's pose.\n"
            "- Use Image 1 and Image 3 strictly as character-sheet and lineart-sharpness references for exact faces, eyes, hair, tattoos, clothing, and gritty 2D ink line weight.\n"
            f"- Eliminate ALL AI waxy smearing, melted faces, and multi-limb double-ghosting blobs from Image 2. {canonical_clause} NEVER trace blurry double-ghost smears into extra limbs or pull absent characters from Image 1/3.\n"
            "- Render character faces, eyes, hair, and core torsos with crisp 2D anime ink lineart, while applying ONLY subtle, physically coherent hand-drawn directional motion streaks / sakuga speed-lines along the fastest-moving limb edges and flying impact debris so it splices seamlessly into 24fps animation.\n"
            f"{fidelity_lock_clause}"
            "- Zero framing shift, zero crop, exact color temperature and exposure match to Image 2; do NOT over-sharpen naturally depth-of-field or fast-pan blurred backgrounds."
            f"{extra}\n"
        )

    if route == "NB-2":
        extra = f"\n- Extra shot guidance: {defect_notes.strip()}" if defect_notes.strip() else ""
        return (
            "Generate an edited 16:9 widescreen crisp anime keyframe restoring Image 2 using Image 1 and Image 3 strictly as character and lineart sharpness references.\n\n"
            "Input images (exactly 3, in this exact order):\n"
            f"- Image 1 (PREVIOUS crisp frame): {img1}\n"
            f"- Image 2 (TARGET blurry frame to restore): {img2}\n"
            f"- Image 3 (NEXT crisp frame): {img3}\n\n"
            "Exact editing instructions:\n"
            "- Re-render the exact timestamp, camera angle, composition, lighting, and mid-motion pose of Image 2. Do NOT copy Image 1's or Image 3's pose.\n"
            f"- Replace all AI watercolor mush and waxy motion smear with clean, sharp 2D anime ink linework matching Image 1 and Image 3's exact character design, sharp debris shards, and anatomy ({canonical_clause}).\n"
            f"{fidelity_lock_clause}"
            "- Preserve out-of-focus background bokeh exactly as in Image 2; do NOT artificially sharpen distant blurred backgrounds.\n"
            "- Zero zoom drift, zero crop, exact color palette and brightness match to Image 2."
            f"{extra}\n"
        )

    if route == "AN-3":
        box_lines = []
        if callout_boxes:
            for k, item in enumerate(callout_boxes, start=1):
                lbl = item.get("label", f"DEFECT_{k}")
                bx = item.get("box", [])
                desc = item.get("desc", "Repair fused/melted anatomy cleanly inside this region while keeping exact camera angle, lighting, and scale.")
                box_lines.append(f"  * [Box {k} - {lbl} {bx}]: {desc}")
        else:
            box_lines.append("  * [Box 1 - Marked defect]: Replace melted/fused anatomy with crisp on-model 2D anime structure matching Image 3.")
        extra = f"\n- Additional director notes: {defect_notes.strip()}" if defect_notes.strip() else ""
        return (
            "Act as a senior Chief Animation Director (作画监督) performing surgical key-animation correction (作监修正) on Image 1.\n\n"
            "Input images (exactly 3, in this exact order):\n"
            f"- Image 1 (TARGET frame to surgically repair): {img1}\n"
            f"- Image 2 (DEFECT CALLOUT MAP — instructional guide ONLY): {img2}\n"
            f"- Image 3 (CLEAN CHARACTER MODEL REFERENCE): {img3}\n\n"
            "CRITICAL RULES:\n"
            "1. Image 2's colored boxes and text labels are purely instructional masks showing WHERE to fix. NEVER render any boxes, borders, outlines, or text labels in the output.\n"
            "2. Keep EVERY pixel outside the boxed regions 100% faithful to Image 1 (exact 16:9 camera framing, background, lighting, colors, shockwaves, VFX flames, subtitles, and character placement). Do NOT add unrequested earrings, piercings, jewelry, stray hair strands, or darken existing shadows.\n\n"
            "PART 1 — SURGICAL ANATOMY CONTRACT (inside boxed regions ONLY):\n"
            "- FORBID tracing Image 1's melted/fused AI blobs, and FORBID resetting the pose back to Image 3.\n"
            f"- {canonical_clause}\n"
            + "\n".join(box_lines)
            + "\n\nPART 2 — SAKUGA EXAGGERATION LOCK (DO NOT stiffen or normalize):\n"
            "- Preserve ALL intentional anime exaggerations at 100% original scale and impact energy: extreme foreshortened giant foreground fists, dynamic low-angle lean, translucent shockwave domes, glowing cursed-energy flames, flying hair/cloth, and speed-lines.\n"
            "- Upgrade structural draftsmanship to solid planar 2D anime lineart & cel-shading matching Image 3, without flattening the action's punch."
            f"{extra}\n"
        )

    if route == "AN-2":
        extra = f"\n- Additional director notes: {defect_notes.strip()}" if defect_notes.strip() else ""
        return (
            "Act as a senior Chief Animation Director (作画监督) performing key-animation correction (作监修正) on Image 2 using Image 1 and Image 3 as crisp character/style references.\n\n"
            "Input images (exactly 3, in this exact order):\n"
            f"- Image 1 (PREVIOUS crisp frame, reference only): {img1}\n"
            f"- Image 2 (TARGET sharp-but-deformed frame to repair): {img2}\n"
            f"- Image 3 (NEXT crisp frame, reference only): {img3}\n\n"
            "PART 1 — SURGICAL ANATOMY CONTRACT:\n"
            "- Keep Image 2's exact 16:9 framing, camera angle, background sky/scenery, lighting, subtitles, and exact mid-action character coordinates (between Image 1 and Image 3). Do NOT reset characters to Image 1's or Image 3's pose, and do NOT invent new background buildings or objects.\n"
            f"- Enforce strict canonical anatomy everywhere: {canonical_clause}\n"
            "- Do NOT add unrequested earrings, piercings, jewelry, accessories, extra tattoos, stray hair strands, or duplicate characters. Keep dark shadows and skin/blood midtones at Image 2's exact brightness.\n"
            "- Reconstruct clean skeletal chains (shoulder -> elbow -> forearm -> wrist -> palm + 5 readable fingers) and crisp on-model faces matching Image 1 & Image 3.\n\n"
            "PART 2 — SAKUGA EXAGGERATION LOCK:\n"
            "- Preserve all intentional dynamic anime exaggerations: coiled torso wind-up twist, extreme foreshortening, explosive clash diagonal, flying rubble, backlit rim lighting, and gritty cel-shaded ink line weight.\n"
            "- Never flatten dramatic poses into stiff upright stances."
            f"{extra}\n"
        )

    raise ValueError(f"Unsupported route: {route}")
