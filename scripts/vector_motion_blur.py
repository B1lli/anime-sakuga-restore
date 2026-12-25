#!/usr/bin/env python3
"""Physical directional vector motion blur (RSMB-level) for AI-restored video frames.

Computes centered, occlusion-gated bidirectional optical flow velocity fields
V(x, y) = (vx, vy) in pixels/frame from (prev_sharp, redrawn_clean, next_sharp),
smooths them with an edge-preserving color+velocity joint bilateral filter, and
renders linear-light, shutter-angle-calibrated directional vector motion blur with:
  - strict static deadzone (0 blur when |V| < v_min)
  - speed-gated foreground anti-color-bleed
  - McGuire-inspired cylinder-tested outer sweep trails over crisp static backgrounds
  - optional soft-feathered focal/face sharpness protection
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Color space helpers (linear light integration prevents dark gray energy halos)
# ---------------------------------------------------------------------------

_SRGB_LUT_DEC = None
_SRGB_LUT_ENC = None


def _get_srgb_decode_lut() -> np.ndarray:
    global _SRGB_LUT_DEC
    if _SRGB_LUT_DEC is None:
        x = np.arange(256, dtype=np.float32) / 255.0
        _SRGB_LUT_DEC = np.where(
            x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4
        ).astype(np.float32)
    return _SRGB_LUT_DEC


def srgb_u8_to_linear(img_u8: np.ndarray) -> np.ndarray:
    lut = _get_srgb_decode_lut()
    return lut[img_u8]


def linear_to_srgb_u8(img_lin: np.ndarray) -> np.ndarray:
    x = np.clip(img_lin, 0.0, 1.0)
    srgb = np.where(
        x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055
    )
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Optical flow estimation & edge-preserving smoothing
# ---------------------------------------------------------------------------

def _create_dis(preset: str = "ultra") -> cv2.DISOpticalFlow:
    if preset == "fast":
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        dis.setUseMeanNormalization(True)
        return dis
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setUseMeanNormalization(True)
    dis.setUseSpatialPropagation(True)
    if preset == "ultra":
        dis.setFinestScale(0)
        dis.setPatchSize(8)
        dis.setPatchStride(3)
        dis.setGradientDescentIterations(30)
        dis.setVariationalRefinementIterations(10)
        dis.setVariationalRefinementAlpha(20.0)
        dis.setVariationalRefinementDelta(5.0)
        dis.setVariationalRefinementGamma(10.0)
    return dis


def _calc_pair_flow(
    src_gray: np.ndarray, dst_gray: np.ndarray, method: str
) -> np.ndarray:
    if method == "farneback":
        return cv2.calcOpticalFlowFarneback(
            src_gray,
            dst_gray,
            None,
            pyr_scale=0.5,
            levels=5,
            winsize=21,
            iterations=4,
            poly_n=7,
            poly_sigma=1.5,
            flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN,
        ).astype(np.float32)
    dis_preset = "fast" if "fast" in method else ("medium" if "medium" in method else "ultra")
    dis = _create_dis(dis_preset)
    return dis.calc(src_gray, dst_gray, None).astype(np.float32)


def _warp_array(arr: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Pull from arr at coordinates (x + flow_x, y + flow_y)."""
    h, w = flow.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )
    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]
    return cv2.remap(
        arr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def clamp_flow_magnitude(flow: np.ndarray, v_max: float) -> np.ndarray:
    if v_max <= 0:
        return flow
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    scale = np.where(mag > v_max, v_max / np.maximum(mag, 1e-6), 1.0).astype(np.float32)
    return flow * scale[..., None]


def joint_bilateral_smooth_flow(
    flow: np.ndarray,
    guide_bgr: np.ndarray,
    radius: int = 4,
    stride: int = 2,
    sigma_color: float = 18.0,
    sigma_vel: float = 10.0,
) -> np.ndarray:
    """Fast vectorized edge-preserving flow filter guided by color + velocity.

    Uses BOTH guide color similarity and flow-vector similarity ||V(q) - V(p)||
    so fast limbs do not bleed velocity onto crisp static backgrounds and
    opposing close-quarters arms do not cancel each other out.
    """
    h, w = flow.shape[:2]
    guide = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Weight L slightly more strongly for anime ink outlines
    guide[..., 0] *= 1.25
    fx0 = flow[..., 0].astype(np.float32)
    fy0 = flow[..., 1].astype(np.float32)

    inv_2c2 = 1.0 / max(2.0 * sigma_color * sigma_color, 1e-4)
    inv_2v2 = 1.0 / max(2.0 * sigma_vel * sigma_vel, 1e-4)
    sigma_s = max(radius * stride * 0.65, 1.0)
    inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s)

    pad = radius * stride
    guide_pad = cv2.copyMakeBorder(guide, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    fx_pad = cv2.copyMakeBorder(fx0, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    fy_pad = cv2.copyMakeBorder(fy0, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

    acc_x = np.zeros((h, w), dtype=np.float32)
    acc_y = np.zeros((h, w), dtype=np.float32)
    acc_w = np.zeros((h, w), dtype=np.float32)

    for dy in range(-radius, radius + 1):
        sy = dy * stride
        y0 = pad + sy
        for dx in range(-radius, radius + 1):
            sx = dx * stride
            x0 = pad + sx
            ws = math.exp(-(sx * sx + sy * sy) * inv_2s2)
            g_nbr = guide_pad[y0 : y0 + h, x0 : x0 + w]
            fx_nbr = fx_pad[y0 : y0 + h, x0 : x0 + w]
            fy_nbr = fy_pad[y0 : y0 + h, x0 : x0 + w]

            dg = g_nbr - guide
            dc2 = dg[..., 0] ** 2 + dg[..., 1] ** 2 + dg[..., 2] ** 2
            dv2 = (fx_nbr - fx0) ** 2 + (fy_nbr - fy0) ** 2

            wt = ws * np.exp(-dc2 * inv_2c2 - dv2 * inv_2v2)
            acc_x += wt * fx_nbr
            acc_y += wt * fy_nbr
            acc_w += wt

    out = np.empty_like(flow, dtype=np.float32)
    inv_w = 1.0 / np.maximum(acc_w, 1e-6)
    out[..., 0] = acc_x * inv_w
    out[..., 1] = acc_y * inv_w
    return out


def estimate_bidirectional_flow(
    prev_bgr: np.ndarray,
    clean_bgr: np.ndarray,
    next_bgr: np.ndarray,
    dt_bwd: float = 1.0,
    dt_fwd: float = 1.0,
    method: str = "dis_ultra_occ",
    work_scale: float = 0.5,
    v_max: float = 85.0,
    smooth: bool = True,
    smooth_radius: int = 3,
    smooth_stride: int = 2,
    smooth_sigma_color: float = 16.0,
    smooth_sigma_vel: float = 9.0,
    fb_tau: float = 5.0,
    photo_tau: float = 28.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray | float]]:
    """Estimate pixel-wise velocity V(x,y) = (vx, vy) in px/frame anchored on clean_bgr.

    Convention: V points in the forward temporal direction (t-1 -> t -> t+1).
      - v_fwd = flow(clean -> next) / dt_fwd
      - v_bwd = -flow(clean -> prev) / dt_bwd
      - symmetric: 0.5 * (v_fwd + v_bwd)
      - occlusion-gated ('*_occ'): weights each direction by forward-backward
        cycle consistency and photometric warp consistency, gracefully handling
        large disocclusions and asymmetric dt_bwd/dt_fwd gaps.
    """
    t0 = time.perf_counter()
    h, w = clean_bgr.shape[:2]
    dt_bwd = max(float(dt_bwd), 1e-3)
    dt_fwd = max(float(dt_fwd), 1e-3)

    if work_scale < 0.999:
        ww = max(64, int(round(w * work_scale)))
        wh = max(64, int(round(h * work_scale)))
        prev_w = cv2.resize(prev_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
        clean_w = cv2.resize(clean_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
        next_w = cv2.resize(next_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
    else:
        ww, wh = w, h
        prev_w, clean_w, next_w = prev_bgr, clean_bgr, next_bgr

    prev_g = cv2.cvtColor(prev_w, cv2.COLOR_BGR2GRAY)
    clean_g = cv2.cvtColor(clean_w, cv2.COLOR_BGR2GRAY)
    next_g = cv2.cvtColor(next_w, cv2.COLOR_BGR2GRAY)

    # Light denoise reduces high-frequency anime grain/JPEG noise during tracking
    prev_g = cv2.GaussianBlur(prev_g, (3, 3), 0.7)
    clean_g = cv2.GaussianBlur(clean_g, (3, 3), 0.7)
    next_g = cv2.GaussianBlur(next_g, (3, 3), 0.7)

    base_method = method.replace("_occ", "")
    f_cn = _calc_pair_flow(clean_g, next_g, base_method)
    f_cp = _calc_pair_flow(clean_g, prev_g, base_method)

    # Scale velocities to full-res px/frame
    sx_up = float(w) / float(ww)
    sy_up = float(h) / float(wh)

    v_fwd_w = f_cn / dt_fwd
    v_bwd_w = -f_cp / dt_bwd

    use_occ = method.endswith("_occ")
    if use_occ:
        f_nc = _calc_pair_flow(next_g, clean_g, base_method)
        f_pc = _calc_pair_flow(prev_g, clean_g, base_method)

        f_nc_w = _warp_array(f_nc, f_cn)
        f_pc_w = _warp_array(f_pc, f_cp)

        fb_fwd = np.sqrt(
            (f_cn[..., 0] + f_nc_w[..., 0]) ** 2 + (f_cn[..., 1] + f_nc_w[..., 1]) ** 2
        ) / math.sqrt(dt_fwd)
        fb_bwd = np.sqrt(
            (f_cp[..., 0] + f_pc_w[..., 0]) ** 2 + (f_cp[..., 1] + f_pc_w[..., 1]) ** 2
        ) / math.sqrt(dt_bwd)

        # Normalize fb threshold to working scale
        tau_fb_w = fb_tau * min(work_scale, 1.0)
        next_warp = _warp_array(next_g.astype(np.float32), f_cn)
        prev_warp = _warp_array(prev_g.astype(np.float32), f_cp)
        clean_f = clean_g.astype(np.float32)

        ph_fwd = np.abs(clean_f - next_warp)
        ph_bwd = np.abs(clean_f - prev_warp)

        # Slight preference for closer temporal neighbor when dt differs
        dt_bias_fwd = 1.0 / math.sqrt(dt_fwd)
        dt_bias_bwd = 1.0 / math.sqrt(dt_bwd)

        w_fwd = dt_bias_fwd * np.exp(-fb_fwd / max(tau_fb_w, 1e-3)) * np.exp(
            -ph_fwd / max(photo_tau, 1e-3)
        )
        w_bwd = dt_bias_bwd * np.exp(-fb_bwd / max(tau_fb_w, 1e-3)) * np.exp(
            -ph_bwd / max(photo_tau, 1e-3)
        )

        # When both directions agree closely, keep full weight; when both fail
        # (severe disocclusion/flash), fall back smoothly to the better-matched one
        w_sum = w_fwd + w_bwd
        low_conf = w_sum < 1e-3
        if np.any(low_conf):
            pick_fwd = (fb_fwd / max(tau_fb_w, 1e-3) + ph_fwd / max(photo_tau, 1e-3)) <= (
                fb_bwd / max(tau_fb_w, 1e-3) + ph_bwd / max(photo_tau, 1e-3)
            )
            w_fwd = np.where(low_conf, np.where(pick_fwd, 1.0, 0.0), w_fwd).astype(np.float32)
            w_bwd = np.where(low_conf, np.where(pick_fwd, 0.0, 1.0), w_bwd).astype(np.float32)
            w_sum = w_fwd + w_bwd

        flow_w = (w_fwd[..., None] * v_fwd_w + w_bwd[..., None] * v_bwd_w) / np.maximum(
            w_sum[..., None], 1e-6
        )
        conf_w = np.clip(np.maximum(w_fwd / dt_bias_fwd, w_bwd / dt_bias_bwd), 0.0, 1.0)
        fb_err_full = float(np.median(np.minimum(fb_fwd, fb_bwd)) * sx_up)
        ph_err_full = float(np.median(np.minimum(ph_fwd, ph_bwd)))
        agree_err = np.sqrt(
            (v_fwd_w[..., 0] - v_bwd_w[..., 0]) ** 2 + (v_fwd_w[..., 1] - v_bwd_w[..., 1]) ** 2
        )
        bidir_agree_med = float(np.median(agree_err) * sx_up)
    else:
        flow_w = 0.5 * (v_fwd_w + v_bwd_w)
        fb_fwd = np.zeros((wh, ww), dtype=np.float32)
        fb_bwd = np.zeros((wh, ww), dtype=np.float32)
        next_warp = _warp_array(next_g.astype(np.float32), f_cn)
        prev_warp = _warp_array(prev_g.astype(np.float32), f_cp)
        clean_f = clean_g.astype(np.float32)
        ph_fwd = np.abs(clean_f - next_warp)
        ph_bwd = np.abs(clean_f - prev_warp)
        conf_w = np.ones((wh, ww), dtype=np.float32)
        fb_err_full = -1.0
        ph_err_full = float(np.median(0.5 * (ph_fwd + ph_bwd)))
        agree_err = np.sqrt(
            (v_fwd_w[..., 0] - v_bwd_w[..., 0]) ** 2 + (v_fwd_w[..., 1] - v_bwd_w[..., 1]) ** 2
        )
        bidir_agree_med = float(np.median(agree_err) * sx_up)

    # Upsample to full resolution and convert displacement units
    if work_scale < 0.999:
        fx = cv2.resize(flow_w[..., 0], (w, h), interpolation=cv2.INTER_LINEAR) * sx_up
        fy = cv2.resize(flow_w[..., 1], (w, h), interpolation=cv2.INTER_LINEAR) * sy_up
        flow = np.dstack([fx, fy]).astype(np.float32)
        conf = cv2.resize(conf_w, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    else:
        flow = flow_w.astype(np.float32)
        conf = conf_w.astype(np.float32)

    # Smooth flow with edge-preserving color+velocity joint bilateral filter
    if smooth:
        flow = joint_bilateral_smooth_flow(
            flow,
            clean_bgr,
            radius=smooth_radius,
            stride=smooth_stride,
            sigma_color=smooth_sigma_color,
            sigma_vel=smooth_sigma_vel,
        )

    # Optional soft confidence attenuation only for wildly erratic outliers
    flow = clamp_flow_magnitude(flow, v_max)

    # Measure midpoint warp quality using final smoothed velocity (sanity check)
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Photometric warp consistency of the fused velocity scaled back by dt
    clean_full_g = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    next_full_g = cv2.cvtColor(next_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    prev_full_g = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fwd_mad = float(np.mean(np.abs(clean_full_g - _warp_array(next_full_g, flow * dt_fwd))))
    bwd_mad = float(np.mean(np.abs(clean_full_g - _warp_array(prev_full_g, -flow * dt_bwd))))

    meta: Dict[str, np.ndarray | float] = {
        "conf": conf,
        "speed": mag,
        "elapsed_ms": elapsed_ms,
        "speed_p50": float(np.percentile(mag, 50)),
        "speed_p90": float(np.percentile(mag, 90)),
        "speed_p99": float(np.percentile(mag, 99)),
        "speed_max": float(np.max(mag)),
        "fb_err_med": fb_err_full,
        "photo_err_med": ph_err_full,
        "bidir_agree_med": bidir_agree_med,
        "warp_fwd_mad": fwd_mad,
        "warp_bwd_mad": bwd_mad,
        "warp_sym_mad": min(fwd_mad, bwd_mad) if use_occ else 0.5 * (fwd_mad + bwd_mad),
        "static_frac_lt3": float(np.mean(mag < 3.0)),
    }
    return flow, meta


# ---------------------------------------------------------------------------
# Focal / face protection & McGuire tile-max neighbor velocity
# ---------------------------------------------------------------------------

def build_focal_mask(
    shape_hw: Tuple[int, int],
    focal_boxes: Optional[Sequence[Sequence[float]]],
    min_scale: float = 0.20,
    feather: float = 0.30,
) -> np.ndarray:
    """Return shutter-scale map in [min_scale, 1.0] protecting face/focal boxes.

    Each box is [x1, y1, x2, y2] in full-frame pixel coordinates. Uses a smooth
    super-elliptical feather so eyes/faces remain sharp without hard mask seams.
    """
    h, w = shape_hw
    mask = np.ones((h, w), dtype=np.float32)
    if not focal_boxes:
        return mask

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for box in focal_boxes:
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        rx = max(0.5 * (x2 - x1), 8.0)
        ry = max(0.5 * (y2 - y1), 8.0)
        # Normalized elliptical radius (1.0 at box edge)
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        inner = max(0.0, 1.0 - feather)
        outer = 1.0 + feather * 1.4
        t = np.clip((d - inner) / max(outer - inner, 1e-4), 0.0, 1.0)
        smooth_t = t * t * (3.0 - 2.0 * t)
        box_scale = min_scale + (1.0 - min_scale) * smooth_t
        mask = np.minimum(mask, box_scale.astype(np.float32))
    return mask


def compute_neighbor_max_velocity(
    flow: np.ndarray,
    tile_size: int = 16,
    dilate_tiles: int = 1,
) -> np.ndarray:
    """McGuire-style Tile-Max + 3x3 Neighborhood-Max dominant velocity field.

    Selects the single highest-speed true velocity vector per tile and expands
    across neighboring tiles WITHOUT averaging opposite vectors to zero.
    """
    h, w = flow.shape[:2]
    gh = max(1, math.ceil(h / tile_size))
    gw = max(1, math.ceil(w / tile_size))
    ph = gh * tile_size
    pw = gw * tile_size

    f_pad = cv2.copyMakeBorder(
        flow, 0, ph - h, 0, pw - w, cv2.BORDER_REPLICATE
    )
    mag_pad = f_pad[..., 0] ** 2 + f_pad[..., 1] ** 2

    # Reshape into tiles: (gh, gw, tile_size*tile_size)
    tiles_m = mag_pad.reshape(gh, tile_size, gw, tile_size).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
    tiles_x = f_pad[..., 0].reshape(gh, tile_size, gw, tile_size).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
    tiles_y = f_pad[..., 1].reshape(gh, tile_size, gw, tile_size).transpose(0, 2, 1, 3).reshape(gh, gw, -1)

    idx = np.argmax(tiles_m, axis=2)
    gi, gj = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    tx = tiles_x[gi, gj, idx]
    ty = tiles_y[gi, gj, idx]
    tm = tiles_m[gi, gj, idx]

    # Neighborhood max over (2*dilate_tiles+1)^2 tiles
    best_x = tx.copy()
    best_y = ty.copy()
    best_m = tm.copy()
    if dilate_tiles > 0:
        tx_p = cv2.copyMakeBorder(tx, dilate_tiles, dilate_tiles, dilate_tiles, dilate_tiles, cv2.BORDER_REPLICATE)
        ty_p = cv2.copyMakeBorder(ty, dilate_tiles, dilate_tiles, dilate_tiles, dilate_tiles, cv2.BORDER_REPLICATE)
        tm_p = cv2.copyMakeBorder(tm, dilate_tiles, dilate_tiles, dilate_tiles, dilate_tiles, cv2.BORDER_REPLICATE)
        for dy in range(-dilate_tiles, dilate_tiles + 1):
            for dx in range(-dilate_tiles, dilate_tiles + 1):
                if dx == 0 and dy == 0:
                    continue
                ys = dilate_tiles + dy
                xs = dilate_tiles + dx
                cm = tm_p[ys : ys + gh, xs : xs + gw]
                take = cm > best_m
                best_m = np.where(take, cm, best_m)
                best_x = np.where(take, tx_p[ys : ys + gh, xs : xs + gw], best_x)
                best_y = np.where(take, ty_p[ys : ys + gh, xs : xs + gw], best_y)

    # Repeat back to full resolution (keeps dominant vectors exact)
    ux = np.repeat(np.repeat(best_x, tile_size, axis=0), tile_size, axis=1)[:h, :w]
    uy = np.repeat(np.repeat(best_y, tile_size, axis=0), tile_size, axis=1)[:h, :w]
    return np.dstack([ux, uy]).astype(np.float32)


# ---------------------------------------------------------------------------
# RSMB-level directional vector motion blur renderer
# ---------------------------------------------------------------------------

def _shutter_kernel_weights(num_samples: int, kernel: str) -> np.ndarray:
    if num_samples <= 1:
        return np.array([1.0], dtype=np.float32)
    t = np.linspace(-0.5, 0.5, num_samples, dtype=np.float32)
    if kernel == "box":
        w = np.ones_like(t)
    elif kernel == "gaussian":
        w = np.exp(-0.5 * (t / 0.30) ** 2)
    elif kernel == "cosine":
        # Center-weighted raised cosine: crisp core silhouette + smooth fast tails
        c = np.maximum(np.cos(np.pi * t), 0.0)
        c2 = np.maximum(np.cos(0.92 * np.pi * t), 0.0)
        w = (0.25 + 0.75 * (c ** 1.6)) * (c2 ** 0.5)
    elif kernel == "hann":
        w = np.maximum(np.cos(np.pi * t), 0.0) ** 2
    else:
        raise ValueError(f"Unknown kernel: {kernel}")
    return (w / np.sum(w)).astype(np.float32)


def _smoothstep(edge0: float | np.ndarray, edge1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    """Smoothstep supporting scalar or array edges in ascending or descending order."""
    diff = np.asarray(edge1, dtype=np.float32) - np.asarray(edge0, dtype=np.float32)
    safe_diff = np.where(np.abs(diff) < 1e-6, np.where(diff >= 0.0, 1e-6, -1e-6), diff)
    t = np.clip((x - edge0) / safe_diff, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def render_vector_motion_blur(
    img_bgr: np.ndarray,
    flow: np.ndarray,
    shutter_angle: float = 135.0,
    num_samples: int = 25,
    kernel: str = "cosine",
    v_min: float = 2.5,
    v_soft: float = 5.5,
    v_max: float = 85.0,
    anti_bleed: float = 0.85,
    outer_trail: float = 0.65,
    bg_bleed_floor: float = 0.05,
    perp_tol: float = 2.6,
    linear_light: bool = True,
    focal_mask: Optional[np.ndarray] = None,
    tile_size: int = 16,
    mode: str = "rsmb_hybrid",
    return_debug: bool = False,
) -> np.ndarray | Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Render RSMB-grade pixel-wise directional vector motion blur.

    Args:
        img_bgr: Clean sharp uint8 BGR frame.
        flow: Velocity field (H, W, 2) float32 in px/frame.
        shutter_angle: Shutter angle in degrees (0 = off, 90, 135, 180, 240...).
        num_samples: Odd sample count along shutter line (15-31 recommended).
        kernel: 'cosine', 'gaussian', 'hann', or 'box'.
        v_min: Strict deadzone threshold in px/frame (0 blur below this speed).
        v_soft: Upper end of smoothstep transition out of deadzone.
        v_max: Velocity magnitude clamp in px/frame.
        anti_bleed: Strength [0..1] of speed-gated foreground anti-color-bleed.
        outer_trail: Strength [0..1] of McGuire cylinder-tested outer sweep trail
            cast by fast moving foreground onto crisp adjacent static backgrounds.
        bg_bleed_floor: Residual static background weight inside moving gather [0..1].
        perp_tol: Perpendicular distance tolerance (px) for outer-trail cylinder test.
        linear_light: Integrate in linear light (gamma decoded) for bright highlights/FX.
        focal_mask: Optional (H, W) float32 multiplier in [0..1] protecting faces.
        tile_size: Tile size for dominant-neighbor velocity expansion.
        mode: 'naive', 'gated', or 'rsmb_hybrid'.
    """
    if shutter_angle <= 0.01:
        if return_debug:
            h, w = img_bgr.shape[:2]
            z = np.zeros((h, w), dtype=np.float32)
            return img_bgr.copy(), {"deadzone_gain": z, "trail_alpha": z, "eff_blur_len": z}
        return img_bgr.copy()

    h, w = img_bgr.shape[:2]
    num_samples = max(5, int(num_samples))
    if num_samples % 2 == 0:
        num_samples += 1

    flow_c = clamp_flow_magnitude(flow.astype(np.float32), v_max)
    vx = flow_c[..., 0]
    vy = flow_c[..., 1]
    spd = np.sqrt(vx * vx + vy * vy)

    shutter_frac = float(shutter_angle) / 360.0
    if focal_mask is not None:
        fm = np.clip(focal_mask.astype(np.float32), 0.0, 1.0)
    else:
        fm = np.ones((h, w), dtype=np.float32)

    s_eff = shutter_frac * fm
    src = srgb_u8_to_linear(img_bgr) if linear_light else (img_bgr.astype(np.float32) / 255.0)
    ts = np.linspace(-0.5, 0.5, num_samples, dtype=np.float32)
    kw = _shutter_kernel_weights(num_samples, kernel)

    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )

    # ------------------------------------------------------------------
    # Mode: naive (baseline ablation showing dirty halos & blurred static bg)
    # ------------------------------------------------------------------
    if mode == "naive":
        acc = np.zeros_like(src, dtype=np.float32)
        for t, wt in zip(ts, kw):
            mx = grid_x + (t * s_eff) * vx
            my = grid_y + (t * s_eff) * vy
            samp = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            acc += wt * samp
        out = linear_to_srgb_u8(acc) if linear_light else np.clip(np.round(acc * 255.0), 0, 255).astype(np.uint8)
        if return_debug:
            return out, {"deadzone_gain": np.ones((h, w), dtype=np.float32), "trail_alpha": np.zeros((h, w), dtype=np.float32), "eff_blur_len": spd * s_eff}
        return out

    # Strict static deadzone gain: 0 strictly below v_min, smooth ramp to 1 at v_soft
    dz_gain = _smoothstep(v_min, max(v_soft, v_min + 0.5), spd)
    active_fg = dz_gain > 0.0

    # Effective velocity scaled by deadzone gain and focal protection
    evx = vx * s_eff * dz_gain
    evy = vy * s_eff * dz_gain
    # Unit direction of pixel's own velocity (for directional consistency gate)
    inv_spd = 1.0 / np.maximum(spd, 1e-6)
    ux = vx * inv_spd
    uy = vy * inv_spd

    # ------------------------------------------------------------------
    # Pass 1: Speed- and direction-gated self-motion gather (moving core)
    # ------------------------------------------------------------------
    acc_fg = np.zeros_like(src, dtype=np.float32)
    w_fg = np.zeros((h, w), dtype=np.float32)

    # Pre-pack speed + unit flow or flow for efficient remapping
    for t, wt in zip(ts, kw):
        mx = grid_x + t * evx
        my = grid_y + t * evy
        samp = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        if anti_bleed > 0.0 and abs(float(t)) > 1e-6:
            samp_v = cv2.remap(flow_c, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            samp_vx = samp_v[..., 0]
            samp_vy = samp_v[..., 1]
            samp_spd = np.sqrt(samp_vx * samp_vx + samp_vy * samp_vy)

            # Reject static background bleed onto fast foreground AND reject
            # opposite-direction limbs (e.g., opposing fighters' crossing arms)
            speed_ratio = np.clip((samp_spd - 0.15 * v_min) / np.maximum(0.45 * spd, v_min), 0.0, 1.0)
            dot_dir = (samp_vx * ux + samp_vy * uy) / np.maximum(samp_spd, 1e-6)
            dir_ok = _smoothstep(0.15, 0.70, dot_dir)
            gate = speed_ratio * dir_ok
            # Keep tiny residual floor so edges blend organically
            eff_gate = (1.0 - anti_bleed) + anti_bleed * (bg_bleed_floor + (1.0 - bg_bleed_floor) * gate)
            w_tap = wt * eff_gate
        else:
            w_tap = np.full((h, w), wt, dtype=np.float32)

        acc_fg += samp * w_tap[..., None]
        w_fg += w_tap

    core = np.where(
        active_fg[..., None],
        acc_fg / np.maximum(w_fg[..., None], 1e-6),
        src,
    )

    # ------------------------------------------------------------------
    # Pass 2: McGuire-inspired cylinder-tested outer sweep trail
    # Lets fast foreground fists/arms/shards cast true translucent streaks
    # onto adjacent static backgrounds WITHOUT blurring the background itself.
    # ------------------------------------------------------------------
    trail_alpha = np.zeros((h, w), dtype=np.float32)
    out_lin = core

    if mode == "rsmb_hybrid" and outer_trail > 0.0:
        max_half_sweep = 0.5 * shutter_frac * v_max
        dilate_tiles = int(np.clip(math.ceil(max_half_sweep / tile_size), 1, 3))
        v_nbr = compute_neighbor_max_velocity(flow_c, tile_size=tile_size, dilate_tiles=dilate_tiles)
        nvx = v_nbr[..., 0]
        nvy = v_nbr[..., 1]
        nspd = np.sqrt(nvx * nvx + nvy * nvy)

        # Only pixels swept by a fast neighbor run the trail check
        sweep_zone = (nspd > v_min) & (dz_gain < 0.999)
        if np.any(sweep_zone):
            ys, xs = np.where(sweep_zone)
            pad = int(math.ceil(max_half_sweep)) + 6
            y0 = max(0, int(ys.min()) - pad)
            y1 = min(h, int(ys.max()) + pad + 1)
            x0 = max(0, int(xs.min()) - pad)
            x1 = min(w, int(xs.max()) + pad + 1)

            # Crop to active ROI so localized-motion shots stay fast
            src_roi = src[y0:y1, x0:x1]
            flow_roi = flow_c[y0:y1, x0:x1]
            nvx_roi = nvx[y0:y1, x0:x1]
            nvy_roi = nvy[y0:y1, x0:x1]
            dz_roi = dz_gain[y0:y1, x0:x1]
            sw_roi = sweep_zone[y0:y1, x0:x1]
            gx_roi = grid_x[y0:y1, x0:x1] - float(x0)
            gy_roi = grid_y[y0:y1, x0:x1] - float(y0)
            has_fm = focal_mask is not None
            fm_roi = fm[y0:y1, x0:x1] if has_fm else None

            svx = nvx_roi * (shutter_frac * fm_roi if has_fm else shutter_frac)
            svy = nvy_roi * (shutter_frac * fm_roi if has_fm else shutter_frac)

            acc_tr = np.zeros_like(src_roi, dtype=np.float32)
            w_tr_hit = np.zeros(src_roi.shape[:2], dtype=np.float32)
            w_tr_tot = float(np.sum(kw))

            for t, wt in zip(ts, kw):
                if abs(float(t)) < 1e-6:
                    continue
                ox = t * svx
                oy = t * svy
                mx = gx_roi + ox
                my = gy_roi + oy

                q_v = cv2.remap(flow_roi, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
                q_vx = q_v[..., 0]
                q_vy = q_v[..., 1]
                q_spd = np.sqrt(q_vx * q_vx + q_vy * q_vy)
                q_fm = (
                    cv2.remap(fm_roi, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    if has_fm
                    else 1.0
                )

                q_dz = _smoothstep(v_min, max(v_soft, v_min + 0.5), q_spd)
                q_inv = 1.0 / np.maximum(q_spd, 1e-6)
                q_ux = q_vx * q_inv
                q_uy = q_vy * q_inv
                rx = -ox
                ry = -oy
                proj = rx * q_ux + ry * q_uy
                perp = np.sqrt(np.maximum((rx - proj * q_ux) ** 2 + (ry - proj * q_uy) ** 2, 0.0))

                half_len = 0.5 * shutter_frac * q_fm * q_spd * q_dz
                along_ok = _smoothstep(half_len + 1.5, np.maximum(half_len - 1.5, 0.0), np.abs(proj))
                perp_ok = _smoothstep(perp_tol + 1.5, max(0.3, perp_tol - 0.8), perp)
                hit = q_dz * along_ok * perp_ok * q_fm

                w_tap = wt * hit
                samp = cv2.remap(src_roi, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                acc_tr += samp * w_tap[..., None]
                w_tr_hit += w_tap

            cov = np.clip((w_tr_hit / max(w_tr_tot, 1e-6)) * outer_trail * 1.35, 0.0, 0.82)
            cov = cov * (1.0 - dz_roi) * (fm_roi if has_fm else 1.0) * sw_roi.astype(np.float32)
            trail_color = acc_tr / np.maximum(w_tr_hit[..., None], 1e-6)

            out_lin = core.copy()
            out_lin[y0:y1, x0:x1] = (
                core[y0:y1, x0:x1] * (1.0 - cov[..., None]) + trail_color * cov[..., None]
            )
            trail_alpha[y0:y1, x0:x1] = cov

    # Strictly guarantee bit-exact untouched static pixels far from motion
    untouched = (~active_fg) & (trail_alpha <= 1e-5)
    out_u8 = (
        linear_to_srgb_u8(out_lin)
        if linear_light
        else np.clip(np.round(out_lin * 255.0), 0, 255).astype(np.uint8)
    )
    out_u8 = np.where(untouched[..., None], img_bgr, out_u8)

    if return_debug:
        return out_u8, {
            "deadzone_gain": dz_gain,
            "trail_alpha": trail_alpha,
            "eff_blur_len": spd * s_eff * dz_gain,
        }
    return out_u8


# ---------------------------------------------------------------------------
# Diagnostics & visualization helpers
# ---------------------------------------------------------------------------

def flow_to_hsv_bgr(flow: np.ndarray, v_max_vis: float = 40.0) -> np.ndarray:
    """Convert (vx, vy) flow to BGR using standard Middlebury-style HSV wheel."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = ((ang * 0.5) % 180).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip((mag / max(v_max_vis, 1e-3)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_color_wheel(size: int = 120) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) * 0.5
    dx = (xx - c) / c
    dy = (yy - c) / c
    r = np.sqrt(dx * dx + dy * dy)
    ang = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
    hsv = np.zeros((size, size, 3), dtype=np.uint8)
    hsv[..., 0] = ((ang * 0.5) % 180).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.where(r <= 1.0, np.clip(r * 255.0, 0, 255), 0).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cv2.circle(bgr, (int(c), int(c)), int(c) - 1, (220, 220, 220), 1, cv2.LINE_AA)
    return bgr


def draw_quiver_overlay(
    img_bgr: np.ndarray,
    flow: np.ndarray,
    step: int = 44,
    scale: float = 1.6,
    min_speed: float = 2.5,
    max_arrow_px: float = 65.0,
    v_max_vis: float = 40.0,
    dim_alpha: float = 0.55,
) -> np.ndarray:
    """Draw sparse velocity arrows colored by motion direction over dimmed frame."""
    canvas = (img_bgr.astype(np.float32) * dim_alpha).astype(np.uint8)
    h, w = flow.shape[:2]
    hsv_bgr = flow_to_hsv_bgr(flow, v_max_vis=v_max_vis)
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            vx = float(flow[y, x, 0])
            vy = float(flow[y, x, 1])
            spd = math.hypot(vx, vy)
            if spd < min_speed:
                cv2.circle(canvas, (x, y), 1, (90, 90, 90), -1)
                continue
            draw_len = min(spd * scale, max_arrow_px)
            ex = int(round(x + (vx / spd) * draw_len))
            ey = int(round(y + (vy / spd) * draw_len))
            col = tuple(int(c) for c in hsv_bgr[y, x])
            # Brighten hue slightly for visibility on dark anime shots
            col_hi = tuple(min(255, int(c * 1.15 + 35)) for c in col)
            cv2.arrowedLine(
                canvas,
                (x, y),
                (ex, ey),
                (0, 0, 0),
                3,
                tipLength=0.28,
                line_type=cv2.LINE_AA,
            )
            cv2.arrowedLine(
                canvas,
                (x, y),
                (ex, ey),
                col_hi,
                2,
                tipLength=0.28,
                line_type=cv2.LINE_AA,
            )
    return canvas


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_focal_boxes(raw_list: Optional[List[str]]) -> Optional[List[List[float]]]:
    if not raw_list:
        return None
    boxes = []
    for item in raw_list:
        parts = [float(p.strip()) for p in item.split(",")]
        if len(parts) != 4:
            raise ValueError(f"Expected x1,y1,x2,y2 for --focal-box, got: {item}")
        boxes.append(parts)
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply RSMB-level bidirectional vector motion blur to a clean redrawn frame."
    )
    parser.add_argument("--prev", required=True, help="Path to previous sharp frame (PNG/JPG)")
    parser.add_argument("--clean", required=True, help="Path to clean redrawn target frame (PNG/JPG)")
    parser.add_argument("--next", required=True, help="Path to next sharp frame (PNG/JPG)")
    parser.add_argument("--out", required=True, help="Output PNG/JPG path")
    parser.add_argument("--dt-bwd", type=float, default=1.0, help="Frame delta target - prev")
    parser.add_argument("--dt-fwd", type=float, default=1.0, help="Frame delta next - target")
    parser.add_argument("--shutter", type=float, default=135.0, help="Shutter angle in degrees (default 135)")
    parser.add_argument("--samples", type=int, default=25, help="Directional integration samples (odd, 15-31)")
    parser.add_argument("--kernel", default="cosine", choices=["cosine", "gaussian", "hann", "box"])
    parser.add_argument("--method", default="dis_ultra_occ", choices=["dis_ultra_occ", "dis_ultra", "dis_medium", "farneback"])
    parser.add_argument("--work-scale", type=float, default=0.5, help="Flow working resolution scale")
    parser.add_argument("--v-min", type=float, default=2.5, help="Static deadzone threshold px/frame")
    parser.add_argument("--v-soft", type=float, default=5.5, help="Soft deadzone ramp upper px/frame")
    parser.add_argument("--v-max", type=float, default=85.0, help="Maximum speed clamp px/frame")
    parser.add_argument("--anti-bleed", type=float, default=0.85, help="Speed-gated anti-bleed [0..1]")
    parser.add_argument("--outer-trail", type=float, default=0.65, help="Outer sweep trail strength [0..1]")
    parser.add_argument("--mode", default="rsmb_hybrid", choices=["rsmb_hybrid", "gated", "naive"])
    parser.add_argument("--focal-box", action="append", help="Optional face/focal box x1,y1,x2,y2 (repeatable)")
    parser.add_argument("--focal-scale", type=float, default=0.20, help="Shutter multiplier inside focal boxes")
    parser.add_argument("--save-flow-vis", help="Optional path to save HSV + quiver diagnostic JPG")
    parser.add_argument("--metrics-json", help="Optional path to write JSON metrics")
    args = parser.parse_args()

    prev_bgr = cv2.imread(args.prev)
    clean_bgr = cv2.imread(args.clean)
    next_bgr = cv2.imread(args.next)
    if prev_bgr is None or clean_bgr is None or next_bgr is None:
        raise SystemExit("Failed to read one or more input images.")

    flow, meta = estimate_bidirectional_flow(
        prev_bgr,
        clean_bgr,
        next_bgr,
        dt_bwd=args.dt_bwd,
        dt_fwd=args.dt_fwd,
        method=args.method,
        work_scale=args.work_scale,
        v_max=args.v_max,
    )

    focal_boxes = _parse_focal_boxes(args.focal_box)
    focal_mask = build_focal_mask(clean_bgr.shape[:2], focal_boxes, min_scale=args.focal_scale)

    t0 = time.perf_counter()
    out_bgr = render_vector_motion_blur(
        clean_bgr,
        flow,
        shutter_angle=args.shutter,
        num_samples=args.samples,
        kernel=args.kernel,
        v_min=args.v_min,
        v_soft=args.v_soft,
        v_max=args.v_max,
        anti_bleed=args.anti_bleed,
        outer_trail=args.outer_trail,
        focal_mask=focal_mask,
        mode=args.mode,
    )
    render_ms = (time.perf_counter() - t0) * 1000.0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out_bgr)

    if args.save_flow_vis:
        hsv = flow_to_hsv_bgr(flow)
        quiv = draw_quiver_overlay(clean_bgr, flow)
        vis = np.hstack([cv2.resize(hsv, (960, 540)), cv2.resize(quiv, (960, 540))])
        wheel = draw_color_wheel(96)
        vis[12:108, 12:108] = wheel
        cv2.imwrite(args.save_flow_vis, vis, [cv2.IMWRITE_JPEG_QUALITY, 90])

    summary = {
        k: v for k, v in meta.items() if isinstance(v, (int, float, str))
    }
    summary["render_ms"] = render_ms
    summary["shutter_angle"] = args.shutter
    summary["method"] = args.method
    summary["mode"] = args.mode
    if args.metrics_json:
        Path(args.metrics_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
