"""Scale-invariant and exposure-invariant 6-channel expanded-context patch extraction for EO panels."""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from .ir_context_patch import _norm_pts_f32, canonical_portrait_quad


def extract_eo_frame_context_patches(
    img_bgr: np.ndarray,
    panels: list[dict],
    *,
    out_w: int = 160,
    out_h: int = 256,
    margin_x: int = 24,
    margin_y: int = 32,
) -> tuple[np.ndarray, float, float]:
    """Extract canonical portrait 1.8x expanded-context (5, H, W) uint8 patches [B, G, R, tgt_mask, fg_mask]."""
    if img_bgr.ndim == 2:
        bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    else:
        bgr = img_bgr
    h, w = bgr.shape[:2]

    fg_all_mask = np.zeros((h, w), dtype=np.uint8)
    pts_list: list[np.ndarray] = []
    for p in panels:
        pts = _norm_pts_f32(p["points"])
        pts_list.append(pts)
        cv2.fillPoly(fg_all_mask, [np.round(pts).astype(np.int32)], 255)

    gray = np.clip(
        0.114 * bgr[:, :, 0].astype(np.float32)
        + 0.587 * bgr[:, :, 1].astype(np.float32)
        + 0.299 * bgr[:, :, 2].astype(np.float32),
        0.0,
        255.0,
    )
    fg_vals = gray[fg_all_mask > 0]
    if fg_vals.size > 0:
        frame_med = float(np.median(fg_vals))
        q75, q25 = np.percentile(fg_vals, [75.0, 25.0])
        frame_iqr = max(float(q75 - q25), 15.0)
    else:
        frame_med = 128.0
        frame_iqr = 30.0

    dst_quad = np.array(
        [
            [margin_x, margin_y],
            [out_w - margin_x, margin_y],
            [out_w - margin_x, out_h - margin_y],
            [margin_x, out_h - margin_y],
        ],
        dtype=np.float32,
    )

    n = len(panels)
    patches = np.zeros((n, 5, out_h, out_w), dtype=np.uint8)
    for i, pts in enumerate(pts_list):
        src_quad = canonical_portrait_quad(pts)
        mat = cv2.getPerspectiveTransform(src_quad, dst_quad)

        patch_bgr = cv2.warpPerspective(
            bgr,
            mat,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        patch_fg = cv2.warpPerspective(
            fg_all_mask,
            mat,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        pts_warped = cv2.perspectiveTransform(pts.reshape(1, -1, 2), mat).reshape(-1, 2)
        patch_tgt = np.zeros((out_h, out_w), dtype=np.uint8)
        cv2.fillPoly(patch_tgt, [np.round(pts_warped).astype(np.int32)], 255)

        patches[i, 0:3] = np.transpose(patch_bgr, (2, 0, 1))
        patches[i, 3] = patch_tgt
        patches[i, 4] = np.maximum(patch_fg, patch_tgt)

    return patches, frame_med, frame_iqr


def _apply_view_flip(arr_chw: np.ndarray, view: int) -> np.ndarray:
    """Apply deterministic 4-view flip (0=orig, 1=hflip, 2=vflip, 3=hvflip) to (C, H, W)."""
    out = arr_chw
    if view in (1, 3):
        out = out[:, :, ::-1]
    if view in (2, 3):
        out = out[:, ::-1, :]
    return out.copy()


def _apply_eo_augmentations(
    bgr_hwc: np.ndarray,
    tgt_hw: np.ndarray,
    fg_hw: np.ndarray,
    frame_med: float,
    frame_iqr: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Apply geometric, glare/exposure, and scale-blur augmentations consistently to EO patch + masks."""
    h, w = bgr_hwc.shape[:2]

    if rng.random() < 0.5:
        bgr_hwc = bgr_hwc[:, ::-1, :].copy()
        tgt_hw = tgt_hw[:, ::-1].copy()
        fg_hw = fg_hw[:, ::-1].copy()
    if rng.random() < 0.5:
        bgr_hwc = bgr_hwc[::-1, :, :].copy()
        tgt_hw = tgt_hw[::-1, :].copy()
        fg_hw = fg_hw[::-1, :].copy()

    if rng.random() < 0.5:
        angle = float(rng.uniform(-3.0, 3.0))
        scale = float(rng.uniform(0.94, 1.06))
        tx = float(rng.uniform(-5.0, 5.0))
        ty = float(rng.uniform(-5.0, 5.0))
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        bgr_hwc = cv2.warpAffine(bgr_hwc, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0))
        tgt_hw = cv2.warpAffine(tgt_hw, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fg_hw = cv2.warpAffine(fg_hw, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    eff_med = float(frame_med)
    eff_iqr = max(float(frame_iqr), 15.0)
    fg_bool = (fg_hw > 127) | (tgt_hw > 127)

    # Exposure / glare domain augmentation to bridge F0/F2 (dark) and F1/Test (sun-glare)
    if rng.random() < 0.75:
        if rng.random() < 0.45:
            gamma = float(rng.uniform(0.42, 2.35))
            gain = float(rng.uniform(0.55, 1.55))
            bias = float(rng.uniform(-45.0, 85.0))

            def _mono_tf(val: np.ndarray | float) -> np.ndarray | float:
                norm = np.clip(val / 255.0, 0.0, 1.0)
                return np.clip((norm ** gamma) * 255.0 * gain + bias, 0.0, 255.0)

            if fg_bool.any():
                bgr_hwc[fg_bool] = _mono_tf(bgr_hwc[fg_bool])
            q25_est = max(0.0, eff_med - 0.5 * eff_iqr)
            q75_est = min(255.0, eff_med + 0.5 * eff_iqr)
            eff_med = float(_mono_tf(eff_med))
            eff_iqr = max(abs(float(_mono_tf(q75_est)) - float(_mono_tf(q25_est))), 15.0)

        if rng.random() < 0.35:
            alpha = float(rng.uniform(0.0, 0.35))
            ch_gain = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
            if fg_bool.any():
                bgr_hwc[fg_bool] = np.clip(
                    (alpha * 245.0 + (1.0 - alpha) * bgr_hwc[fg_bool]) * ch_gain[0, 0],
                    0.0,
                    255.0,
                )
            eff_med = float(np.clip(alpha * 245.0 + (1.0 - alpha) * eff_med, 0.0, 255.0))
            eff_iqr = max(eff_iqr * (1.0 - alpha), 15.0)

    # Scale/altitude blur + mild sensor noise
    if rng.random() < 0.45:
        scale_down = float(rng.uniform(0.35, 0.75))
        ws = max(16, int(round(w * scale_down)))
        hs = max(24, int(round(h * scale_down)))
        small = cv2.resize(bgr_hwc, (ws, hs), interpolation=cv2.INTER_AREA)
        bgr_hwc = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        sigma = float(rng.uniform(0.0, 4.0))
        if sigma > 0.25 and fg_bool.any():
            noise = rng.normal(0.0, sigma, size=bgr_hwc.shape).astype(np.float32)
            bgr_hwc[fg_bool] = np.clip(bgr_hwc[fg_bool] + noise[fg_bool], 0.0, 255.0)

    return bgr_hwc, tgt_hw, fg_hw, eff_med, eff_iqr


def build_eo_6ch_tensor(
    patch_u8: np.ndarray,
    frame_med: float,
    frame_iqr: float,
    *,
    augment: bool = False,
    rng: np.random.Generator | None = None,
    view: int = 0,
) -> np.ndarray:
    """Convert (5, H, W) uint8 [B, G, R, tgt_mask, fg_mask] into (6, H, W) float32 tensor."""
    work = _apply_view_flip(patch_u8, view) if view != 0 else patch_u8.copy()
    bgr_hwc = np.transpose(work[0:3], (1, 2, 0)).astype(np.float32)
    tgt_hw = work[3]
    fg_hw = np.maximum(work[4], work[3])

    eff_med = float(frame_med)
    eff_iqr = max(float(frame_iqr), 15.0)
    if augment:
        if rng is None:
            rng = np.random.default_rng()
        bgr_hwc, tgt_hw, fg_hw, eff_med, eff_iqr = _apply_eo_augmentations(
            bgr_hwc, tgt_hw, fg_hw, eff_med, eff_iqr, rng
        )

    tgt_bool = tgt_hw > 127
    fg_bool = (fg_hw > 127) | tgt_bool

    rgb_hwc = bgr_hwc[:, :, ::-1]
    gray = np.clip(
        0.299 * rgb_hwc[:, :, 0] + 0.587 * rgb_hwc[:, :, 1] + 0.114 * rgb_hwc[:, :, 2],
        0.0,
        255.0,
    )

    if int(tgt_bool.sum()) >= 32:
        ref_vals = rgb_hwc[tgt_bool]
    elif int(fg_bool.sum()) >= 32:
        ref_vals = rgb_hwc[fg_bool]
    else:
        ref_vals = rgb_hwc.reshape(-1, 3)

    med_rgb = np.median(ref_vals, axis=0).astype(np.float32)
    q75_rgb, q25_rgb = np.percentile(ref_vals, [75.0, 25.0], axis=0)
    iqr_rgb = np.maximum((q75_rgb - q25_rgb).astype(np.float32), 18.0)

    rgb_rel = np.clip((rgb_hwc - med_rgb[None, None, :]) / iqr_rgb[None, None, :], -4.0, 4.0) / 4.0
    rgb_rel_chw = np.transpose(rgb_rel, (2, 0, 1)).astype(np.float32)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(np.clip(gray, 0.0, 255.0).astype(np.uint8)).astype(np.float32)
    blur = cv2.GaussianBlur(gray_clahe, (0, 0), sigmaX=7.0)
    clahe_hp = np.clip((gray_clahe - blur) / 30.0, -1.0, 1.0).astype(np.float32)

    frame_rel_luma = np.clip((gray - eff_med) / max(eff_iqr, 15.0), -4.0, 4.0) / 4.0
    tgt_ch = tgt_bool.astype(np.float32)

    # Zero out unmasked padded canvas borders on feature channels while keeping clean transitions inside fg
    fg_f = fg_bool.astype(np.float32)
    out = np.empty((6, bgr_hwc.shape[0], bgr_hwc.shape[1]), dtype=np.float32)
    out[0:3] = rgb_rel_chw * fg_f[None, :, :]
    out[3] = clahe_hp * fg_f
    out[4] = frame_rel_luma * fg_f
    out[5] = tgt_ch

    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values in build_eo_6ch_tensor")
    return out
