"""Scale-invariant expanded-context 5-channel patch extraction and domain augmentation for IR panels."""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def _norm_pts_f32(points: Iterable[Iterable[float]]) -> np.ndarray:
    pts = np.asarray(list(points), dtype=np.float32).reshape(-1, 2)
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts[0], pts[1]
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return pts


def canonical_portrait_quad(points: Iterable[Iterable[float]]) -> np.ndarray:
    """Return ordered [TL, TR, BR, BL] corners ensuring short sides are top/bottom (portrait H>=W)."""
    pts = _norm_pts_f32(points)
    if len(pts) < 3:
        raise ValueError(f"Expected >=3 polygon points, got {len(pts)}")
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect).astype(np.float32)

    # Opposite edge pairs of boxPoints sequence (0-1, 1-2, 2-3, 3-0):
    # Pair A edges: (0,1) and (2,3); Pair B edges: (1,2) and (3,0).
    d01 = float(np.linalg.norm(box[1] - box[0]))
    d12 = float(np.linalg.norm(box[2] - box[1]))
    if d01 <= d12:
        e_a = (box[0], box[1])
        e_b = (box[2], box[3])
    else:
        e_a = (box[1], box[2])
        e_b = (box[3], box[0])

    def _edge_key(edge: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
        mid = 0.5 * (edge[0] + edge[1])
        return (float(mid[1]), float(mid[0]))

    if _edge_key(e_a) <= _edge_key(e_b):
        top_pair, bot_pair = e_a, e_b
    else:
        top_pair, bot_pair = e_b, e_a

    # Order top edge left-to-right (smallest x, tie-break smallest y).
    t0, t1 = top_pair
    if (float(t0[0]), float(t0[1])) <= (float(t1[0]), float(t1[1])):
        tl, tr = t0, t1
    else:
        tl, tr = t1, t0

    # Match bottom vertices by proximity so TL-BL and TR-BR are non-crossing long edges.
    b0, b1 = bot_pair
    if float(np.linalg.norm(b0 - tl) + np.linalg.norm(b1 - tr)) <= float(np.linalg.norm(b1 - tl) + np.linalg.norm(b0 - tr)):
        bl, br = b0, b1
    else:
        bl, br = b1, b0

    # Ensure right-handed orientation in image coords: (TR - TL) x (BL - TL) > 0.
    v_x = tr - tl
    v_y = bl - tl
    cross = float(v_x[0] * v_y[1] - v_x[1] * v_y[0])
    if cross < 0.0:
        tl, tr = tr, tl
        bl, br = br, bl

    return np.stack([tl, tr, br, bl], axis=0).astype(np.float32)


def extract_frame_context_patches(
    img_gray: np.ndarray,
    panels: list[dict],
    *,
    out_w: int = 128,
    out_h: int = 192,
    margin_x: int = 32,
    margin_y: int = 40,
) -> tuple[np.ndarray, float, float]:
    """Extract canonical portrait 1.8x expanded-context (3, H, W) uint8 patches for all panels in one frame."""
    if img_gray.ndim == 3:
        gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_gray
    h, w = gray.shape[:2]

    fg_all_mask = np.zeros((h, w), dtype=np.uint8)
    pts_list: list[np.ndarray] = []
    for p in panels:
        pts = _norm_pts_f32(p["points"])
        pts_list.append(pts)
        cv2.fillPoly(fg_all_mask, [np.round(pts).astype(np.int32)], 255)

    fg_vals = gray[fg_all_mask > 0]
    if fg_vals.size > 0:
        frame_med = float(np.median(fg_vals))
        q75, q25 = np.percentile(fg_vals, [75.0, 25.0])
        frame_iqr = max(float(q75 - q25), 10.0)
    else:
        frame_med = 165.0
        frame_iqr = 20.0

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
    patches = np.zeros((n, 3, out_h, out_w), dtype=np.uint8)
    for i, pts in enumerate(pts_list):
        src_quad = canonical_portrait_quad(pts)
        mat = cv2.getPerspectiveTransform(src_quad, dst_quad)

        patch_gray = cv2.warpPerspective(
            gray,
            mat,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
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

        patches[i, 0] = patch_gray
        patches[i, 1] = patch_tgt
        patches[i, 2] = np.maximum(patch_fg, patch_tgt)

    return patches, frame_med, frame_iqr


def build_5ch_tensor(patch_u8: np.ndarray, frame_med: float, frame_iqr: float) -> np.ndarray:
    """Convert (3, H, W) [gray, tgt_mask, fg_mask] into normalized 5-channel float32 tensor."""
    gray = patch_u8[0].astype(np.float32)
    tgt = (patch_u8[1] > 127).astype(np.float32)
    fg = ((patch_u8[2] > 127) | (patch_u8[1] > 127)).astype(np.float32)

    nb_mask = (fg > 0.5) & (tgt < 0.5)
    if int(nb_mask.sum()) >= 64:
        nb_vals = gray[nb_mask]
        med_nb = float(np.median(nb_vals))
        q75, q25 = np.percentile(nb_vals, [75.0, 25.0])
        iqr_nb = max(float(q75 - q25), 10.0)
    else:
        fg_mask = fg > 0.5
        if int(fg_mask.sum()) >= 16:
            fg_vals = gray[fg_mask]
            med_nb = float(np.median(fg_vals))
            q75, q25 = np.percentile(fg_vals, [75.0, 25.0])
            iqr_nb = max(float(q75 - q25), 10.0)
        else:
            med_nb = float(frame_med)
            iqr_nb = max(float(frame_iqr), 10.0)

    safe_frame_iqr = max(float(frame_iqr), 10.0)
    ch0 = (np.clip((gray - med_nb) / iqr_nb, -4.0, 8.0) / 4.0) * fg
    ch1 = (np.clip((gray - float(frame_med)) / safe_frame_iqr, -4.0, 8.0) / 4.0) * fg
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=9.0)
    ch2 = (np.clip((gray - blur) / 20.0, -3.0, 6.0) / 3.0) * fg
    ch3 = tgt
    ch4 = 0.5 * fg + 0.5 * np.clip((gray - 160.0) / 50.0, -2.0, 2.0) * fg

    out = np.stack([ch0, ch1, ch2, ch3, ch4], axis=0).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values in build_5ch_tensor output")
    return out


def augment_context_patch_u8(
    patch_u8: np.ndarray,
    label: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Apply domain-specific augmentations and hard-negative synthesis before 5-channel construction."""
    out = patch_u8.copy()
    _, h, w = out.shape  # 192, 128

    if rng.random() < 0.5:
        out = out[:, :, ::-1].copy()
    if rng.random() < 0.5:
        out = out[:, ::-1, :].copy()

    if rng.random() < 0.5:
        angle = float(rng.uniform(-6.0, 6.0))
        scale = float(rng.uniform(0.92, 1.08))
        tx = float(rng.uniform(-4.0, 4.0))
        ty = float(rng.uniform(-4.0, 4.0))
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        out[0] = cv2.warpAffine(out[0], mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[1] = cv2.warpAffine(out[1], mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[2] = cv2.warpAffine(out[2], mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    gray = out[0].astype(np.float32)
    tgt = (out[1] > 127)
    fg = (out[2] > 127) | tgt

    # Scale-blur resolution matching (simulates F2/col=True lower resolution)
    if rng.random() < 0.35:
        ws = int(rng.integers(28, 65))
        hs = int(rng.integers(42, 97))
        small = cv2.resize(gray, (ws, hs), interpolation=cv2.INTER_AREA)
        gray = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Global brightness/contrast jitter on foreground panels
    frame_med_shift = 0.0
    if rng.random() < 0.70 and fg.any():
        gain = float(rng.uniform(0.85, 1.18))
        shift = float(rng.uniform(-22.0, 22.0))
        fg_vals = gray[fg]
        med_before = float(np.median(fg_vals))
        med_after = float(np.clip(med_before * gain + shift, 0.0, 255.0))
        frame_med_shift = med_after - med_before
        gray[fg] = gray[fg] * gain + shift

    # Synthetic residual thermal gradient
    if rng.random() < 0.35 and fg.any():
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        ay = float(rng.uniform(-16.0, 16.0))
        ax = float(rng.uniform(-10.0, 10.0))
        gray = gray + (ay * yy + ax * xx) * fg.astype(np.float32)

    yy_grid, xx_grid = np.mgrid[0:h, 0:w].astype(np.float32)

    # Hard-negative synthesis strictly on negative samples (label == 0)
    if label == 0 and fg.any():
        # 1) Top/bottom two-dot busbar/junction-box glow
        if rng.random() < 0.25:
            y0 = float(rng.uniform(42.0, 50.0)) if rng.random() < 0.5 else float(rng.uniform(142.0, 150.0))
            x_left = float(48.0 + rng.uniform(-4.0, 4.0))
            x_right = float(80.0 + rng.uniform(-4.0, 4.0))
            sigma = float(rng.uniform(2.2, 4.2))
            amp = float(rng.uniform(18.0, 48.0))
            inv2s2 = 1.0 / (2.0 * sigma * sigma)
            blob = amp * (
                np.exp(-((xx_grid - x_left) ** 2 + (yy_grid - y0) ** 2) * inv2s2)
                + np.exp(-((xx_grid - x_right) ** 2 + (yy_grid - y0) ** 2) * inv2s2)
            )
            gray[fg] += blob[fg]

        # 2) Neighbor-bleed bright blob right outside target border
        if rng.random() < 0.25:
            nb = fg & (~tgt)
            if nb.any():
                border_band = np.zeros_like(nb)
                border_band[30:162, 22:106] = True
                ring = nb & border_band
                ys, xs = np.where(ring)
                if len(ys) == 0:
                    ys, xs = np.where(nb)
                if len(ys) > 0:
                    k = int(rng.integers(0, len(ys)))
                    cy, cx = float(ys[k]), float(xs[k])
                    sigma = float(rng.uniform(4.0, 9.0))
                    amp = float(rng.uniform(35.0, 90.0))
                    blob = amp * np.exp(-((xx_grid - cx) ** 2 + (yy_grid - cy) ** 2) / (2.0 * sigma * sigma))
                    gray[fg] += blob[fg]

    # Sensor noise
    if rng.random() < 0.30 and fg.any():
        std = float(rng.uniform(1.5, 4.5))
        noise = rng.normal(0.0, std, size=(h, w)).astype(np.float32)
        gray[fg] += noise[fg]

    out[0] = np.clip(np.round(gray), 0.0, 255.0).astype(np.uint8)
    out[1] = np.where(tgt, np.uint8(255), np.uint8(0))
    out[2] = np.where(fg, np.uint8(255), np.uint8(0))
    return out, float(frame_med_shift)
