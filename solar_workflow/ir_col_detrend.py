"""Column-detrended physical residual and overexposure clipping-core detector for Ironbow & gray IR panels."""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def _normalize_points(points: Iterable[Iterable[float]]) -> np.ndarray:
    pts = np.asarray(list(points), dtype=np.float32).reshape(-1, 2)
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts[0], pts[1]
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return pts


def warp_panel_canonical(
    img: np.ndarray,
    points: Iterable[Iterable[float]],
    out_w: int = 32,
    out_h: int = 64,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Warp a panel polygon into consistently oriented canonical coordinates.

    Ensures the long axis points downward (+y) and short axis points rightward (+x)
    when panels are near-vertical (or consistent sign-canonical frame if near-horizontal)
    so same-column neighbor templates never suffer 180-degree orientation flips.
    """
    pts = _normalize_points(points)
    if img is None or img.size == 0 or len(pts) < 3:
        empty = np.zeros((out_h, out_w, 3), dtype=np.float32)
        return empty, np.eye(3, dtype=np.float32), (0.0, 0.0, 0.0, 0.0)

    if img.ndim == 2:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = img

    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), _ = rect
    if rw < 2.0 or rh < 2.0:
        empty = np.zeros((out_h, out_w, 3), dtype=np.float32)
        return empty, np.eye(3, dtype=np.float32), (float(cx), float(cy), float(min(rw, rh)), float(max(rw, rh)))

    box = cv2.boxPoints(rect).astype(np.float32)
    e01 = box[1] - box[0]
    e12 = box[2] - box[1]
    n01 = float(np.linalg.norm(e01))
    n12 = float(np.linalg.norm(e12))
    if n01 >= n12:
        u = e01 / max(n01, 1e-6)
        v = e12 / max(n12, 1e-6)
        long_side, short_side = n01, n12
    else:
        u = e12 / max(n12, 1e-6)
        v = e01 / max(n01, 1e-6)
        long_side, short_side = n12, n01

    # Canonical sign enforcement: u points downward (+y), v points rightward (+x).
    if u[1] < -1e-3 or (abs(u[1]) <= 1e-3 and u[0] < 0.0):
        u = -u
    if v[0] < -1e-3 or (abs(v[0]) <= 1e-3 and v[1] < 0.0):
        v = -v

    center = box.mean(axis=0)
    rel = box - center[None, :]
    proj_v = rel @ v
    proj_u = rel @ u

    # Select unique [TL, TR, BR, BL] corners by dot product so ordering is deterministic.
    scores = np.stack(
        [
            -proj_v - proj_u,  # TL
            proj_v - proj_u,   # TR
            proj_v + proj_u,   # BR
            -proj_v + proj_u,  # BL
        ],
        axis=1,
    )
    used: set[int] = set()
    ordered_idx = [0, 0, 0, 0]
    for slot in range(4):
        cand_order = np.argsort(-scores[:, slot])
        for ci in cand_order:
            if int(ci) not in used:
                ordered_idx[slot] = int(ci)
                used.add(int(ci))
                break

    src = box[ordered_idx].astype(np.float32)
    dst = np.array(
        [[0.0, 0.0], [out_w - 1.0, 0.0], [out_w - 1.0, out_h - 1.0], [0.0, out_h - 1.0]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    mat_inv = cv2.getPerspectiveTransform(dst, src).astype(np.float32)
    warped = cv2.warpPerspective(img_bgr, mat, (out_w, out_h), flags=cv2.INTER_LINEAR).astype(np.float32)
    return warped, mat_inv, (float(cx), float(cy), float(short_side), float(long_side))


def _bt601_luminance(bgr: np.ndarray) -> np.ndarray:
    return (0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]).astype(np.float32)


def _build_empirical_ironbow_lut() -> np.ndarray:
    """Interpolate a 256-entry uint8 BGR Ironbow LUT from measured col=True test frame anchors."""
    anchors = np.array(
        [
            [0, 0, 0, 0],
            [20, 80, 0, 50],
            [40, 122, 2, 101],
            [60, 134, 10, 148],
            [80, 136, 28, 184],
            [100, 105, 51, 212],
            [120, 66, 81, 234],
            [140, 30, 115, 249],
            [160, 5, 151, 252],
            [180, 5, 185, 252],
            [200, 33, 214, 252],
            [220, 96, 236, 252],
            [240, 208, 252, 247],
            [255, 255, 255, 255],
        ],
        dtype=np.float32,
    )
    xs = np.arange(256, dtype=np.float32)
    b = np.interp(xs, anchors[:, 0], anchors[:, 1])
    g = np.interp(xs, anchors[:, 0], anchors[:, 2])
    r = np.interp(xs, anchors[:, 0], anchors[:, 3])
    return np.clip(np.round(np.stack([b, g, r], axis=-1)), 0, 255).astype(np.uint8)


EMPIRICAL_IRONBOW_LUT = _build_empirical_ironbow_lut()


def res_3ch_to_uint8_rgb(
    res_l_med_3: np.ndarray,
    anom_hp_3: np.ndarray,
    clip_hf_3: np.ndarray,
    border_px: int = 2,
) -> np.ndarray:
    """Pack canonical 3-channel residual maps into a domain-invariant uint8 RGB tensor.

    Channels (RGB):
      R: median-offset luminance residual (catches medium & pinpoint spots)
      G: high-pass compact anomaly residual (max(res_l_hp_3, 0.35 * res_b_hp_3))
      B: FLIR overexposure gray-center clipping residual (clip_hf_3)
    Outer `border_px` rim is zeroed so black-gap seam jitter cannot enter the CNN.
    """
    ch_r = np.clip(res_l_med_3 * 2.0, 0.0, 255.0)
    ch_g = np.clip(anom_hp_3 * 2.2, 0.0, 255.0)
    ch_b = np.clip(clip_hf_3 * 2.6, 0.0, 255.0)
    rgb = np.round(np.stack([ch_r, ch_g, ch_b], axis=-1)).astype(np.uint8)
    if border_px > 0:
        rgb[:border_px, :, :] = 0
        rgb[-border_px:, :, :] = 0
        rgb[:, :border_px, :] = 0
        rgb[:, -border_px:, :] = 0
    return rgb


def _blob_and_border_stats(anom_int: np.ndarray, border_px: int) -> dict:
    """Compute peak, contrast, connected blob geometry, and thin border-strip detection."""
    ih, iw = anom_int.shape
    anom_peak = float(np.max(anom_int))
    anom_q99 = float(np.quantile(anom_int, 0.99))
    anom_q75 = float(np.quantile(anom_int, 0.75))
    anom_med = float(np.median(anom_int))
    anom_mad = float(np.median(np.abs(anom_int - anom_med))) + 1.5
    anom_z = (anom_peak - anom_med) / anom_mad
    anom_contrast = anom_peak - anom_med

    py_i, px_i = np.unravel_index(int(np.argmax(anom_int)), anom_int.shape)
    dist_to_border = int(min(py_i, ih - 1 - py_i, px_i, iw - 1 - px_i) + border_px)

    blob_thr = max(18.0, 0.5 * anom_peak)
    blob_mask = (anom_int >= blob_thr).astype(np.uint8)
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(blob_mask, connectivity=8)
    peak_cc = int(cc_labels[py_i, px_i])
    if peak_cc > 0 and n_cc > 1:
        blob_area = int(cc_stats[peak_cc, cv2.CC_STAT_AREA])
        blob_w = int(cc_stats[peak_cc, cv2.CC_STAT_WIDTH])
        blob_h = int(cc_stats[peak_cc, cv2.CC_STAT_HEIGHT])
    else:
        blob_area = int(blob_mask.sum())
        blob_w = blob_h = 1 if blob_area > 0 else 0
    blob_min_dim = min(blob_w, blob_h)
    blob_max_dim = max(blob_w, blob_h, 1)
    blob_fill = float(blob_area) / float(max(1, blob_w * blob_h))

    is_border_strip = (
        (dist_to_border <= border_px + 1 and blob_min_dim <= 2 and blob_max_dim >= 5)
        or (blob_min_dim <= 2 and blob_max_dim >= 12)
    )
    return {
        "anom_peak": anom_peak,
        "anom_q99": anom_q99,
        "anom_q75": anom_q75,
        "anom_med": anom_med,
        "anom_z": float(anom_z),
        "anom_contrast": float(anom_contrast),
        "blob_area": blob_area,
        "blob_w": blob_w,
        "blob_h": blob_h,
        "blob_min_dim": blob_min_dim,
        "blob_fill": blob_fill,
        "dist_to_border": dist_to_border,
        "is_border_strip": int(is_border_strip),
        "_px_int": int(px_i),
        "_py_int": int(py_i),
    }


def _clip_hf_map(bgr: np.ndarray, lum: np.ndarray) -> np.ndarray:
    """Detect FLIR overexposure gray-center cores enclosed inside saturated bright yellow/white zones.

    Uses morphological BLACKHAT inside pixels safely away from black background/panel borders
    (7x7 erosion of panel mask >= 65 with constant-0 border) so jittered black borders yield zero.
    """
    r = bgr[..., 2]
    g = bgr[..., 1]
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closing_l = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, k9)
    blackhat_l = np.maximum(0.0, closing_l - lum)
    interior_panel = cv2.erode(
        (lum >= 65.0).astype(np.uint8),
        np.ones((7, 7), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(np.float32)
    enclosed_bright = ((closing_l >= 195.0) & (r >= 90.0)).astype(np.float32) * interior_panel
    bright_ring = cv2.dilate(((r > 215.0) & (g > 190.0)).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
    return (blackhat_l * enclosed_bright * bright_ring).astype(np.float32)


def _clip_hf_multiscale_map(bgr: np.ndarray, lum: np.ndarray) -> np.ndarray:
    """Detect small (9x9) AND larger (13x13) FLIR overexposure gray-center bullseyes on bright/orange zones."""
    r = bgr[..., 2]
    g = bgr[..., 1]
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    closing9 = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, k9)
    closing13 = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, k13)
    bh9 = np.maximum(0.0, closing9 - lum)
    bh13 = np.maximum(0.0, closing13 - lum)

    panel_mask = (lum >= 65.0).astype(np.uint8)
    interior9 = cv2.erode(
        panel_mask,
        np.ones((9, 9), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(np.float32)
    interior13 = cv2.erode(
        panel_mask,
        np.ones((13, 13), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(np.float32)
    enc9 = ((closing9 >= 180.0) & (r >= 90.0)).astype(np.float32) * interior9
    enc13 = ((closing13 >= 180.0) & (r >= 90.0)).astype(np.float32) * interior13
    bright_ring = cv2.dilate(((r > 210.0) & (g > 155.0)).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
    return (np.maximum(bh9 * enc9, 0.90 * bh13 * enc13) * bright_ring).astype(np.float32)


def compute_single_patch_residual_3ch(
    patch_bgr: np.ndarray,
    tmpl_bgr: np.ndarray,
    border_px: int = 2,
    *,
    _pre_lum_p: np.ndarray | None = None,
    _pre_clip_p: np.ndarray | None = None,
    _pre_lum_m: np.ndarray | None = None,
    _pre_clip_m: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Compute exact 3-channel domain-invariant residual RGB and feature stats for one warped panel."""
    p_f = patch_bgr.astype(np.float32, copy=False)
    m_f = tmpl_bgr.astype(np.float32, copy=False)
    out_h, out_w = p_f.shape[:2]

    lum_p = _pre_lum_p if _pre_lum_p is not None else _bt601_luminance(p_f)
    clip_p = _pre_clip_p if _pre_clip_p is not None else _clip_hf_map(p_f, lum_p)
    lum_m = _pre_lum_m if _pre_lum_m is not None else _bt601_luminance(m_f)
    clip_m = _pre_clip_m if _pre_clip_m is not None else _clip_hf_map(m_f, lum_m)

    y0, y1 = border_px, out_h - border_px
    x0, x1 = border_px, out_w - border_px

    rl_signed = (lum_p - lum_m).astype(np.float32)
    rl_med_off = float(np.median(rl_signed[y0:y1, x0:x1]))
    res_l_med = np.maximum(0.0, rl_signed - rl_med_off).astype(np.float32)
    res_l_raw_pos = np.maximum(0.0, rl_signed).astype(np.float32)
    res_l_hp = np.maximum(0.0, res_l_raw_pos - cv2.GaussianBlur(res_l_raw_pos, (0, 0), sigmaX=5.5)).astype(np.float32)

    b_i, g_i, r_i = p_f[..., 0], p_f[..., 1], p_f[..., 2]
    m_b = m_f[..., 0]
    rb_pos = (np.maximum(0.0, b_i - m_b) * ((r_i > 205.0) & (g_i > 175.0)).astype(np.float32)).astype(np.float32)
    res_b_hp = np.maximum(0.0, rb_pos - cv2.GaussianBlur(rb_pos, (0, 0), sigmaX=5.5)).astype(np.float32)
    clip_hf = np.maximum(0.0, clip_p - clip_m).astype(np.float32)

    res_l_raw_3 = cv2.blur(res_l_raw_pos, (3, 3)).astype(np.float32)
    res_l_med_3 = cv2.blur(res_l_med, (3, 3)).astype(np.float32)
    res_l_hp_3 = cv2.blur(res_l_hp, (3, 3)).astype(np.float32)
    res_b_hp_3 = cv2.blur(res_b_hp, (3, 3)).astype(np.float32)
    clip_hf_3 = cv2.blur(clip_hf, (3, 3)).astype(np.float32)

    anom_hp_3 = np.maximum(res_l_hp_3, 0.35 * res_b_hp_3).astype(np.float32)
    anom_map = np.maximum.reduce([res_l_hp_3, 0.35 * res_b_hp_3, 1.35 * clip_hf_3]).astype(np.float32)
    res_vis_rgb = res_3ch_to_uint8_rgb(res_l_med_3, anom_hp_3, clip_hf_3, border_px=border_px)

    res_l_raw_peak3 = float(np.max(res_l_raw_3[y0:y1, x0:x1]))
    res_l_med_peak3 = float(np.max(res_l_med_3[y0:y1, x0:x1]))
    res_l_peak3 = float(np.max(res_l_hp_3[y0:y1, x0:x1]))
    res_b_hot_peak3 = float(np.max(res_b_hp_3[y0:y1, x0:x1]))
    clip_hf_peak3 = float(np.max(clip_hf_3[y0:y1, x0:x1]))
    bstats = _blob_and_border_stats(anom_map[y0:y1, x0:x1], border_px)
    anom_peak = bstats["anom_peak"]
    anom_contrast = bstats["anom_contrast"]
    if bstats["is_border_strip"]:
        res_combined = anom_peak * 0.45
    elif bstats["blob_area"] <= 2 and anom_peak < 45.0:
        res_combined = anom_peak * 0.65
    else:
        res_combined = anom_peak * (1.0 if anom_contrast >= 15.0 else max(0.7, anom_contrast / 22.0))

    info = {
        "res_L_raw_peak3": res_l_raw_peak3,
        "res_L_med_peak3": res_l_med_peak3,
        "res_L_peak3": res_l_peak3,
        "res_B_hot_peak3": res_b_hot_peak3,
        "clip_hf_peak3": clip_hf_peak3,
        **{k: v for k, v in bstats.items() if not k.startswith("_")},
        "res_combined_score": float(res_combined),
        "_px_int": bstats["_px_int"],
        "_py_int": bstats["_py_int"],
        "_anom_map": anom_map,
        "_res_3ch": np.stack([res_l_hp_3, res_b_hp_3, clip_hf_3], axis=-1),
        "_res_vis_rgb": res_vis_rgb,
        "_rl_signed": rl_signed,
    }
    return res_vis_rgb, info


def synthesize_ironbow_column_patch(
    rl_signed: np.ndarray,
    rng: np.random.Generator,
    *,
    is_positive: bool,
    inject_clip_ring: bool = False,
    l_left_range: tuple[float, float] = (55.0, 190.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a realistic col=True Ironbow patch and its column-median template from rl_signed."""
    out_h, out_w = rl_signed.shape[:2]
    xs = np.linspace(0.0, 1.0, out_w, dtype=np.float32)[None, :]
    ys = np.linspace(-0.5, 0.5, out_h, dtype=np.float32)[:, None]

    l_left = float(rng.uniform(l_left_range[0], l_left_range[1]))
    l_right_lo = min(246.0, l_left + 35.0)
    l_right = float(rng.uniform(l_right_lo, 248.0))
    gamma = float(rng.uniform(0.75, 1.25))
    taper_y = float(rng.uniform(-12.0, 12.0))

    l_tmpl = np.clip(l_left + (l_right - l_left) * (xs ** gamma) + taper_y * ys, 15.0, 250.0).astype(np.float32)

    drift = float(rng.uniform(-22.0, 22.0))
    res_scale = float(rng.uniform(0.75, 1.25))
    noise = rng.normal(0.0, 2.0, size=(out_h, out_w)).astype(np.float32)
    l_target = np.clip(l_tmpl + drift + rl_signed.astype(np.float32) * res_scale + noise, 0.0, 255.0)

    idx_tmpl = np.clip(np.round(l_tmpl), 0, 255).astype(np.uint8)
    idx_targ = np.clip(np.round(l_target), 0, 255).astype(np.uint8)
    tmpl_bgr = EMPIRICAL_IRONBOW_LUT[idx_tmpl].astype(np.float32)
    patch_bgr = EMPIRICAL_IRONBOW_LUT[idx_targ].astype(np.float32)

    if is_positive and inject_clip_ring:
        y0, y1 = min(5, out_h - 6), max(6, out_h - 5)
        x0, x1 = min(5, out_w - 6), max(6, out_w - 5)
        sub = rl_signed[y0:y1, x0:x1]
        if sub.size > 0:
            py_s, px_s = np.unravel_index(int(np.argmax(sub)), sub.shape)
            cy = int(y0 + py_s)
            cx = int(x0 + px_s)
            # Ensure local neighborhood sits in saturated bright yellow/white so ring looks authentic
            ry0, ry1 = max(0, cy - 6), min(out_h, cy + 7)
            rx0, rx1 = max(0, cx - 6), min(out_w, cx + 7)
            yy_g, xx_g = np.mgrid[ry0:ry1, rx0:rx1]
            halo = np.exp(-((yy_g - cy) ** 2 + (xx_g - cx) ** 2) / 14.0).astype(np.float32)
            l_local = np.clip(l_target[ry0:ry1, rx0:rx1] + 55.0 * halo, 210.0, 254.0)
            patch_bgr[ry0:ry1, rx0:rx1] = EMPIRICAL_IRONBOW_LUT[np.round(l_local).astype(np.uint8)].astype(np.float32)

            p_u8 = np.clip(np.round(patch_bgr), 0, 255).astype(np.uint8)
            cv2.rectangle(p_u8, (cx - 3, cy - 3), (cx + 3, cy + 3), (255, 255, 255), -1)
            c_val = int(rng.integers(115, 156))
            cv2.rectangle(p_u8, (cx - 1, cy - 1), (cx + 1, cy + 1), (c_val, c_val, c_val), -1)
            patch_bgr = cv2.GaussianBlur(p_u8, (3, 3), sigmaX=0.6).astype(np.float32)

    # Small random sub-pixel alignment jitter + JPEG compression noise
    if float(rng.random()) < 0.7:
        sx = float(rng.uniform(-1.2, 1.2))
        sy = float(rng.uniform(-1.2, 1.2))
        m_shift = np.array([[1.0, 0.0, sx], [0.0, 1.0, sy]], dtype=np.float32)
        patch_bgr = cv2.warpAffine(patch_bgr, m_shift, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if float(rng.random()) < 0.6:
        q = int(rng.integers(75, 96))
        ok, enc = cv2.imencode(".jpg", np.clip(np.round(patch_bgr), 0, 255).astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                patch_bgr = dec.astype(np.float32)

    return patch_bgr.astype(np.float32), tmpl_bgr.astype(np.float32)


def _warp_and_group_frame_panels(
    img_bgr: np.ndarray,
    panels: list[dict],
    out_w: int,
    out_h: int,
    border_px: int,
    clip_fn,
) -> dict:
    """Shared canonical warp + luminance/clipping + grid orientation helper."""
    bgr_frame = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR) if img_bgr.ndim == 2 else img_bgr
    n = len(panels)
    patches = np.zeros((n, out_h, out_w, 3), dtype=np.float32)
    lums = np.zeros((n, out_h, out_w), dtype=np.float32)
    clip_maps = np.zeros((n, out_h, out_w), dtype=np.float32)
    m_invs: list[np.ndarray] = []
    geoms = np.zeros((n, 4), dtype=np.float32)
    areas = np.zeros(n, dtype=np.float32)
    med_lums = np.zeros(n, dtype=np.float32)

    for i, p in enumerate(panels):
        patch, mat_inv, (cx, cy, short_s, long_s) = warp_panel_canonical(
            bgr_frame, p["points"], out_w=out_w, out_h=out_h
        )
        patches[i] = patch
        lum = _bt601_luminance(patch)
        lums[i] = lum
        clip_maps[i] = clip_fn(patch, lum)
        m_invs.append(mat_inv)
        geoms[i] = (cx, cy, short_s, long_s)
        areas[i] = max(1.0, short_s * long_s)
        inner_l = lum[border_px : out_h - border_px, border_px : out_w - border_px]
        med_lums[i] = float(np.median(inner_l)) if inner_l.size else float(np.median(lum))

    all_w, all_h = [], []
    for p in panels[: min(n, 16)]:
        ps = _normalize_points(p["points"])
        all_w.append(float(ps[:, 0].max() - ps[:, 0].min()))
        all_h.append(float(ps[:, 1].max() - ps[:, 1].min()))
    is_horiz_grid = bool(np.median(all_w) > 1.15 * np.median(all_h)) if all_w else False
    col_coord = geoms[:, 1] if is_horiz_grid else geoms[:, 0]
    row_coord = geoms[:, 0] if is_horiz_grid else geoms[:, 1]
    return {
        "n": n,
        "patches": patches,
        "lums": lums,
        "clip_maps": clip_maps,
        "m_invs": m_invs,
        "geoms": geoms,
        "areas": areas,
        "med_lums": med_lums,
        "col_coord": col_coord,
        "row_coord": row_coord,
    }


def _neighbor_indices_for_panel(i: int, ctx: dict) -> tuple[list[int], list[int]]:
    short_i = max(8.0, float(ctx["geoms"][i, 2]))
    area_i = float(ctx["areas"][i])
    coord_i = float(ctx["col_coord"][i])
    same_col_idx: list[int] = []
    sim_area_idx: list[int] = []
    for j in range(ctx["n"]):
        if j == i:
            continue
        area_ratio = float(ctx["areas"][j]) / area_i
        if 0.55 <= area_ratio <= 1.8:
            sim_area_idx.append(j)
            if abs(float(ctx["col_coord"][j]) - coord_i) <= 0.65 * short_i:
                same_col_idx.append(j)
    return same_col_idx, sim_area_idx


def compute_frame_column_residuals(
    img_bgr: np.ndarray,
    panels: list[dict],
    out_w: int = 32,
    out_h: int = 64,
    border_px: int = 2,
    return_patches: bool = False,
) -> list[dict]:
    """Compute column-detrended residual anomaly scores and shapes for all panels in a frame."""
    if not panels:
        return []

    ctx = _warp_and_group_frame_panels(img_bgr, panels, out_w, out_h, border_px, _clip_hf_map)
    n = ctx["n"]
    patches = ctx["patches"]
    lums = ctx["lums"]
    clip_maps = ctx["clip_maps"]
    m_invs = ctx["m_invs"]
    geoms = ctx["geoms"]
    med_lums = ctx["med_lums"]

    results: list[dict] = []
    for i in range(n):
        same_col_idx, sim_area_idx = _neighbor_indices_for_panel(i, ctx)
        if len(same_col_idx) >= 3:
            nbrs = same_col_idx
            tmpl_source = "col_median"
        elif len(sim_area_idx) >= 2:
            nbrs = sorted(sim_area_idx, key=lambda j: abs(float(med_lums[j]) - float(med_lums[i])))[:6]
            tmpl_source = "lum_knn"
        elif n >= 3:
            all_other = [j for j in range(n) if j != i]
            nbrs = sorted(all_other, key=lambda j: abs(float(med_lums[j]) - float(med_lums[i])))[:6]
            tmpl_source = "lum_knn_any"
        else:
            nbrs = []
            tmpl_source = "gaussian_self"

        if nbrs:
            m_bgr = np.median(patches[nbrs], axis=0).astype(np.float32)
        else:
            m_bgr = cv2.GaussianBlur(patches[i], (0, 0), sigmaX=7.0).astype(np.float32)
        m_l = _bt601_luminance(m_bgr)
        m_clip = _clip_hf_map(m_bgr, m_l)

        res_vis_rgb, info = compute_single_patch_residual_3ch(
            patches[i],
            m_bgr,
            border_px=border_px,
            _pre_lum_p=lums[i],
            _pre_clip_p=clip_maps[i],
            _pre_lum_m=m_l,
            _pre_clip_m=m_clip,
        )

        peak_canon = np.array([[[float(info["_px_int"] + border_px), float(info["_py_int"] + border_px)]]], dtype=np.float32)
        peak_img = cv2.perspectiveTransform(peak_canon, m_invs[i])[0, 0]

        rec: dict = {
            "n_col_nbrs": len(same_col_idx),
            "tmpl_source": tmpl_source,
            "med_lum": float(med_lums[i]),
            **{k: v for k, v in info.items() if not k.startswith("_")},
            "peak_x": float(peak_img[0]),
            "peak_y": float(peak_img[1]),
            "cx": float(geoms[i, 0]),
            "cy": float(geoms[i, 1]),
            "short_side": float(geoms[i, 2]),
            "long_side": float(geoms[i, 3]),
        }
        if return_patches:
            rec["_anom_map"] = info["_anom_map"]
            rec["_res_3ch"] = info["_res_3ch"]
            rec["_res_vis_rgb"] = res_vis_rgb
            rec["_res_vis_bgr"] = cv2.cvtColor(res_vis_rgb, cv2.COLOR_RGB2BGR)
            rec["_rl_signed"] = info["_rl_signed"]
            rec["_warped_bgr"] = patches[i]
            rec["_tmpl_bgr"] = m_bgr
            rec["_m_inv"] = m_invs[i]
        results.append(rec)

    return results


def compute_frame_local_y_multiscale(
    img_bgr: np.ndarray,
    panels: list[dict],
    out_w: int = 32,
    out_h: int = 64,
    border_px: int = 3,
    return_patches: bool = False,
) -> list[dict]:
    """Compute Local-Y linearly interpolated baseline + sigma=12 wide HP + multi-scale (9,13) clipping."""
    if not panels:
        return []

    ctx = _warp_and_group_frame_panels(img_bgr, panels, out_w, out_h, border_px, _clip_hf_multiscale_map)
    n = ctx["n"]
    patches = ctx["patches"]
    lums = ctx["lums"]
    clip_ms_maps = ctx["clip_maps"]
    m_invs = ctx["m_invs"]
    geoms = ctx["geoms"]
    med_lums = ctx["med_lums"]
    row_coord = ctx["row_coord"]

    y0, y1 = border_px, out_h - border_px
    x0, x1 = border_px, out_w - border_px
    wy0, wy1 = min(4, y0), max(out_h - 4, y1)
    wx0, wx1 = min(4, x0), max(out_w - 4, x1)

    results: list[dict] = []
    for i in range(n):
        same_col_idx, sim_area_idx = _neighbor_indices_for_panel(i, ctx)
        above = sorted([j for j in same_col_idx if float(row_coord[j]) < float(row_coord[i])], key=lambda j: float(row_coord[i]) - float(row_coord[j]))
        below = sorted([j for j in same_col_idx if float(row_coord[j]) > float(row_coord[i])], key=lambda j: float(row_coord[j]) - float(row_coord[i]))

        if above and below:
            interps = []
            for a in above[:3]:
                for b in below[:3]:
                    denom = max(1.0, float(row_coord[b]) - float(row_coord[a]))
                    w = (float(row_coord[i]) - float(row_coord[a])) / denom
                    interps.append((1.0 - w) * patches[a] + w * patches[b])
            m_bgr_loc = np.median(interps, axis=0).astype(np.float32)
            tmpl_source = "col_interp"
        elif len(same_col_idx) >= 2:
            near = sorted(same_col_idx, key=lambda j: abs(float(row_coord[j]) - float(row_coord[i])))[:3]
            m_bgr_loc = np.median(patches[near], axis=0).astype(np.float32)
            tmpl_source = "col_near"
        elif len(sim_area_idx) >= 2:
            nbrs = sorted(sim_area_idx, key=lambda j: abs(float(med_lums[j]) - float(med_lums[i])))[:6]
            m_bgr_loc = np.median(patches[nbrs], axis=0).astype(np.float32)
            tmpl_source = "lum_knn"
        elif n >= 3:
            all_other = [j for j in range(n) if j != i]
            nbrs = sorted(all_other, key=lambda j: abs(float(med_lums[j]) - float(med_lums[i])))[:6]
            m_bgr_loc = np.median(patches[nbrs], axis=0).astype(np.float32)
            tmpl_source = "lum_knn_any"
        else:
            m_bgr_loc = cv2.GaussianBlur(patches[i], (0, 0), sigmaX=7.0).astype(np.float32)
            tmpl_source = "gaussian_self"

        m_l_loc = _bt601_luminance(m_bgr_loc)
        m_clip_loc = _clip_hf_multiscale_map(m_bgr_loc, m_l_loc)

        rl = (lums[i] - m_l_loc).astype(np.float32)
        b_i, g_i, r_i = patches[i, ..., 0], patches[i, ..., 1], patches[i, ..., 2]
        m_b_loc = m_bgr_loc[..., 0]
        rb = ((b_i - m_b_loc) * ((r_i > 205.0) & (g_i > 175.0)).astype(np.float32)).astype(np.float32)

        rl_pos = np.maximum(0.0, rl).astype(np.float32)
        rb_pos = np.maximum(0.0, rb).astype(np.float32)
        rl_hp12_3 = cv2.blur(np.maximum(0.0, rl_pos - cv2.GaussianBlur(rl_pos, (0, 0), sigmaX=12.0)), (3, 3)).astype(np.float32)
        rb_hp12_3 = cv2.blur(np.maximum(0.0, rb_pos - cv2.GaussianBlur(rb_pos, (0, 0), sigmaX=12.0)), (3, 3)).astype(np.float32)
        clip_ms_3 = cv2.blur(np.maximum(0.0, clip_ms_maps[i] - m_clip_loc), (3, 3)).astype(np.float32)

        anom_loc_map = np.maximum.reduce([rl_hp12_3, 0.35 * rb_hp12_3, 1.35 * clip_ms_3]).astype(np.float32)
        loc_rl_peak = float(np.max(rl_hp12_3[y0:y1, x0:x1]))
        loc_rb_peak = float(np.max(rb_hp12_3[y0:y1, x0:x1]))
        loc_hp12_peak = float(max(loc_rl_peak, 0.35 * loc_rb_peak))
        clip_ms_peak3 = float(np.max(clip_ms_3[y0:y1, x0:x1]))

        whole_in = rl[wy0:wy1, wx0:wx1]
        whole_dl = float(np.median(whole_in)) if whole_in.size else 0.0
        whole_dl_q25 = float(np.quantile(whole_in, 0.25)) if whole_in.size else 0.0
        whole_hot_score = float(1.4 * whole_dl) if (whole_dl >= 22.0 and whole_dl_q25 >= 10.0) else 0.0

        bstats = _blob_and_border_stats(anom_loc_map[y0:y1, x0:x1], border_px)
        loc_hp_adj = loc_hp12_peak * (0.45 if bstats["is_border_strip"] else 1.0)
        loc_combined_score = float(max(loc_hp_adj, 1.45 * clip_ms_peak3, whole_hot_score))

        rec: dict = {
            "tmpl_source": tmpl_source,
            "loc_hp12_peak": loc_hp12_peak,
            "loc_hp_adj": float(loc_hp_adj),
            "loc_rl_peak": loc_rl_peak,
            "loc_rb_peak": loc_rb_peak,
            "clip_ms_peak3": clip_ms_peak3,
            "whole_dl": whole_dl,
            "whole_dl_q25": whole_dl_q25,
            "whole_hot_score": whole_hot_score,
            "loc_blob_area": int(bstats["blob_area"]),
            "loc_dist_to_border": int(bstats["dist_to_border"]),
            "loc_is_border_strip": int(bstats["is_border_strip"]),
            "loc_combined_score": loc_combined_score,
            "cx": float(geoms[i, 0]),
            "cy": float(geoms[i, 1]),
            "short_side": float(geoms[i, 2]),
            "long_side": float(geoms[i, 3]),
        }
        if return_patches:
            rec["_loc_anom_map"] = anom_loc_map
            rec["_loc_tmpl_bgr"] = m_bgr_loc
            rec["_warped_bgr"] = patches[i]
            rec["_m_inv"] = m_invs[i]
        results.append(rec)

    return results


def _select_local_y_template(
    i: int,
    ctx: dict,
    same_col_idx: list[int],
    sim_area_idx: list[int],
) -> tuple[np.ndarray, str]:
    """Select the Local-Y linearly interpolated column baseline patch for panel i."""
    patches = ctx["patches"]
    med_lums = ctx["med_lums"]
    row_coord = ctx["row_coord"]
    n = ctx["n"]

    above = sorted([j for j in same_col_idx if float(row_coord[j]) < float(row_coord[i])], key=lambda j: float(row_coord[i]) - float(row_coord[j]))
    below = sorted([j for j in same_col_idx if float(row_coord[j]) > float(row_coord[i])], key=lambda j: float(row_coord[j]) - float(row_coord[i]))

    if above and below:
        interps = []
        for a in above[:3]:
            for b in below[:3]:
                denom = max(1.0, float(row_coord[b]) - float(row_coord[a]))
                w = (float(row_coord[i]) - float(row_coord[a])) / denom
                interps.append((1.0 - w) * patches[a] + w * patches[b])
        return np.median(interps, axis=0).astype(np.float32), "col_interp"
    if len(same_col_idx) >= 2:
        near = sorted(same_col_idx, key=lambda j: abs(float(row_coord[j]) - float(row_coord[i])))[:3]
        return np.median(patches[near], axis=0).astype(np.float32), "col_near"
    if len(sim_area_idx) >= 2:
        nbrs = sorted(sim_area_idx, key=lambda j: abs(float(med_lums[j]) - float(med_lums[i])))[:6]
        return np.median(patches[nbrs], axis=0).astype(np.float32), "lum_knn"
    if n >= 3:
        all_other = [j for j in range(n) if j != i]
        nbrs = sorted(all_other, key=lambda j: abs(float(med_lums[j]) - float(med_lums[i])))[:6]
        return np.median(patches[nbrs], axis=0).astype(np.float32), "lum_knn_any"
    return cv2.GaussianBlur(patches[i], (0, 0), sigmaX=7.0).astype(np.float32), "gaussian_self"


def compute_frame_v6_multichannel(
    img_bgr: np.ndarray,
    panels: list[dict],
    out_w: int = 32,
    out_h: int = 64,
    return_patches: bool = False,
) -> list[dict]:
    """Compute v6 median-centered 6-channel strict-interior physics features for all panels in a frame."""
    if not panels:
        return []

    ctx = _warp_and_group_frame_panels(img_bgr, panels, out_w, out_h, 3, _clip_hf_multiscale_map)
    n = ctx["n"]
    patches = ctx["patches"]
    lums = ctx["lums"]
    clip_ms_maps = ctx["clip_maps"]
    m_invs = ctx["m_invs"]
    geoms = ctx["geoms"]

    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    y4, y4b = 4, out_h - 4
    x4, x4b = 4, out_w - 4
    y5, y5b = 5, out_h - 5
    x5, x5b = 5, out_w - 5

    results: list[dict] = []
    for i in range(n):
        same_col_idx, sim_area_idx = _neighbor_indices_for_panel(i, ctx)
        m_bgr_loc, tmpl_source = _select_local_y_template(i, ctx, same_col_idx, sim_area_idx)
        m_l_loc = _bt601_luminance(m_bgr_loc)
        m_clip_loc = _clip_hf_multiscale_map(m_bgr_loc, m_l_loc)

        # 1. Median-centered luminance residual (neutralizes DC offsets & border bleed)
        rl_raw = (lums[i] - m_l_loc).astype(np.float32)
        dc_l = float(np.median(rl_raw[y4:y4b, x4:x4b]))
        rl_mc = np.maximum(0.0, rl_raw - dc_l).astype(np.float32)
        hp55_2 = cv2.blur(np.maximum(0.0, rl_mc - cv2.GaussianBlur(rl_mc, (0, 0), sigmaX=5.5)), (2, 2)).astype(np.float32)
        hp12_3 = cv2.blur(np.maximum(0.0, rl_mc - cv2.GaussianBlur(rl_mc, (0, 0), sigmaX=12.0)), (3, 3)).astype(np.float32)

        # 2. Full-strength Bright-Zone Blue-channel residual
        b_i, g_i, r_i = patches[i, ..., 0], patches[i, ..., 1], patches[i, ..., 2]
        bright_m = ((r_i > 205.0) & (g_i > 170.0)).astype(np.float32)
        rb_raw = (b_i - m_bgr_loc[..., 0]).astype(np.float32)
        dc_b = float(np.median(rb_raw[y4:y4b, x4:x4b]))
        rb_mc = (np.maximum(0.0, rb_raw - dc_b) * bright_m).astype(np.float32)
        blue_hp55_2 = cv2.blur(np.maximum(0.0, rb_mc - cv2.GaussianBlur(rb_mc, (0, 0), sigmaX=5.5)), (2, 2)).astype(np.float32)

        # 3. Tight 2x2 multi-scale overexposure bullseye clipping
        clip2 = cv2.blur(np.maximum(0.0, clip_ms_maps[i] - m_clip_loc), (2, 2)).astype(np.float32)

        # 4. Within-panel interior morphological Top-Hat (immune to neighbor shift)
        th_l_2 = cv2.blur(
            np.maximum(0.0, cv2.morphologyEx(lums[i], cv2.MORPH_TOPHAT, k11) - cv2.morphologyEx(m_l_loc, cv2.MORPH_TOPHAT, k11)),
            (2, 2),
        ).astype(np.float32)
        th_b_2 = cv2.blur(
            np.maximum(0.0, cv2.morphologyEx(b_i, cv2.MORPH_TOPHAT, k11) - cv2.morphologyEx(m_bgr_loc[..., 0], cv2.MORPH_TOPHAT, k11)) * bright_m,
            (2, 2),
        ).astype(np.float32)

        hp55_in5 = float(np.max(hp55_2[y5:y5b, x5:x5b]))
        hp12_in5 = float(np.max(hp12_3[y5:y5b, x5:x5b]))
        hp55_in4 = float(np.max(hp55_2[y4:y4b, x4:x4b]))
        hp12_in4 = float(np.max(hp12_3[y4:y4b, x4:x4b]))
        blue_in5 = float(np.max(blue_hp55_2[y5:y5b, x5:x5b]))
        blue_q90_in5 = float(np.quantile(blue_hp55_2[y5:y5b, x5:x5b], 0.90))
        blue_contrast_in5 = float(max(0.0, blue_in5 - blue_q90_in5))
        clip2_in4 = float(np.max(clip2[y4:y4b, x4:x4b]))
        th_l_in5 = float(np.max(th_l_2[y5:y5b, x5:x5b]))
        th_b_in5 = float(np.max(th_b_2[y5:y5b, x5:x5b]))

        anom_v6_map = np.maximum.reduce(
            [hp55_2, hp12_3, 0.62 * blue_hp55_2, 1.45 * clip2, 1.15 * th_l_2]
        ).astype(np.float32)
        bstats = _blob_and_border_stats(anom_v6_map[y5:y5b, x5:x5b], border_px=5)
        raw_v6_score = float(
            max(
                hp55_in5,
                hp12_in5,
                0.62 * blue_contrast_in5,
                1.45 * clip2_in4,
                1.15 * th_l_in5,
            )
        )
        if bstats["is_border_strip"] and clip2_in4 < 30.0:
            v6_in5_score = raw_v6_score * 0.45
        else:
            v6_in5_score = raw_v6_score

        rec: dict = {
            "tmpl_source": tmpl_source,
            "dc_l": dc_l,
            "dc_b": dc_b,
            "hp55_in5": hp55_in5,
            "hp12_in5": hp12_in5,
            "hp55_in4": hp55_in4,
            "hp12_in4": hp12_in4,
            "blue_in5": blue_in5,
            "blue_contrast_in5": blue_contrast_in5,
            "clip2_in4": clip2_in4,
            "th_l_in5": th_l_in5,
            "th_b_in5": th_b_in5,
            "v6_blob_area": int(bstats["blob_area"]),
            "v6_dist_to_border": int(bstats["dist_to_border"]),
            "v6_is_border_strip": int(bstats["is_border_strip"]),
            "v6_in5_score": float(v6_in5_score),
            "cx": float(geoms[i, 0]),
            "cy": float(geoms[i, 1]),
            "short_side": float(geoms[i, 2]),
            "long_side": float(geoms[i, 3]),
        }
        if return_patches:
            rec["_v6_anom_map"] = anom_v6_map
            rec["_loc_tmpl_bgr"] = m_bgr_loc
            rec["_warped_bgr"] = patches[i]
            rec["_m_inv"] = m_invs[i]
        results.append(rec)

    return results
