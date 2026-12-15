"""Physical 1/3-module stripe features and BERTScore-optimal hotspot root-cause classification."""
from __future__ import annotations

import math
from typing import Iterable

import cv2
import numpy as np

REASON_G03 = "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。"
REASON_G04 = "推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。"
REASON_G02 = "推測模組內部存在隱裂或電性異常，導致該區域電阻偏高而發熱。"


def compute_oriented_stripe_features(gray: np.ndarray, points: Iterable[Iterable[float]]) -> dict[str, float]:
    """Warp polygon into upright canonical coordinates and extract 1/3-stripe and Top-Hat contrast metrics."""
    pts = np.asarray(list(points), dtype=np.float32).reshape(-1, 2)
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts[0], pts[1]
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    if len(pts) < 3 or gray is None or gray.size == 0:
        return {"stripe3_z": 0.0, "stripe3_q25d": 0.0, "hot_frac": 0.0, "tophat_peak": 0.0, "p99_med": 0.0}

    rect = cv2.minAreaRect(pts)
    _, (rw, rh), _ = rect
    if rw < 4 or rh < 4:
        return {"stripe3_z": 0.0, "stripe3_q25d": 0.0, "hot_frac": 0.0, "tophat_peak": 0.0, "p99_med": 0.0}

    box = cv2.boxPoints(rect)
    width = max(12, int(round(min(rw, rh))))
    height = max(18, int(round(max(rw, rh))))
    d01 = float(np.linalg.norm(box[1] - box[0]))
    d12 = float(np.linalg.norm(box[2] - box[1]))
    if d01 <= d12:
        src = np.array([box[0], box[1], box[2], box[3]], dtype=np.float32)
    else:
        src = np.array([box[1], box[2], box[3], box[0]], dtype=np.float32)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    patch = cv2.warpPerspective(gray, mat, (width, height), flags=cv2.INTER_LINEAR).astype(np.float32)

    mx = max(1, int(round(width * 0.08)))
    my = max(1, int(round(height * 0.08)))
    inner = patch[my : height - my, mx : width - mx]
    if inner.size < 16:
        inner = patch

    q50 = float(np.median(inner))
    q99 = float(np.quantile(inner, 0.99))
    p99_med = q99 - q50
    hot_frac = float(np.mean(inner > q50 + max(8.0, 0.45 * p99_med)))

    ih, iw = inner.shape
    stripe3_z = 0.0
    stripe3_q25d = 0.0
    for axis in (1, 0):
        dim = iw if axis == 1 else ih
        if dim < 6:
            continue
        splits = []
        for idx in range(3):
            s0 = int(idx * dim / 3)
            s1 = max(s0 + 1, int((idx + 1) * dim / 3))
            sl = inner[:, s0:s1] if axis == 1 else inner[s0:s1, :]
            splits.append(sl)
        meds = [float(np.median(s)) for s in splits]
        q25s = [float(np.quantile(s, 0.25)) for s in splits]
        best_i = int(np.argmax(meds))
        other = np.concatenate([splits[j].ravel() for j in range(3) if j != best_i])
        om = float(np.median(other))
        omad = float(np.median(np.abs(other - om))) + 1.5
        cz = (meds[best_i] - om) / omad
        cq = q25s[best_i] - om
        if cq > stripe3_q25d:
            stripe3_q25d = cq
            stripe3_z = max(stripe3_z, cz)

    ksize = max(3, min(15, (min(ih, iw) // 3) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    tophat = cv2.morphologyEx(inner, cv2.MORPH_TOPHAT, kernel)
    tophat_peak = float(np.max(tophat))

    return {
        "stripe3_z": float(stripe3_z),
        "stripe3_q25d": float(stripe3_q25d),
        "hot_frac": float(hot_frac),
        "tophat_peak": float(tophat_peak),
        "p99_med": float(p99_med),
    }


def is_bypass_stripe(stripe_feats: dict[str, float]) -> bool:
    """Return True when physical 1/3-module stripe contrast indicates bypass-diode activation."""
    return (
        stripe_feats["stripe3_z"] >= 6.5
        and stripe_feats["stripe3_q25d"] >= 15.0
        and stripe_feats["hot_frac"] >= 0.18
    )


def classify_hotspot_reason(
    stripe_feats: dict[str, float],
    paired_eo_cracks: list[dict],
    hotspot_box: tuple[float, float, float, float],
    ir_wh: tuple[int, int],
    eo_wh: tuple[int, int] | None,
    n_frame_hotspots: int,
) -> tuple[str, str]:
    """Classify IR hotspot root cause using physical 1/3-stripe signature and spatial EO crack alignment."""
    if is_bypass_stripe(stripe_feats):
        return ("G03_bypass_stripe", REASON_G03)

    if paired_eo_cracks:
        if n_frame_hotspots <= 1 or eo_wh is None or ir_wh[0] <= 0 or ir_wh[1] <= 0 or eo_wh[0] <= 0 or eo_wh[1] <= 0:
            return ("G04_crack_induced", REASON_G04)
        hx = (hotspot_box[0] + hotspot_box[2]) * 0.5 / float(ir_wh[0])
        hy = (hotspot_box[1] + hotspot_box[3]) * 0.5 / float(ir_wh[1])
        min_dist = float("inf")
        for crack in paired_eo_cracks:
            bx = crack["box"]
            cx = (bx[0] + bx[2]) * 0.5 / float(eo_wh[0])
            cy = (bx[1] + bx[3]) * 0.5 / float(eo_wh[1])
            min_dist = min(min_dist, math.hypot(hx - cx, hy - cy))
        if min_dist <= 0.35:
            return ("G04_crack_induced", REASON_G04)

    return ("G02_microcrack_electrical", REASON_G02)
