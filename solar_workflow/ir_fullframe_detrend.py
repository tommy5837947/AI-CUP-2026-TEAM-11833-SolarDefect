"""Full-frame col=True gradient detrending and 0/180-degree symmetric Multi-View alignment."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

import cv2
import numpy as np

from .ir_col_detrend import (
    _bt601_luminance,
    _clip_hf_multiscale_map,
    _neighbor_indices_for_panel,
    _select_local_y_template,
    _warp_and_group_frame_panels,
)


def _norm_pts_f32(points: Iterable[Iterable[float]]) -> np.ndarray:
    pts = np.asarray(list(points), dtype=np.float32).reshape(-1, 2)
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts[0], pts[1]
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return pts


def detrend_col_true_frame(
    img_bgr: np.ndarray,
    panels: list[dict],
    *,
    base_gray: float = 135.0,
    clip_gain: float = 1.6,
    out_w: int = 32,
    out_h: int = 64,
) -> np.ndarray:
    """Flatten pseudo-color col=True gradients onto a neutral grayscale canvas preserving hotspots and bullseyes."""
    h, w = img_bgr.shape[:2]
    if not panels:
        return cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

    ctx = _warp_and_group_frame_panels(img_bgr, panels, out_w, out_h, 3, _clip_hf_multiscale_map)
    lums = ctx["lums"]
    clip_maps = ctx["clip_maps"]
    m_invs = ctx["m_invs"]

    canvas = np.zeros((h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)

    for i, p in enumerate(panels):
        same_col_idx, sim_area_idx = _neighbor_indices_for_panel(i, ctx)
        m_bgr_loc, _ = _select_local_y_template(i, ctx, same_col_idx, sim_area_idx)
        m_l_loc = _bt601_luminance(m_bgr_loc)
        m_clip_loc = _clip_hf_multiscale_map(m_bgr_loc, m_l_loc)

        rl = (lums[i] - m_l_loc).astype(np.float32)
        clip_boost = np.maximum(0.0, clip_maps[i] - m_clip_loc).astype(np.float32)
        flat_patch = np.clip(base_gray + rl + clip_gain * clip_boost, 15.0, 255.0).astype(np.float32)

        warped = cv2.warpPerspective(
            flat_patch,
            m_invs[i],
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        pts_i = np.round(_norm_pts_f32(p["points"])).astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts_i], 1)
        mb = mask > 0
        canvas[mb] += warped[mb]
        weight[mb] += 1.0

    valid = weight > 0
    out_gray = np.zeros((h, w), dtype=np.uint8)
    out_gray[valid] = np.clip(np.round(canvas[valid] / weight[valid]), 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(out_gray, cv2.COLOR_GRAY2BGR)


def map_point_0_180(x: float, y: float, w: int, h: int, rot180: bool, dx: int, dy: int) -> tuple[float, float]:
    """Map image point (x, y) under optional 180-degree rotation followed by translation (dx, dy)."""
    if rot180:
        rx = (float(w) - 1.0) - float(x)
        ry = (float(h) - 1.0) - float(y)
    else:
        rx = float(x)
        ry = float(y)
    return rx + float(dx), ry + float(dy)


def build_0_180_multiview_graph(
    frame_ids: list[str],
    gray_by_fid: dict[str, np.ndarray],
    by_frame_panels: dict[str, list[dict]],
    feat_by_tok: dict[str, dict],
    *,
    mode: str = "col_true",
) -> tuple[dict[str, list[dict]], dict]:
    """Build symmetric 0-deg + 180-deg overlapping Multi-View graph verified by NCC and panel matching."""
    small = {fid: cv2.resize(gray_by_fid[fid], (160, 128), interpolation=cv2.INTER_AREA) for fid in frame_ids}
    edge_map: dict[tuple[str, str], dict] = {}
    coarse_candidates = 0

    for i, fid_a in enumerate(frame_ids):
        ga = gray_by_fid[fid_a]
        h, w = ga.shape[:2]
        x0_f = w // 4
        y0_f = max(8, int(round(h * 146.0 / 512.0)))
        pw_f = w // 2
        ph_f = max(16, int(round(h * 220.0 / 512.0)))
        pa_list = by_frame_panels[fid_a]
        if not pa_list:
            continue

        patch_s0 = small[fid_a][32:96, 40:120]
        if float(patch_s0.std()) < 8.0:
            continue
        patch_s180 = cv2.rotate(patch_s0, cv2.ROTATE_180)
        patch_f0 = ga[y0_f : y0_f + ph_f, x0_f : x0_f + pw_f]
        patch_f180 = cv2.rotate(patch_f0, cv2.ROTATE_180)

        for j, fid_b in enumerate(frame_ids):
            if i == j:
                continue
            sb = small[fid_b]
            gb = gray_by_fid[fid_b]
            pb_list = by_frame_panels[fid_b]
            if gb.shape[:2] != (h, w) or not pb_list:
                continue

            best_edge = None
            for rot180, p_s, p_f in ((False, patch_s0, patch_f0), (True, patch_s180, patch_f180)):
                if float(cv2.matchTemplate(sb, p_s, cv2.TM_CCOEFF_NORMED).max()) < 0.90:
                    continue
                coarse_candidates += 1

                res_f = cv2.matchTemplate(gb, p_f, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res_f)
                ncc_thr = 0.93 if mode == "col_true" else 0.94
                if float(max_val) < ncc_thr:
                    continue

                if rot180:
                    dx = int(max_loc[0] - (w - x0_f - pw_f))
                    dy = int(max_loc[1] - (h - y0_f - ph_f))
                else:
                    dx = int(max_loc[0] - x0_f)
                    dy = int(max_loc[1] - y0_f)

                sa_sc, sb_sc, la_vals, lb_vals = [], [], [], []
                margin = max(6.0, min(w, h) * 0.012)
                for pa in pa_list:
                    tok_a = pa["panel_token"]
                    fa = feat_by_tok[tok_a]
                    px, py = map_point_0_180(float(fa["cx"]), float(fa["cy"]), w, h, rot180, dx, dy)
                    if not (margin <= px <= (w - margin) and margin <= py <= (h - margin)):
                        continue
                    best_tok = None
                    best_d = 12.0
                    for pb in pb_list:
                        btok = pb["panel_token"]
                        fb = feat_by_tok[btok]
                        d = math.hypot(float(fb["cx"]) - px, float(fb["cy"]) - py)
                        if d < best_d:
                            best_d = d
                            best_tok = btok
                    if best_tok is not None:
                        fb = feat_by_tok[best_tok]
                        if "score" in fa and "score" in fb:
                            sa_sc.append(float(fa["score"]))
                            sb_sc.append(float(fb["score"]))
                        la_vals.append(float(fa.get("med_lum", 0.0)))
                        lb_vals.append(float(fb.get("med_lum", 0.0)))

                n_matched = len(la_vals)
                if mode == "col_true":
                    if n_matched < 20:
                        continue
                    score_corr: float | None = None
                    if len(sa_sc) >= 20:
                        aa = np.asarray(sa_sc, dtype=np.float64)
                        bb = np.asarray(sb_sc, dtype=np.float64)
                        if float(aa.std()) > 2.0 and float(bb.std()) > 2.0:
                            score_corr = float(np.corrcoef(aa, bb)[0, 1])
                    la = np.asarray(la_vals, dtype=np.float64)
                    lb = np.asarray(lb_vals, dtype=np.float64)
                    lum_corr = float(np.corrcoef(la, lb)[0, 1]) if (float(la.std()) > 1.5 and float(lb.std()) > 1.5) else 1.0
                    ok = (score_corr >= 0.55) if (score_corr is not None) else (lum_corr >= 0.70)
                    corr_used = score_corr if (score_corr is not None) else lum_corr
                    if not ok:
                        continue
                else:
                    min_m = 6 if len(pa_list) < 28 else 15
                    if n_matched < min_m:
                        continue
                    la = np.asarray(la_vals, dtype=np.float64)
                    lb = np.asarray(lb_vals, dtype=np.float64)
                    lum_corr = float(np.corrcoef(la, lb)[0, 1]) if (float(la.std()) > 1.5 and float(lb.std()) > 1.5) else 1.0
                    if lum_corr < 0.70:
                        continue
                    corr_used = lum_corr

                cand = {
                    "partner": fid_b,
                    "rot180": bool(rot180),
                    "dx": dx,
                    "dy": dy,
                    "ncc": float(max_val),
                    "corr": float(corr_used),
                    "n_matched": int(n_matched),
                }
                if best_edge is None or cand["ncc"] > best_edge["ncc"]:
                    best_edge = cand

            if best_edge is not None:
                edge_map[(fid_a, fid_b)] = best_edge

    # Symmetrize both 0-deg and 180-deg directed edges.
    # For rot180=False: xb = xa + dx => xa = xb - dx.
    # For rot180=True:  xb = (w-1-xa) + dx => xa = (w-1-xb) + dx (dx, dy unchanged).
    sym_added = 0
    for (fid_a, fid_b), info in list(edge_map.items()):
        if (fid_b, fid_a) not in edge_map:
            rot180 = bool(info["rot180"])
            inv_dx = int(info["dx"]) if rot180 else -int(info["dx"])
            inv_dy = int(info["dy"]) if rot180 else -int(info["dy"])
            edge_map[(fid_b, fid_a)] = {
                "partner": fid_a,
                "rot180": rot180,
                "dx": inv_dx,
                "dy": inv_dy,
                "ncc": float(info["ncc"]),
                "corr": float(info["corr"]),
                "n_matched": int(info["n_matched"]),
            }
            sym_added += 1

    adj: dict[str, list[dict]] = defaultdict(list)
    for (fid_a, _), info in sorted(edge_map.items()):
        adj[fid_a].append(info)

    deg_vals = [len(adj[fid]) for fid in frame_ids]
    n_rot180 = sum(1 for info in edge_map.values() if info["rot180"])
    all_nccs = [info["ncc"] for info in edge_map.values()]
    all_corrs = [info["corr"] for info in edge_map.values()]
    summary = {
        "mode": mode,
        "n_frames": len(frame_ids),
        "n_frames_with_partner": sum(1 for d in deg_vals if d > 0),
        "coarse_candidates": coarse_candidates,
        "verified_directed_edges": len(edge_map),
        "rot180_directed_edges": n_rot180,
        "symmetrized_added": sym_added,
        "partner_degree_quantiles": np.quantile(deg_vals, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]).round(2).tolist() if deg_vals else [],
        "verified_ncc_quantiles": np.quantile(all_nccs, [0.1, 0.5, 0.9]).round(4).tolist() if all_nccs else [],
        "verified_corr_quantiles": np.quantile(all_corrs, [0.1, 0.5, 0.9]).round(4).tolist() if all_corrs else [],
    }
    return dict(adj), summary
