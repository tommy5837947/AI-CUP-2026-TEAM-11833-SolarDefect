"""Prepare 6th bullseye channel (test_clip_ch.npy), zero-MV-leakage col=True folds, and Round-2 pseudo-labels."""
from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from .analyze_wave2_calibrated_qa import bg50_center
from .ir_col_detrend import (
    _bt601_luminance,
    _clip_hf_multiscale_map,
    _neighbor_indices_for_panel,
    _select_local_y_template,
    _warp_and_group_frame_panels,
)
from .ir_context_patch import _norm_pts_f32, canonical_portrait_quad
from .ir_fullframe_detrend import map_point_0_180

PROJECT_DIR = Path("/mnt/d/AI/AI cup/solar")
TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")


def compute_col_true_clip_canvas(img_bgr: np.ndarray, panels: list[dict], out_w: int = 32, out_h: int = 64) -> np.ndarray:
    """Project per-panel clip_boost = max(0, clip_map - neighbor_clip_map) onto full-frame uint8 canvas (*3.0)."""
    h, w = img_bgr.shape[:2]
    if not panels:
        return np.zeros((h, w), dtype=np.uint8)

    ctx = _warp_and_group_frame_panels(img_bgr, panels, out_w, out_h, 3, _clip_hf_multiscale_map)
    clip_maps = ctx["clip_maps"]
    m_invs = ctx["m_invs"]

    canvas = np.zeros((h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)
    for i, p in enumerate(panels):
        same_col_idx, sim_area_idx = _neighbor_indices_for_panel(i, ctx)
        m_bgr_loc, _ = _select_local_y_template(i, ctx, same_col_idx, sim_area_idx)
        m_l_loc = _bt601_luminance(m_bgr_loc)
        m_clip_loc = _clip_hf_multiscale_map(m_bgr_loc, m_l_loc)
        clip_boost = np.maximum(0.0, clip_maps[i] - m_clip_loc).astype(np.float32)

        warped = cv2.warpPerspective(
            clip_boost,
            m_invs[i],
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        pts_i = np.round(_norm_pts_f32(p["points"])).astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts_i], 1)
        mb = mask > 0
        canvas[mb] += warped[mb]
        weight[mb] += 1.0

    valid = weight > 0
    out_f = np.zeros((h, w), dtype=np.float32)
    out_f[valid] = canvas[valid] / weight[valid]
    return np.clip(np.round(out_f * 3.0), 0.0, 255.0).astype(np.uint8)


def build_test_clip_channel(
    test_panels: list[dict],
    is_pc_by_fid: dict[str, int],
    out_path: Path,
    *,
    out_w: int = 128,
    out_h: int = 192,
    margin_x: int = 32,
    margin_y: int = 40,
) -> dict:
    t0 = time.time()
    by_fid: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for idx, p in enumerate(test_panels):
        by_fid[p["frame_id"]].append((idx, p))

    dst_quad = np.array(
        [
            [margin_x, margin_y],
            [out_w - margin_x, margin_y],
            [out_w - margin_x, out_h - margin_y],
            [margin_x, out_h - margin_y],
        ],
        dtype=np.float32,
    )

    clip_all = np.zeros((len(test_panels), out_h, out_w), dtype=np.uint8)
    raw_dir = PROJECT_DIR / "data/raw/9_30_test_set/test/IR/image"

    n_ct_frames = 0
    nonzero_ct_panels = 0
    for fid in sorted(by_fid):
        if is_pc_by_fid[fid] != 1:
            continue
        n_ct_frames += 1
        img_bgr = cv2.imread(str(raw_dir / f"{fid}.jpg"), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(raw_dir / f"{fid}.jpg")
        indexed_panels = by_fid[fid]
        frame_panels = [p for _, p in indexed_panels]
        clip_full = compute_col_true_clip_canvas(img_bgr, frame_panels)

        for global_i, p in indexed_panels:
            src_quad = canonical_portrait_quad(p["points"])
            mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
            warped = cv2.warpPerspective(
                clip_full,
                mat,
                (out_w, out_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            clip_all[global_i] = warped
            if int(warped.max()) > 0:
                nonzero_ct_panels += 1

    np.save(out_path, clip_all)
    stats = {
        "shape": list(clip_all.shape),
        "n_ct_frames": n_ct_frames,
        "nonzero_ct_panels": nonzero_ct_panels,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[wave3/clip_ch] {stats}", flush=True)
    return stats


def partition_mv_components(ct_fids: list[str], adj: dict[str, list[dict]]) -> dict[str, str]:
    """Partition col=True frames into 3 MV-disjoint folds (CT_F0, CT_F1, CT_F2) via greedy LPT on connected components."""
    seen: set[str] = set()
    comps: list[list[str]] = []
    for f in sorted(ct_fids):
        if f in seen:
            continue
        q: deque[str] = deque([f])
        comp: list[str] = []
        seen.add(f)
        while q:
            u = q.popleft()
            comp.append(u)
            for e in adj.get(u, []):
                v = e["partner"]
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        comps.append(comp)

    comps.sort(key=lambda c: (-len(c), c[0]))
    fold_names = ("CT_F0", "CT_F1", "CT_F2")
    fold_sizes = [0, 0, 0]
    fold_by_fid: dict[str, str] = {}
    for comp in comps:
        bi = min(range(3), key=lambda k: (fold_sizes[k], k))
        fold_sizes[bi] += len(comp)
        for fid in comp:
            fold_by_fid[fid] = fold_names[bi]

    cross_fold_edges = 0
    for fid, edges in adj.items():
        for e in edges:
            if fold_by_fid[fid] != fold_by_fid[e["partner"]]:
                cross_fold_edges += 1
    assert cross_fold_edges == 0, f"MV leakage across folds: {cross_fold_edges} edges"
    print(f"[wave3/ct_folds] comps={len(comps)} fold_sizes={dict(zip(fold_names, fold_sizes))} cross_fold_edges={cross_fold_edges}", flush=True)
    return fold_by_fid


def main() -> None:
    t0 = time.time()
    cache_dir = TMP_ROOT / "wave2_ir_context"
    test_panels = json.loads((PROJECT_DIR / "outputs/predictions/stage3_full_fixed/stage1_ir_test_panels.json").read_text(encoding="utf-8"))
    test_meta = json.loads((cache_dir / "test_meta.json").read_text(encoding="utf-8"))
    cal_rows = list(csv.DictReader((PROJECT_DIR / "outputs/predictions/wave2_ir_context/test_calibrated_mv_scores.csv").open(encoding="utf-8-sig")))
    w2_rows = list(csv.DictReader((PROJECT_DIR / "outputs/predictions/wave2_ir_context/test_context_scores.csv").open(encoding="utf-8-sig")))
    swin_rows = list(csv.DictReader((PROJECT_DIR / "outputs/predictions/wave2_ir_context/test_swin_scores.csv").open(encoding="utf-8-sig")))
    ct_v5_by_tok = {
        r["panel_token"]: r
        for r in csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_v5_multiscale/col_true_v5_scores.csv").open(encoding="utf-8-sig"))
    }
    mv_graph = json.loads((PROJECT_DIR / "outputs/predictions/wave1_ir_2class_seg/mv_graph_0_180.json").read_text(encoding="utf-8"))

    assert len(test_panels) == len(test_meta) == len(cal_rows) == len(w2_rows) == len(swin_rows) == 27640
    is_pc_arr = np.array([int(r["is_pseudo_color"]) for r in cal_rows], dtype=np.int32)
    is_pc_by_fid = {r["frame_id"]: int(r["is_pseudo_color"]) for r in cal_rows}

    # Step 2.1: Build test_clip_ch.npy
    clip_stats = build_test_clip_channel(test_panels, is_pc_by_fid, cache_dir / "test_clip_ch.npy")

    # Step 2.2: Partition 200 col=True frames into 3 MV-disjoint folds
    ct_fids = sorted({fid for fid, pc in is_pc_by_fid.items() if pc == 1})
    assert len(ct_fids) == 200
    ct_fold_by_fid = partition_mv_components(ct_fids, mv_graph["col_true"]["adj"])

    # Step 2.3: Compute 3-arch bg50-calibrated Round-1 score + 0/180 MV aggregation
    zc = np.mean([bg50_center(np.array([float(r[c]) for r in w2_rows], dtype=np.float32), is_pc_arr) for c in ("p_cnx_F0", "p_cnx_F1", "p_cnx_F2")], axis=0)
    ze = np.mean([bg50_center(np.array([float(r[c]) for r in w2_rows], dtype=np.float32), is_pc_arr) for c in ("p_eff_F0", "p_eff_F1", "p_eff_F2")], axis=0)
    zs = np.mean([bg50_center(np.array([float(r[c]) for r in swin_rows], dtype=np.float32), is_pc_arr) for c in ("p_swin_F0", "p_swin_F1", "p_swin_F2")], axis=0)
    z_3arch = ((zc + ze + zs) / 3.0).astype(np.float32)

    by_fid_panels: dict[str, list[dict]] = defaultdict(list)
    cx_by_tok: dict[str, tuple[float, float]] = {}
    idx_by_tok: dict[str, int] = {}
    for i, (p, cr) in enumerate(zip(test_panels, cal_rows)):
        assert p["panel_token"] == cr["panel_token"]
        idx_by_tok[p["panel_token"]] = i
        by_fid_panels[p["frame_id"]].append(p)
        arr = np.asarray(p["points"], dtype=np.float32).reshape(-1, 2)
        cx_by_tok[p["panel_token"]] = (float(arr[:, 0].mean()), float(arr[:, 1].mean()))

    z_3arch_mv = z_3arch.copy()
    for i, cr in enumerate(cal_rows):
        tok = cr["panel_token"]
        fid = cr["frame_id"]
        adj = mv_graph["col_true"]["adj"] if is_pc_arr[i] == 1 else mv_graph["col_false"]["adj"]
        cx, cy = cx_by_tok[tok]
        p_vals = []
        for e in adj.get(fid, []):
            px, py = map_point_0_180(cx, cy, 640, 512, bool(e["rot180"]), int(e["dx"]), int(e["dy"]))
            if not (6.0 <= px <= 634.0 and 6.0 <= py <= 506.0):
                continue
            best_q = None
            best_d = 12.0
            for q in by_fid_panels[e["partner"]]:
                qtok = q["panel_token"]
                qcx, qcy = cx_by_tok[qtok]
                d = math.hypot(qcx - px, qcy - py)
                if d < best_d:
                    best_d = d
                    best_q = qtok
            if best_q is not None:
                p_vals.append(float(z_3arch[idx_by_tok[best_q]]))
        if p_vals:
            z_3arch_mv[i] = 0.5 * float(z_3arch[i]) + 0.5 * float(np.median(p_vals))

    # Build col=True Round-2 high-purity pseudo-labels
    ct_meta_rows = []
    fold_label_counts: dict[str, Counter] = defaultdict(Counter)
    tok_to_py: dict[str, int] = {}
    test104_pos = 0

    for i, cr in enumerate(cal_rows):
        if is_pc_arr[i] != 1:
            continue
        tok = cr["panel_token"]
        fid = cr["frame_id"]
        zw3 = float(z_3arch_mv[i])
        v5s = float(cr["v5_score"])
        cp = float(cr["clip_ms_mv"])
        nv = int(cr["n_partners_0_180"])
        in_v5 = int(cr["in_v5"]) == 1
        dist_b = float(ct_v5_by_tok[tok]["loc_dist_to_border"])

        is_pos = (
            (zw3 >= 3.2 and v5s >= 45.0 and (nv >= 1 or zw3 >= 3.8))
            or (in_v5 and cp >= 35.0 and dist_b >= 4.0 and zw3 >= 0.5)
        )
        is_neg = (
            ((not in_v5) and zw3 < 0.8 and v5s < 35.0 and cp < 20.0)
            or (in_v5 and zw3 < 0.2 and cp < 18.0)
            or ((not in_v5) and zw3 < 0.4 and cp < 18.0 and v5s < 48.0)
        )

        if is_pos:
            py = 1
        elif is_neg:
            py = 0
        else:
            py = -1

        if fid == "test_104" and py == 1:
            test104_pos += 1

        ct_fold = ct_fold_by_fid[fid]
        fold_label_counts[ct_fold][py] += 1
        tok_to_py[tok] = py
        ct_meta_rows.append(
            {
                "test_idx": i,
                "panel_token": tok,
                "frame_id": fid,
                "ct_fold": ct_fold,
                "pseudo_y": py,
                "z_w2_3arch_mv": round(zw3, 6),
                "v5_score": round(v5s, 4),
                "clip_ms_mv": round(cp, 4),
                "loc_dist_to_border": round(dist_b, 2),
                "in_v5": int(in_v5),
                "n_partners_0_180": nv,
                "frame_med": test_meta[i]["frame_med"],
                "frame_iqr": test_meta[i]["frame_iqr"],
            }
        )

    assert test104_pos == 0, f"Expected 0 pseudo-positives on test_104, got {test104_pos}"
    total_counts = Counter(r["pseudo_y"] for r in ct_meta_rows)
    print(f"[wave3/pseudo_y] total={dict(sorted(total_counts.items()))} | test_104_pos={test104_pos}", flush=True)
    for f in ("CT_F0", "CT_F1", "CT_F2"):
        print(f"  {f}: {dict(sorted(fold_label_counts[f].items()))}", flush=True)

    bucket_stats = {}
    print("=== P1-P5 Bucket Overlap Check ===")
    for b in ("RESCUE", "CORE_LOW", "D", "R1", "R2", "A_strong", "A_rest"):
        btoks = {r["panel_token"] for r in csv.DictReader((PROJECT_DIR / f"outputs/analysis/hotspot_buckets/{b}.csv").open(encoding="utf-8-sig")) if r["panel_token"] in tok_to_py}
        c = Counter(tok_to_py[t] for t in btoks)
        bucket_stats[b] = {"total": len(btoks), "pos": c[1], "neg": c[0], "ignore": c[-1]}
        print(f"  {b:10s} (n={len(btoks):3d}): pos={c[1]:3d}, neg={c[0]:3d}, ignore={c[-1]:3d}", flush=True)

    payload = {
        "clip_stats": clip_stats,
        "ct_fold_by_fid": ct_fold_by_fid,
        "pseudo_counts_total": {str(k): v for k, v in sorted(total_counts.items())},
        "pseudo_counts_by_fold": {f: {str(k): v for k, v in sorted(fold_label_counts[f].items())} for f in ("CT_F0", "CT_F1", "CT_F2")},
        "bucket_overlap": bucket_stats,
        "rows": ct_meta_rows,
        "z_w2_3arch_mv_all": [round(float(x), 6) for x in z_3arch_mv],
    }
    (cache_dir / "col_true_round2_meta.json").write_text(json.dumps(payload), encoding="utf-8")
    out_rep = PROJECT_DIR / "outputs/evaluations/wave3_ir_round2"
    out_rep.mkdir(parents=True, exist_ok=True)
    (out_rep / "prepare_round2_report.json").write_text(
        json.dumps({k: v for k, v in payload.items() if k not in ("rows", "z_w2_3arch_mv_all")}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[Wave3/Prep] Saved col_true_round2_meta.json in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
