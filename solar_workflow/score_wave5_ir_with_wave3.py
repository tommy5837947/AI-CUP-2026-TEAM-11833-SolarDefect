"""Re-score all 18 Wave-2/3 IR models on Wave-5 upgraded IR polygons + rebuild MV consensus & bucket audit."""
from __future__ import annotations

import csv
import gc
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from .analyze_wave2_calibrated_qa import bg50_center
from .ir_context_patch import canonical_portrait_quad, extract_frame_context_patches
from .ir_fullframe_detrend import detrend_col_true_frame, map_point_0_180
from .prepare_wave3_ir_round2 import compute_col_true_clip_canvas
from .run_wave2_ir_context_cls import (
    FOLDS,
    PROJECT_DIR,
    TMP_ROOT,
    predict_4tta as predict_4tta_5ch,
    predict_single_view as predict_single_view_5ch,
)
from .run_wave3_ir_round2_adapt import predict_4tta_6ch
from .run_wave3_swin_ir_context import build_5ch_swin_v2_s
from .scoring import polygon_from_points

cv2.setNumThreads(0)


def _predict_4tta_5ch_swin(weights_path: Path, patches: np.ndarray, meta: list[dict], indices: np.ndarray, device: torch.device) -> np.ndarray:
    model = build_5ch_swin_v2_s(pretrained=False).to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    views = np.stack([predict_single_view_5ch(model, patches, meta, indices, v, device) for v in range(4)], axis=0)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return views.mean(axis=0).astype(np.float32)


def _iou_bbox(ga, ba, gb, bb) -> float:
    if ba[2] <= bb[0] or bb[2] <= ba[0] or ba[3] <= bb[1] or ba[3] <= ba[1]:
        return 0.0
    inter = ga.intersection(gb).area
    if inter <= 0.0:
        return 0.0
    union = ga.area + gb.area - inter
    return float(inter / union) if union > 0.0 else 0.0


def prepare_detrend_and_patches(
    w5_panels: list[dict],
    is_pc_by_fid: dict[str, int],
) -> tuple[Path, Path, Path]:
    cache_dir = TMP_ROOT / "wave5_ir_rescore"
    cache_dir.mkdir(parents=True, exist_ok=True)
    patches_path = cache_dir / "test_w5_patches.npy"
    clip_path = cache_dir / "test_w5_clip_ch.npy"
    meta_path = cache_dir / "test_w5_meta.json"

    by_fid: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for i, p in enumerate(w5_panels):
        by_fid[p["frame_id"]].append((i, p))

    # Step 2.1: Brightness-matched detrending on Wave-5 col=True polygons
    det_dir = TMP_ROOT / "stage3_test_detrended_col_true_g165_w5/IR"
    det_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = PROJECT_DIR / "data/raw/9_30_test_set/test/IR/image"
    gray_dir = TMP_ROOT / "stage3_test_raw_gray/IR"

    ct_fids = sorted(fid for fid in by_fid if is_pc_by_fid[fid] == 1)
    assert len(ct_fids) == 200, f"Expected 200 col=True frames, got {len(ct_fids)}"

    means, p50s = [], []
    existing_det = len(list(det_dir.glob("*.jpg")))
    t0 = time.time()
    for fid in ct_fids:
        det_path = det_dir / f"{fid}.jpg"
        if existing_det == 200 and det_path.is_file():
            det_bgr = cv2.imread(str(det_path), cv2.IMREAD_COLOR)
        else:
            img_bgr = cv2.imread(str(raw_dir / f"{fid}.jpg"), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise FileNotFoundError(raw_dir / f"{fid}.jpg")
            det_bgr = detrend_col_true_frame(img_bgr, [p for _, p in by_fid[fid]], base_gray=165.0, clip_gain=1.6)
            cv2.imwrite(str(det_path), det_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        g = det_bgr[:, :, 0]
        fg = g[g > 20]
        if fg.size > 0:
            means.append(float(fg.mean()))
            p50s.append(float(np.percentile(fg, 50.0)))

    fg_mean = float(np.mean(means))
    fg_p50 = float(np.mean(p50s))
    print(f"[wave5_ir/detrend_g165] n={len(ct_fids)} fg_mean={fg_mean:.2f} fg_p50={fg_p50:.2f} ({time.time() - t0:.1f}s)", flush=True)
    if abs(fg_mean - 165.0) > 10.0:
        raise RuntimeError(f"Detrended foreground mean {fg_mean:.2f} deviates >10 from 165.0")

    if patches_path.is_file() and clip_path.is_file() and meta_path.is_file():
        meta_chk = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(meta_chk) == len(w5_panels):
            print(f"[SKIP wave5_ir patches] cached {len(w5_panels)} patches in {cache_dir}", flush=True)
            return patches_path, clip_path, meta_path

    # Step 2.2: Extract 3x192x128 patches + 6th bullseye clip_ch
    t1 = time.time()
    n_tot = len(w5_panels)
    patches_all = np.zeros((n_tot, 3, 192, 128), dtype=np.uint8)
    clip_all = np.zeros((n_tot, 192, 128), dtype=np.uint8)
    meta_all: list[dict | None] = [None] * n_tot

    dst_quad = np.array([[32, 40], [96, 40], [96, 152], [32, 152]], dtype=np.float32)
    nonzero_clip = 0

    for f_i, fid in enumerate(sorted(by_fid), 1):
        is_pc = is_pc_by_fid[fid]
        img_path = (det_dir / f"{fid}.jpg") if is_pc == 1 else (gray_dir / f"{fid}.jpg")
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(img_path)

        indexed_panels = by_fid[fid]
        frame_panels = [p for _, p in indexed_panels]
        frame_patches, f_med, f_iqr = extract_frame_context_patches(gray, frame_panels)

        clip_full = None
        if is_pc == 1:
            raw_bgr = cv2.imread(str(raw_dir / f"{fid}.jpg"), cv2.IMREAD_COLOR)
            if raw_bgr is None:
                raise FileNotFoundError(raw_dir / f"{fid}.jpg")
            clip_full = compute_col_true_clip_canvas(raw_bgr, frame_panels)

        for local_i, (global_i, p) in enumerate(indexed_panels):
            pts = np.asarray(p["points"], dtype=np.float32).reshape(-1, 2)
            dist_border = float(min(pts[:, 0].min(), pts[:, 1].min(), 640.0 - pts[:, 0].max(), 512.0 - pts[:, 1].max()))
            patches_all[global_i] = frame_patches[local_i]
            clip_max = 0.0
            if clip_full is not None:
                src_quad = canonical_portrait_quad(p["points"])
                mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
                warped = cv2.warpPerspective(
                    clip_full,
                    mat,
                    (128, 192),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                clip_all[global_i] = warped
                tgt = frame_patches[local_i, 1] > 127
                if tgt.any():
                    clip_max = float(warped[tgt].max())
                else:
                    clip_max = float(warped.max())
                if clip_max > 0.0:
                    nonzero_clip += 1

            meta_all[global_i] = {
                "idx": global_i,
                "panel_token": p["panel_token"],
                "frame_id": fid,
                "is_pseudo_color": int(is_pc),
                "frame_med": round(float(f_med), 3),
                "frame_iqr": round(float(f_iqr), 3),
                "clip_ms_max": round(clip_max, 3),
                "dist_border": round(dist_border, 2),
            }

        if f_i % 200 == 0 or f_i == len(by_fid):
            print(f"[wave5_ir/patches] {f_i}/{len(by_fid)} frames ({time.time() - t1:.1f}s)", flush=True)

    assert all(m is not None for m in meta_all)
    np.save(patches_path, patches_all)
    np.save(clip_path, clip_all)
    meta_path.write_text(json.dumps(meta_all, ensure_ascii=False), encoding="utf-8")
    print(f"[wave5_ir/patches] Saved {patches_all.shape}, nonzero_clip={nonzero_clip} ({time.time() - t1:.1f}s)", flush=True)
    return patches_path, clip_path, meta_path


def run_18_models_4tta(
    patches_path: Path,
    clip_path: Path,
    meta_path: Path,
    raw_csv_path: Path,
) -> list[dict]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n = len(meta)
    expected_cols = (
        ["panel_token", "frame_id", "is_pseudo_color"]
        + [f"p_r1_{tag}_{fl}" for tag in ("cnx", "eff", "swin") for fl in FOLDS]
        + [f"p_r2_{tag}_{fl}" for tag in ("cnx", "eff", "swin") for fl in FOLDS]
    )

    if raw_csv_path.is_file():
        rows = list(csv.DictReader(raw_csv_path.open(encoding="utf-8-sig")))
        if len(rows) == n and set(expected_cols).issubset(rows[0].keys()):
            print(f"[SKIP 18-model 4-TTA] loaded cached {raw_csv_path}", flush=True)
            return rows

    patches = np.load(patches_path)
    clip_arr = np.load(clip_path)
    all_idx = np.arange(n, dtype=np.int64)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scores: dict[str, np.ndarray] = {}
    t0 = time.time()

    # Round-1 5ch (9 ckpts)
    for arch, tag in (("convnext_small", "cnx"), ("efficientnet_v2_m", "eff"), ("swin_v2_s", "swin")):
        for fl in FOLDS:
            ckpt = PROJECT_DIR / "outputs/training/wave2_ir_context" / arch / fl / "best.pt"
            assert ckpt.is_file(), f"Missing R1 ckpt: {ckpt}"
            if arch == "swin_v2_s":
                pr = _predict_4tta_5ch_swin(ckpt, patches, meta, all_idx, dev)
            else:
                pr, _ = predict_4tta_5ch(ckpt, arch, patches, meta, all_idx, dev)
            assert np.all(np.isfinite(pr)), f"NaN in R1 {arch}/{fl}"
            scores[f"p_r1_{tag}_{fl}"] = pr
            print(f"  [R1 4-TTA] {arch}/{fl}: mean={float(pr.mean()):.4f}, p99={float(np.quantile(pr, 0.99)):.4f}", flush=True)

    # Round-2 6ch (9 ckpts)
    for arch, tag in (("convnext_small", "cnx"), ("efficientnet_v2_m", "eff"), ("swin_v2_s", "swin")):
        for fl in FOLDS:
            ckpt = PROJECT_DIR / "outputs/training/wave3_ir_round2" / arch / fl / "best.pt"
            assert ckpt.is_file(), f"Missing R2 ckpt: {ckpt}"
            pr, _ = predict_4tta_6ch(ckpt, arch, patches, clip_arr, meta, all_idx, dev)
            assert np.all(np.isfinite(pr)), f"NaN in R2 {arch}/{fl}"
            scores[f"p_r2_{tag}_{fl}"] = pr
            print(f"  [R2 4-TTA] {arch}/{fl}: mean={float(pr.mean()):.4f}, p99={float(np.quantile(pr, 0.99)):.4f}", flush=True)

    raw_rows = []
    for i, m in enumerate(meta):
        row = {
            "panel_token": m["panel_token"],
            "frame_id": m["frame_id"],
            "is_pseudo_color": int(m["is_pseudo_color"]),
        }
        for k in expected_cols[3:]:
            row[k] = f"{float(scores[k][i]):.6f}"
        raw_rows.append(row)

    raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=expected_cols)
        w.writeheader()
        w.writerows(raw_rows)
    print(f"[wave5_ir/infer] All 18 models finished & saved in {time.time() - t0:.1f}s -> {raw_csv_path}", flush=True)
    return raw_rows


def main() -> int:
    t0 = time.time()
    w5_panels = json.loads((PROJECT_DIR / "outputs/predictions/wave5_stage1/stage1_ir_test_panels_w5.json").read_text(encoding="utf-8"))
    v3_rows = list(csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_v3_hybrid/ir_test_scores.csv").open(encoding="utf-8-sig")))
    is_pc_by_fid = {r["frame_id"]: int(r["is_pseudo_color"]) for r in v3_rows}
    assert len(is_pc_by_fid) == 696

    patches_path, clip_path, meta_path = prepare_detrend_and_patches(w5_panels, is_pc_by_fid)
    raw_csv_path = PROJECT_DIR / "outputs/predictions/wave5_stage1/test_wave5_ir_18models_raw.csv"
    raw_rows = run_18_models_4tta(patches_path, clip_path, meta_path, raw_csv_path)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    r2_meta = json.loads((TMP_ROOT / "wave2_ir_context/col_true_round2_meta.json").read_text(encoding="utf-8"))
    ct_fold_by_fid = r2_meta["ct_fold_by_fid"]
    mv_graph = json.loads((PROJECT_DIR / "outputs/predictions/wave1_ir_2class_seg/mv_graph_0_180.json").read_text(encoding="utf-8"))

    n = len(w5_panels)
    is_pc = np.array([int(r["is_pseudo_color"]) for r in raw_rows], dtype=np.int32)

    # bg50 centering independently per model (col=False vs col=True)
    z_r1_list = [
        bg50_center(np.array([float(r[f"p_r1_{tag}_{fl}"]) for r in raw_rows], dtype=np.float32), is_pc)
        for tag in ("cnx", "eff", "swin")
        for fl in FOLDS
    ]
    z_r1_3arch = np.mean(z_r1_list, axis=0).astype(np.float32)

    z_r2_folds = {
        (tag, fl): bg50_center(np.array([float(r[f"p_r2_{tag}_{fl}"]) for r in raw_rows], dtype=np.float32), is_pc)
        for tag in ("cnx", "eff", "swin")
        for fl in FOLDS
    }

    z_r2 = np.zeros(n, dtype=np.float32)
    z_r2_mean3 = np.zeros(n, dtype=np.float32)
    ct_folds_col = []
    for i, r in enumerate(raw_rows):
        fid = r["frame_id"]
        m3 = sum(float(z_r2_folds[(tag, fl)][i]) for tag in ("cnx", "eff", "swin") for fl in FOLDS) / 9.0
        z_r2_mean3[i] = m3
        ct_f = ct_fold_by_fid.get(fid, "CF")
        ct_folds_col.append(ct_f)
        if is_pc[i] == 1 and ct_f.startswith("CT_"):
            fk = ct_f.replace("CT_", "")
            z_r2[i] = sum(float(z_r2_folds[(tag, fk)][i]) for tag in ("cnx", "eff", "swin")) / 3.0
        else:
            z_r2[i] = m3

    # Match Wave-5 panels to legacy Wave-3 panels via max IoU >= 0.50 in same frame
    old_panels = json.loads((PROJECT_DIR / "outputs/predictions/stage3_full_fixed/stage1_ir_test_panels.json").read_text(encoding="utf-8"))
    w3_mv_by_tok = {
        r["panel_token"]: r
        for r in csv.DictReader((PROJECT_DIR / "outputs/predictions/wave3_ir_round2/test_wave3_mv_scores.csv").open(encoding="utf-8-sig"))
    }
    buckets = {
        b: {r["panel_token"] for r in csv.DictReader((PROJECT_DIR / f"outputs/analysis/hotspot_buckets/{b}.csv").open(encoding="utf-8-sig"))}
        for b in ("GRAY1", "RESCUE", "CORE_LOW", "D", "R1", "R2", "A_strong", "A_rest", "A3")
    }

    old_by_fid: dict[str, list[tuple[str, object, tuple]]] = defaultdict(list)
    for p in old_panels:
        gm = polygon_from_points(p["points"])
        if gm is not None:
            old_by_fid[p["frame_id"]].append((p["panel_token"], gm, gm.bounds))

    w5_geoms = []
    by_fid_w5: dict[str, list[tuple[int, str, tuple[float, float]]]] = defaultdict(list)
    cx_by_idx: list[tuple[float, float]] = []
    for i, p in enumerate(w5_panels):
        gm = polygon_from_points(p["points"])
        assert gm is not None
        w5_geoms.append((gm, gm.bounds))
        arr = np.asarray(p["points"], dtype=np.float32).reshape(-1, 2)
        cxy = (float(arr[:, 0].mean()), float(arr[:, 1].mean()))
        cx_by_idx.append(cxy)
        by_fid_w5[p["frame_id"]].append((i, p["panel_token"], cxy))

    legacy_tok_arr = []
    legacy_iou_arr = []
    z_v2_arr = np.zeros(n, dtype=np.float32)
    v5_score_arr = np.zeros(n, dtype=np.float32)
    in_v5_arr = np.zeros(n, dtype=np.int32)
    in_v7_arr = np.zeros(n, dtype=np.int32)
    bucket_arr = []

    for i, p in enumerate(w5_panels):
        fid = p["frame_id"]
        gm, gb = w5_geoms[i]
        best_iou = 0.0
        best_ltok = ""
        for ltok, lgm, lgb in old_by_fid.get(fid, []):
            iou = _iou_bbox(gm, gb, lgm, lgb)
            if iou > best_iou:
                best_iou = iou
                best_ltok = ltok
        if best_iou >= 0.50 and best_ltok in w3_mv_by_tok:
            w3r = w3_mv_by_tok[best_ltok]
            legacy_tok_arr.append(best_ltok)
            legacy_iou_arr.append(round(best_iou, 4))
            z_v2_arr[i] = float(w3r["z_v2"])
            v5_score_arr[i] = float(w3r["v5_score"])
            in_v5_arr[i] = int(w3r["in_v5"])
            in_v7_arr[i] = int(w3r["in_v7"])
            bname = ""
            for bk in ("RESCUE", "GRAY1", "CORE_LOW", "R2", "D", "R1", "A3", "A_strong", "A_rest"):
                if best_ltok in buckets[bk]:
                    bname = bk
                    break
            if not bname:
                if in_v5_arr[i] == 1:
                    bname = "CORE_HIGH" if is_pc[i] == 1 else "v5_cf_other"
                else:
                    bname = "NON_V5"
            bucket_arr.append(bname)
        else:
            legacy_tok_arr.append("")
            legacy_iou_arr.append(round(best_iou, 4))
            bucket_arr.append("W5_NEW")

    # Rebuild 0/180 MV consensus on Wave-5 polygons
    z_r1_mv = z_r1_3arch.copy()
    z_r2_mv = z_r2.copy()
    z_r2_m3_mv = z_r2_mean3.copy()
    clip_ms_raw = np.array([float(m["clip_ms_max"]) for m in meta], dtype=np.float32)
    clip_ms_mv = clip_ms_raw.copy()
    mv_deg = np.zeros(n, dtype=np.int32)

    for i, m in enumerate(meta):
        fid = m["frame_id"]
        adj = mv_graph["col_true"]["adj"] if is_pc[i] == 1 else mv_graph["col_false"]["adj"]
        cx, cy = cx_by_idx[i]
        p1, p2, p2m, pc_vals = [], [], [], []
        for e in adj.get(fid, []):
            px, py = map_point_0_180(cx, cy, 640, 512, bool(e["rot180"]), int(e["dx"]), int(e["dy"]))
            if not (6.0 <= px <= 634.0 and 6.0 <= py <= 506.0):
                continue
            best_qi = None
            best_d = 12.0
            for qi, _, (qcx, qcy) in by_fid_w5[e["partner"]]:
                d = math.hypot(qcx - px, qcy - py)
                if d < best_d:
                    best_d = d
                    best_qi = qi
            if best_qi is not None:
                p1.append(float(z_r1_3arch[best_qi]))
                p2.append(float(z_r2[best_qi]))
                p2m.append(float(z_r2_mean3[best_qi]))
                pc_vals.append(float(clip_ms_raw[best_qi]))
        mv_deg[i] = len(p1)
        if p1:
            z_r1_mv[i] = 0.5 * float(z_r1_3arch[i]) + 0.5 * float(np.median(p1))
            z_r2_mv[i] = 0.5 * float(z_r2[i]) + 0.5 * float(np.median(p2))
            z_r2_m3_mv[i] = 0.5 * float(z_r2_mean3[i]) + 0.5 * float(np.median(p2m))
            clip_ms_mv[i] = 0.5 * float(clip_ms_raw[i]) + 0.5 * float(np.median(pc_vals))

    z_ct_final = np.maximum(z_r2_mv, 0.35 * z_r1_mv + 0.65 * z_r2_mv).astype(np.float32)
    z_cf_clean = (0.45 * z_r1_3arch + 0.45 * z_r2_mean3 + 0.10 * z_v2_arr).astype(np.float32)
    z_cf_pure = (0.50 * z_r1_3arch + 0.50 * z_r2_mean3).astype(np.float32)
    z_cf_clean_mv = (0.45 * z_r1_mv + 0.45 * z_r2_m3_mv + 0.10 * z_v2_arr).astype(np.float32)

    out_rows = []
    for i, p in enumerate(w5_panels):
        out_rows.append({
            "panel_token": p["panel_token"],
            "frame_id": p["frame_id"],
            "is_pseudo_color": int(is_pc[i]),
            "ct_fold": ct_folds_col[i],
            "det_score": float(p["score"]),
            "dist_border": float(meta[i]["dist_border"]),
            "mv_deg": int(mv_deg[i]),
            "clip_ms_mv": round(float(clip_ms_mv[i]), 3),
            "legacy_tok": legacy_tok_arr[i],
            "legacy_iou": legacy_iou_arr[i],
            "bucket": bucket_arr[i],
            "in_v5": int(in_v5_arr[i]),
            "in_v7": int(in_v7_arr[i]),
            "v5_score": round(float(v5_score_arr[i]), 4),
            "z_v2": round(float(z_v2_arr[i]), 4),
            "z_r1_3arch": round(float(z_r1_3arch[i]), 6),
            "z_r2_ooc": round(float(z_r2[i]), 6),
            "z_r2_mean3": round(float(z_r2_mean3[i]), 6),
            "z_r1_3arch_mv": round(float(z_r1_mv[i]), 6),
            "z_r2_mv": round(float(z_r2_mv[i]), 6),
            "z_r2_mean3_mv": round(float(z_r2_m3_mv[i]), 6),
            "z_ct_final": round(float(z_ct_final[i]), 6),
            "z_cf_clean": round(float(z_cf_clean[i]), 6),
            "z_cf_pure": round(float(z_cf_pure[i]), 6),
            "z_cf_clean_mv": round(float(z_cf_clean_mv[i]), 6),
        })

    out_csv = PROJECT_DIR / "outputs/predictions/wave5_stage1/test_wave5_ir_scores.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[wave5_ir] Saved {len(out_rows)} scored panels -> {out_csv} ({time.time() - t0:.1f}s)", flush=True)

    # Operating-point diagnostic tables
    ct_rows = sorted([r for r in out_rows if r["is_pseudo_color"] == 1], key=lambda x: x["z_ct_final"], reverse=True)
    cf_rows = sorted([r for r in out_rows if r["is_pseudo_color"] == 0], key=lambda x: x["z_cf_clean"], reverse=True)

    print("\n=== Wave-5 IR col=True Top-K Sweep (z_ct_final = max(z_r2_mv, 0.35*r1 + 0.65*r2)) ===", flush=True)
    bkeys = ("RESCUE", "CORE_HIGH", "CORE_LOW", "R2", "D", "R1", "A3", "A_strong", "A_rest", "W5_NEW")
    for K in (800, 850, 900, 950, 1000, 1050, 1100):
        top = ct_rows[:K]
        c_v7 = sum(r["in_v7"] for r in top)
        c_new = sum(1 for r in top if r["in_v7"] == 0)
        c_104 = sum(1 for r in top if r["frame_id"] == "test_104")
        c_104_g = sum(1 for r in top if r["frame_id"] == "test_104" and (r["in_v5"] == 1 or r["v5_score"] >= 28.0))
        bcnt = Counter(r["bucket"] for r in top)
        b_str = " ".join(f"{bk}={bcnt[bk]}" for bk in bkeys)
        print(
            f"  Top-{K:4d} (thr={top[-1]['z_ct_final']:+.3f}): in_v7={c_v7:4d} new_vs_v7={c_new:3d} t104={c_104}(guard28:{c_104_g}) | {b_str}",
            flush=True,
        )

    print("\n=== Wave-5 IR col=False Top-K Sweep (z_cf_clean = 0.45*r1 + 0.45*r2_mean3 + 0.10*z_v2) ===", flush=True)
    for K in (120, 140, 155, 170, 190):
        top = cf_rows[:K]
        c_v7 = sum(r["in_v7"] for r in top)
        c_g1 = sum(1 for r in top if r["bucket"] == "GRAY1")
        c_oth = sum(1 for r in top if r["bucket"] == "v5_cf_other")
        c_new = sum(1 for r in top if r["bucket"] == "W5_NEW")
        c_non5 = sum(1 for r in top if r["bucket"] == "NON_V5")
        print(
            f"  Top-{K:3d} (thr={top[-1]['z_cf_clean']:+.3f}): in_v7={c_v7:3d} GRAY1={c_g1:2d} v5_cf_other={c_oth:2d}/72 non_v5={c_non5:2d} W5_NEW={c_new:2d}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
