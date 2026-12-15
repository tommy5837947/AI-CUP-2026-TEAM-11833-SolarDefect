"""Unsupervised bg50 logit calibration, Nested OOF benchmark, and Step 14 calibrated visual QA montages."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .dataset import load_ground_truth
from .fast_scoring import BinaryThresholdEvaluator
from .ir_fullframe_detrend import map_point_0_180
from .run_stage2_ir_v2_size_routed import FOLDS
from .scoring import polygon_from_points
from .splits import build_manifest

PROJECT_DIR = Path("/mnt/d/AI/AI cup/solar")
TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")
Z_GRID = [round(float(x), 4) for x in np.linspace(-0.5, 8.5, 181)]


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc)).astype(np.float64)


def bg50_center(arr: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract within-group median logit (100% unsupervised)."""
    lg = _logit(arr)
    out = np.zeros_like(lg, dtype=np.float32)
    for g in np.unique(groups):
        m = groups == g
        out[m] = (lg[m] - float(np.median(lg[m]))).astype(np.float32)
    return out


def frame_center_with_fallback(arr: np.ndarray, frame_ids: np.ndarray, folds: np.ndarray, min_panels: int = 12) -> np.ndarray:
    """Subtract within-frame median logit when frame has >= min_panels, else within-fold median logit."""
    lg = _logit(arr)
    fold_meds = {f: float(np.median(lg[folds == f])) for f in np.unique(folds)}
    idx_by_f: dict[str, list[int]] = defaultdict(list)
    for i, fid in enumerate(frame_ids):
        idx_by_f[str(fid)].append(i)
    out = np.zeros_like(lg, dtype=np.float32)
    for fid, idxs in idx_by_f.items():
        if len(idxs) >= min_panels:
            med = float(np.median(lg[idxs]))
        else:
            med = fold_meds[str(folds[idxs[0]])]
        out[idxs] = (lg[idxs] - med).astype(np.float32)
    return out


def evaluate_z_nested(oof_panels: list[dict], scores: np.ndarray, evaluator: BinaryThresholdEvaluator) -> dict:
    """Evaluate centered-logit score array via strict nested 3-fold threshold selection."""
    nested_mask = [False] * len(oof_panels)
    thr_by_fold: dict[str, float] = {}
    by_fold: dict[str, dict[str, float]] = {}

    for val_fold in FOLDS:
        tr_folds = {f for f in FOLDS if f != val_fold}
        best_f1 = -1.0
        best_thr = 3.0
        for thr in Z_GRID:
            m = evaluator.evaluate((scores >= thr).tolist(), allowed_folds=tr_folds)
            f1 = float(m["per_class"]["hotspot"]["f1"])
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
        thr_by_fold[val_fold] = float(best_thr)
        for i, p in enumerate(oof_panels):
            if p["fold"] == val_fold:
                nested_mask[i] = bool(float(scores[i]) >= best_thr)
        fm = evaluator.evaluate(nested_mask, allowed_folds={val_fold})
        by_fold[val_fold] = {
            "thr": float(best_thr),
            "tiou_hotspot": float(fm["per_class"]["hotspot"]["f1"]),
            "hotspot_precision": float(fm["per_class"]["hotspot"]["precision"]),
            "hotspot_recall": float(fm["per_class"]["hotspot"]["recall"]),
        }

    np_all = evaluator.evaluate(nested_mask)
    pooled_best = {"tiou_hotspot": -1.0, "thr": 3.0, "hotspot_precision": 0.0, "hotspot_recall": 0.0}
    for thr in Z_GRID:
        pm = evaluator.evaluate((scores >= thr).tolist())
        f1 = float(pm["per_class"]["hotspot"]["f1"])
        if f1 > pooled_best["tiou_hotspot"]:
            pooled_best = {
                "thr": float(thr),
                "tiou_hotspot": f1,
                "hotspot_precision": float(pm["per_class"]["hotspot"]["precision"]),
                "hotspot_recall": float(pm["per_class"]["hotspot"]["recall"]),
            }

    return {
        "nested_oof": {
            "tiou_hotspot": float(np_all["per_class"]["hotspot"]["f1"]),
            "hotspot_precision": float(np_all["per_class"]["hotspot"]["precision"]),
            "hotspot_recall": float(np_all["per_class"]["hotspot"]["recall"]),
            "thr_by_fold": thr_by_fold,
            "by_fold": by_fold,
        },
        "pooled_calibrated": pooled_best,
    }


def _panel_centroids(sub_path: Path, fid_set: set[str]) -> dict[str, list[tuple[float, float]]]:
    d = json.loads(sub_path.read_text(encoding="utf-8"))
    out: dict[str, list[tuple[float, float]]] = {}
    for fid in fid_set:
        pts_list = []
        for o in d.get(f"test/IR/image/{fid}.jpg", []):
            if o["label"] == "hotspot":
                arr = np.asarray(o["points"], dtype=np.float32)
                pts_list.append((float(arr[:, 0].mean()), float(arr[:, 1].mean())))
        out[fid] = pts_list
    return out


def _overlap_with_set(
    rows: list[dict],
    ref_cents: dict[str, list[tuple[float, float]]],
    cx_by_tok: dict[str, tuple[float, float]],
    tol: float = 15.0,
) -> int:
    by_f: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        by_f[r["frame_id"]].append(cx_by_tok[r["panel_token"]])
    hits = 0
    for fid, c_list in by_f.items():
        r_list = ref_cents.get(fid, [])
        used: set[int] = set()
        for ax, ay in c_list:
            for j, (bx, by) in enumerate(r_list):
                if j not in used and (ax - bx) ** 2 + (ay - by) ** 2 <= tol * tol:
                    used.add(j)
                    hits += 1
                    break
    return hits


def _render_context_grid(
    title_pools: list[tuple[str, list[dict]]],
    s1_by_tok: dict[str, dict],
    out_path: Path,
    *,
    mode: str,
) -> dict[str, list[str]]:
    rng = np.random.default_rng(42)
    img_cache: dict[str, np.ndarray] = {}
    tile_w, tile_h = 96, 128
    n_cols = 8
    cell_w, cell_h, hdr_h = tile_w + 12, tile_h + 42, 28
    row_h = hdr_h + cell_h + 6
    canvas = np.full((len(title_pools) * row_h, n_cols * cell_w, 3), 20, dtype=np.uint8)
    sampled: dict[str, list[str]] = {}

    for bi, (title, pool) in enumerate(title_pools):
        ry = bi * row_h
        cv2.rectangle(canvas, (0, ry), (canvas.shape[1], ry + hdr_h), (38, 46, 58), -1)
        cv2.putText(canvas, f"{title} (n={len(pool)}, seed=42)", (8, ry + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        if not pool:
            sampled[title] = []
            continue
        pool_s = sorted(pool, key=lambda x: x["panel_token"])
        take = min(n_cols, len(pool_s))
        idxs = rng.choice(len(pool_s), size=take, replace=False) if len(pool_s) > take else np.arange(len(pool_s))
        chosen = [pool_s[int(k)] for k in idxs]
        sampled[title] = [r["panel_token"] for r in chosen]

        for ci, r in enumerate(chosen):
            fid = r["frame_id"]
            if fid not in img_cache:
                img_path = PROJECT_DIR / "data/raw/9_30_test_set/test/IR/image" / f"{fid}.jpg"
                img_cache[fid] = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            img = img_cache[fid]
            pts = np.array(s1_by_tok[r["panel_token"]]["points"], dtype=np.float32)
            x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
            pw, ph = max(8.0, x1 - x0), max(8.0, y1 - y0)
            cx0, cy0 = max(0, int(round(x0 - 0.55 * pw))), max(0, int(round(y0 - 0.30 * ph)))
            cx1, cy1 = min(img.shape[1], int(round(x1 + 0.55 * pw))), min(img.shape[0], int(round(y1 + 0.30 * ph)))
            crop = img[cy0:cy1, cx0:cx1].copy()
            rel_pts = np.round(pts - np.array([[cx0, cy0]], dtype=np.float32)).astype(np.int32)
            cv2.polylines(crop, [rel_pts], True, (0, 255, 0), 1, cv2.LINE_AA)
            ox, oy = ci * cell_w + 6, ry + hdr_h + 4
            canvas[oy : oy + tile_h, ox : ox + tile_w] = cv2.resize(crop, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)

            if "REJECTED" in title:
                col = (120, 140, 255)
            elif "protected" in title:
                col = (90, 230, 255)
            else:
                col = (130, 255, 160)

            tok_short = r["panel_token"].replace("test_", "t")
            if mode == "cf":
                l1 = f"{tok_short} z_st={float(r['z_stack_mv']):.2f}"
                l2 = f"w2={float(r['z_w2_mv']):.1f} v2={float(r['z_v2']):.1f} nv={int(r['n_partners_0_180'])+1}"
            else:
                l1 = f"{tok_short} zw={float(r['z_w2_mv']):.2f}"
                l2 = f"v5={float(r['v5_score']):.0f} cp={float(r['clip_ms_mv']):.0f} nv={int(r['n_partners_0_180'])+1}"
            cv2.putText(canvas, l1, (ox, oy + tile_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.31, col, 1, cv2.LINE_AA)
            cv2.putText(canvas, l2, (ox, oy + tile_h + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.29, (220, 220, 220), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)
    return sampled


def _is_h2(r: dict) -> bool:
    in_v5 = int(r["in_v5"]) == 1
    zw = float(r["z_w2_mv"])
    cp = float(r["clip_ms_mv"])
    v5s = float(r["v5_score"])
    return (in_v5 and (zw >= 0.8 or cp >= 25.0)) or (zw >= 3.2 and v5s >= 1.5)


def _render_7frames_calibrated(all_rows: list[dict], s1_by_tok: dict[str, dict], out_path: Path) -> None:
    by_f: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_f[r["frame_id"]].append(r)

    rows_img = []
    det_dir = TMP_ROOT / "stage3_test_detrended_col_true_g165/IR"
    raw_gray_dir = TMP_ROOT / "stage3_test_raw_gray/IR"
    for fid in ("test_230", "test_531", "test_351", "test_011", "test_002", "test_208", "test_104"):
        raw = cv2.imread(str(PROJECT_DIR / "data/raw/9_30_test_set/test/IR/image" / f"{fid}.jpg"), cv2.IMREAD_COLOR)
        det_path = det_dir / f"{fid}.jpg"
        det_is_g165 = det_path.is_file()
        det = cv2.imread(str(det_path if det_is_g165 else (raw_gray_dir / f"{fid}.jpg")), cv2.IMREAD_COLOR)
        if det is None:
            det = raw.copy()
        n_both = n_new = n_rej = 0
        for r in by_f[fid]:
            in_v5 = int(r["in_v5"]) == 1
            is_cf = int(r["is_pseudo_color"]) == 0
            in_new = (float(r["z_stack_mv"]) >= 3.2) if is_cf else _is_h2(r)
            if not (in_v5 or in_new):
                continue
            pts = np.round(np.array(s1_by_tok[r["panel_token"]]["points"], dtype=np.float32)).astype(np.int32)
            if in_v5 and in_new:
                col = (255, 255, 0)  # cyan
                n_both += 1
            elif in_new:
                col = (0, 255, 0)    # lime
                n_new += 1
            else:
                col = (0, 60, 255)   # red
                n_rej += 1
            cv2.polylines(raw, [pts], True, col, 2, cv2.LINE_AA)
            cv2.polylines(det, [pts], True, col, 2, cv2.LINE_AA)

        mode_lbl = "H2" if det_is_g165 else "z_st>=3.2"
        right_lbl = "Detrended g165 (H2)" if det_is_g165 else "col=False Gray (z_st>=3.2)"
        cv2.rectangle(raw, (0, 0), (475, 26), (0, 0, 0), -1)
        cv2.putText(raw, f"{fid} Raw | both={n_both}(cyan) {mode_lbl}_new={n_new}(lime) rej={n_rej}(red)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(det, (0, 0), (290, 26), (0, 0, 0), -1)
        cv2.putText(det, f"{fid} {right_lbl}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        rows_img.append(np.concatenate([cv2.resize(raw, (480, 384)), cv2.resize(det, (480, 384))], axis=1))
    cv2.imwrite(str(out_path), np.concatenate(rows_img, axis=0))


def _update_qa_hub() -> None:
    hub_path = PROJECT_DIR / "visualizations/panel_pipeline/qa_hub.html"
    if not hub_path.is_file():
        return
    html = hub_path.read_text(encoding="utf-8")
    if "step_14_wave2_calibrated_qa" in html:
        return
    section = """  <section>
    <h2>Step 14 — Wave 2 Logit 校準（bg50）與 Pre-v7 視覺 QA <span class="badge">Wave 2 校準最新</span></h2>
    <div class="grid">
      <div class="card">
        <div class="card-header">
          <span class="card-title">496 張 col=False 灰階圖：z_stack_mv 高/中分新增 vs v5 共識/拒斥</span>
          <a class="btn" href="step_14_wave2_calibrated_qa/montage_cf_zstack_bands.png" target="_blank">開原圖 ↗</a>
        </div>
        <img class="preview" src="step_14_wave2_calibrated_qa/montage_cf_zstack_bands.png" alt="montage_cf_zstack_bands" />
      </div>
      <div class="card">
        <div class="card-header">
          <span class="card-title">200 張 col=True：v5 vs z_w2_mv 各區間與過曝牛眼保護帶</span>
          <a class="btn" href="step_14_wave2_calibrated_qa/montage_ct_v5_vs_zw2_bands.png" target="_blank">開原圖 ↗</a>
        </div>
        <img class="preview" src="step_14_wave2_calibrated_qa/montage_ct_v5_vs_zw2_bands.png" alt="montage_ct_v5_vs_zw2_bands" />
      </div>
      <div class="card">
        <div class="card-header">
          <span class="card-title">關鍵 7 圖全圖對比：H2 vs v5（青=共識 / 綠=新增 / 紅=拒斥）</span>
          <a class="btn" href="step_14_wave2_calibrated_qa/montage_ct_7frames_calibrated.png" target="_blank">開原圖 ↗</a>
        </div>
        <img class="preview" src="step_14_wave2_calibrated_qa/montage_ct_7frames_calibrated.png" alt="montage_ct_7frames_calibrated" />
      </div>
    </div>
  </section>

  <section>
    <h2>Step 13"""
    html = html.replace("  <section>\n    <h2>Step 13", section, 1)
    hub_path.write_text(html, encoding="utf-8")


def main() -> None:
    # Part 1: OOF Calibration & Stacking Benchmark
    oof_panels = json.loads((PROJECT_DIR / "outputs/evaluations/stage1_module_seg/selected_ir_oof_panels.json").read_text(encoding="utf-8"))
    v2_by_tok = {
        r["panel_token"]: r
        for r in csv.DictReader((PROJECT_DIR / "outputs/evaluations/stage2_ir_hotspot_v2/oof_scores.csv").open(encoding="utf-8-sig"))
    }
    w2_by_tok = {
        r["panel_token"]: r
        for r in csv.DictReader((PROJECT_DIR / "outputs/evaluations/wave2_ir_context/oof_context_scores.csv").open(encoding="utf-8-sig"))
    }
    assert len(oof_panels) == len(v2_by_tok) == len(w2_by_tok) == 24883

    with (PROJECT_DIR / "docs/train_groups.csv").open(newline="", encoding="utf-8-sig") as f:
        split_manifest = build_manifest(csv.DictReader(f))
    fold_by_frame = {row["frame_id"]: row["fold"] for row in split_manifest}

    gt_ir = [g for g in load_ground_truth(PROJECT_DIR / "data/raw/9_16_train_set/train") if g["modality"] == "IR"]
    gt_ir_geom = [{**g, "_geom": polygon_from_points(g["points"])} for g in gt_ir]
    panel_geoms = [polygon_from_points(p["points"]) for p in oof_panels]
    evaluator = BinaryThresholdEvaluator(gt_ir_geom, oof_panels, panel_geoms, "hotspot", fold_by_frame)

    folds = np.array([p["fold"] for p in oof_panels])
    fids = np.array([p["frame_id"] for p in oof_panels])
    p_cnx = np.array([float(w2_by_tok[p["panel_token"]]["p_cnx_mean"]) for p in oof_panels], dtype=np.float32)
    p_eff = np.array([float(w2_by_tok[p["panel_token"]]["p_eff_mean"]) for p in oof_panels], dtype=np.float32)
    p_v2 = np.array([float(v2_by_tok[p["panel_token"]]["p_routed_t1_v26"]) for p in oof_panels], dtype=np.float32)
    p_v11 = np.array([float(v2_by_tok[p["panel_token"]]["p_routed_v11"]) for p in oof_panels], dtype=np.float32)

    z_cnx = bg50_center(p_cnx, folds)
    z_eff = bg50_center(p_eff, folds)
    z_v2 = bg50_center(p_v2, folds)
    z_v11 = bg50_center(p_v11, folds)
    z_w2 = (0.5 * z_cnx + 0.5 * z_eff).astype(np.float32)

    fc_cnx = frame_center_with_fallback(p_cnx, fids, folds)
    fc_eff = frame_center_with_fallback(p_eff, fids, folds)
    fc_v2 = frame_center_with_fallback(p_v2, fids, folds)
    fc_w2 = (0.5 * fc_cnx + 0.5 * fc_eff).astype(np.float32)

    tracks = {
        "bg50_w2": z_w2,
        "bg50_stack_60_40": (0.60 * z_w2 + 0.40 * z_v2).astype(np.float32),
        "bg50_stack_55_35_10": (0.55 * z_w2 + 0.35 * z_v2 + 0.10 * z_v11).astype(np.float32),
        "bg50_stack_70_30": (0.70 * z_w2 + 0.30 * z_v2).astype(np.float32),
        "frame_center_stack_60_40": (0.60 * fc_w2 + 0.40 * fc_v2).astype(np.float32),
    }

    oof_results = {name: evaluate_z_nested(oof_panels, arr, evaluator) for name, arr in tracks.items()}

    print("=== Wave 2 bg50-Calibrated Strict Nested 3-Fold OOF TIoU_hotspot (24,883 panels) ===", flush=True)
    for name, res in oof_results.items():
        ne = res["nested_oof"]
        po = res["pooled_calibrated"]
        f0 = ne["by_fold"]["F0"]["tiou_hotspot"]
        f1 = ne["by_fold"]["F1"]["tiou_hotspot"]
        f2 = ne["by_fold"]["F2"]["tiou_hotspot"]
        print(
            f"  {name:26s}: Nested={ne['tiou_hotspot']:.4f} (P={ne['hotspot_precision']:.3f} R={ne['hotspot_recall']:.3f}) "
            f"[F0={f0:.4f} F1={f1:.4f} F2={f2:.4f}] | Pooled={po['tiou_hotspot']:.4f}@{po['thr']:.2f}",
            flush=True,
        )

    oof_cal_rows = []
    for i, p in enumerate(oof_panels):
        tok = p["panel_token"]
        r2 = w2_by_tok[tok]
        assert not any(math.isnan(float(v)) for v in (z_cnx[i], z_eff[i], z_w2[i], z_v2[i], z_v11[i], fc_w2[i], fc_v2[i]))
        oof_cal_rows.append(
            {
                "fold": p["fold"],
                "frame_id": p["frame_id"],
                "panel_token": tok,
                "y": r2["y"],
                "z_cnx": round(float(z_cnx[i]), 6),
                "z_eff": round(float(z_eff[i]), 6),
                "z_w2": round(float(z_w2[i]), 6),
                "z_v2": round(float(z_v2[i]), 6),
                "z_v11": round(float(z_v11[i]), 6),
                "z_stack_60_40": round(float(tracks["bg50_stack_60_40"][i]), 6),
                "z_stack_55_35_10": round(float(tracks["bg50_stack_55_35_10"][i]), 6),
                "z_stack_70_30": round(float(tracks["bg50_stack_70_30"][i]), 6),
                "fc_stack_60_40": round(float(tracks["frame_center_stack_60_40"][i]), 6),
            }
        )
    oof_cal_path = PROJECT_DIR / "outputs/evaluations/wave2_ir_context/oof_calibrated_scores.csv"
    with oof_cal_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(oof_cal_rows[0].keys()))
        w.writeheader()
        w.writerows(oof_cal_rows)

    # Part 2: Test Calibrated Scores + 0+180 Multi-View Aggregation
    s1_panels = json.loads((PROJECT_DIR / "outputs/predictions/stage3_full_fixed/stage1_ir_test_panels.json").read_text(encoding="utf-8"))
    v3_by_tok = {
        r["panel_token"]: r
        for r in csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_v3_hybrid/ir_test_scores.csv").open(encoding="utf-8-sig"))
    }
    v5_by_tok = {
        r["panel_token"]: r
        for r in csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_v5_multiscale/ir_test_scores.csv").open(encoding="utf-8-sig"))
    }
    ct_v5_by_tok = {
        r["panel_token"]: r
        for r in csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_v5_multiscale/col_true_v5_scores.csv").open(encoding="utf-8-sig"))
    }
    w2_test_rows = list(csv.DictReader((PROJECT_DIR / "outputs/predictions/wave2_ir_context/test_context_scores.csv").open(encoding="utf-8-sig")))
    mv_graph = json.loads((PROJECT_DIR / "outputs/predictions/wave1_ir_2class_seg/mv_graph_0_180.json").read_text(encoding="utf-8"))
    assert len(s1_panels) == len(w2_test_rows) == 27640

    is_pc = np.array([int(r["is_pseudo_color"]) for r in w2_test_rows], dtype=np.int32)
    zc_folds = [bg50_center(np.array([float(r[c]) for r in w2_test_rows], dtype=np.float32), is_pc) for c in ("p_cnx_F0", "p_cnx_F1", "p_cnx_F2")]
    ze_folds = [bg50_center(np.array([float(r[c]) for r in w2_test_rows], dtype=np.float32), is_pc) for c in ("p_eff_F0", "p_eff_F1", "p_eff_F2")]
    z_cnx_t = np.mean(zc_folds, axis=0).astype(np.float32)
    z_eff_t = np.mean(ze_folds, axis=0).astype(np.float32)
    z_w2_t = (0.5 * z_cnx_t + 0.5 * z_eff_t).astype(np.float32)

    p_v2_true = np.array(
        [
            float(v3_by_tok[r["panel_token"]]["p_therm_v1"])
            if float(v3_by_tok[r["panel_token"]]["min_side"]) < 48.0
            else float(v3_by_tok[r["panel_token"]]["p_ir_v26_blend"])
            for r in w2_test_rows
        ],
        dtype=np.float32,
    )
    z_v2_t = bg50_center(p_v2_true, is_pc)
    z_stack_t = (0.60 * z_w2_t + 0.40 * z_v2_t).astype(np.float32)

    s1_by_tok = {p["panel_token"]: p for p in s1_panels}
    by_fid_panels: dict[str, list[dict]] = defaultdict(list)
    cx_by_tok: dict[str, tuple[float, float]] = {}
    idx_by_tok = {r["panel_token"]: i for i, r in enumerate(w2_test_rows)}
    for p in s1_panels:
        by_fid_panels[p["frame_id"]].append(p)
        arr = np.asarray(p["points"], dtype=np.float32).reshape(-1, 2)
        cx_by_tok[p["panel_token"]] = (float(arr[:, 0].mean()), float(arr[:, 1].mean()))

    z_w2_mv = z_w2_t.copy()
    z_cnx_mv = z_cnx_t.copy()
    z_eff_mv = z_eff_t.copy()
    z_stack_mv = z_stack_t.copy()
    nv_arr = np.zeros(len(w2_test_rows), dtype=np.int32)

    for i, r in enumerate(w2_test_rows):
        tok = r["panel_token"]
        fid = r["frame_id"]
        adj = mv_graph["col_true"]["adj"] if is_pc[i] == 1 else mv_graph["col_false"]["adj"]
        cx, cy = cx_by_tok[tok]
        pw2, pcx, pef, pst = [], [], [], []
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
                qi = idx_by_tok[best_q]
                pw2.append(float(z_w2_t[qi]))
                pcx.append(float(z_cnx_t[qi]))
                pef.append(float(z_eff_t[qi]))
                pst.append(float(z_stack_t[qi]))
        nv_arr[i] = len(pw2)
        if pw2:
            z_w2_mv[i] = 0.5 * z_w2_t[i] + 0.5 * float(np.median(pw2))
            z_cnx_mv[i] = 0.5 * z_cnx_t[i] + 0.5 * float(np.median(pcx))
            z_eff_mv[i] = 0.5 * z_eff_t[i] + 0.5 * float(np.median(pef))
            z_stack_mv[i] = 0.5 * z_stack_t[i] + 0.5 * float(np.median(pst))

    test_cal_rows = []
    for i, r in enumerate(w2_test_rows):
        tok = r["panel_token"]
        v5r = v5_by_tok[tok]
        v4_old = float(ct_v5_by_tok[tok]["v4_fused_old"]) if tok in ct_v5_by_tok else 0.0
        vals = (z_w2_mv[i], z_cnx_mv[i], z_eff_mv[i], z_stack_mv[i], z_v2_t[i])
        assert all(np.isfinite(v) for v in vals), f"Non-finite calibrated value for {tok}"
        test_cal_rows.append(
            {
                "frame_id": r["frame_id"],
                "panel_token": tok,
                "is_pseudo_color": int(r["is_pseudo_color"]),
                "in_v5": int(v5r["pred_label"] == "hotspot"),
                "v5_score": round(float(v5r["v5_score"]), 6),
                "v5_trigger": v5r["v5_trigger"],
                "loc_clean_mv": round(float(v5r["loc_clean_mv"]), 6),
                "loc_hp12_mv": round(float(v5r["loc_hp12_mv"]), 6),
                "clip_ms_mv": round(float(v5r["clip_ms_mv"]), 6),
                "v4_fused_old": round(v4_old, 6),
                "n_partners_0_180": int(nv_arr[i]),
                "z_cnx": round(float(z_cnx_t[i]), 6),
                "z_eff": round(float(z_eff_t[i]), 6),
                "z_w2": round(float(z_w2_t[i]), 6),
                "z_v2": round(float(z_v2_t[i]), 6),
                "z_stack": round(float(z_stack_t[i]), 6),
                "z_cnx_mv": round(float(z_cnx_mv[i]), 6),
                "z_eff_mv": round(float(z_eff_mv[i]), 6),
                "z_w2_mv": round(float(z_w2_mv[i]), 6),
                "z_stack_mv": round(float(z_stack_mv[i]), 6),
            }
        )

    out_test_csv = PROJECT_DIR / "outputs/predictions/wave2_ir_context/test_calibrated_mv_scores.csv"
    with out_test_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(test_cal_rows[0].keys()))
        w.writeheader()
        w.writerows(test_cal_rows)

    cf_rows = [r for r in test_cal_rows if int(r["is_pseudo_color"]) == 0]
    ct_rows = [r for r in test_cal_rows if int(r["is_pseudo_color"]) == 1]
    cf_fids = {r["frame_id"] for r in cf_rows}
    ct_fids = {r["frame_id"] for r in ct_rows}

    v5_cf = _panel_centroids(PROJECT_DIR / "outputs/submissions/ready_to_upload/solar_aicup_2026_two_stage_v5_col_multiscale_mv.json", cf_fids)
    bs_cf = _panel_centroids(PROJECT_DIR / "outputs/submissions/ready_to_upload/solar_aicup_2026_official_baseline_qwen.json", cf_fids)
    rf_cf = _panel_centroids(PROJECT_DIR / "outputs/submissions/ready_to_upload/solar_aicup_2026_thermal_relative_p25.json", cf_fids)
    v4_ct = _panel_centroids(PROJECT_DIR / "outputs/submissions/ready_to_upload/solar_aicup_2026_two_stage_v4_col_detrend_multiview.json", ct_fids)
    v5_ct = _panel_centroids(PROJECT_DIR / "outputs/submissions/ready_to_upload/solar_aicup_2026_two_stage_v5_col_multiscale_mv.json", ct_fids)
    bs_ct = _panel_centroids(PROJECT_DIR / "outputs/submissions/ready_to_upload/solar_aicup_2026_official_baseline_qwen.json", ct_fids)

    print("\n=== col=False z_stack_mv Sweep (496 native-gray frames) ===", flush=True)
    cf_stats = {}
    for thr in (2.8, 3.0, 3.2, 3.5, 4.0):
        sub = [r for r in cf_rows if float(r["z_stack_mv"]) >= thr]
        kept = sum(1 for r in sub if int(r["in_v5"]) == 1)
        dropped = sum(1 for r in cf_rows if int(r["in_v5"]) == 1 and float(r["z_stack_mv"]) < thr)
        added = sum(1 for r in sub if int(r["in_v5"]) == 0)
        ov_bs = _overlap_with_set(sub, bs_cf, cx_by_tok)
        ov_rf = _overlap_with_set(sub, rf_cf, cx_by_tok)
        print(f"  z>={thr:.1f}: total={len(sub):3d} (v5_kept={kept:3d}, v5_drop={dropped:2d}, new={added:3d}) | BASE(128)={ov_bs:2d} | REF(144)={ov_rf:2d}", flush=True)
        cf_stats[f"{thr:.1f}"] = {"total": len(sub), "v5_kept": kept, "v5_dropped": dropped, "new_added": added, "ov_base": ov_bs, "ov_ref": ov_rf}

    key_fids = ("test_230", "test_531", "test_351", "test_011", "test_002", "test_208", "test_104")
    hybrids = {
        "H1": lambda r: (int(r["in_v5"]) == 1 and float(r["z_w2_mv"]) >= 0.8) or (float(r["z_w2_mv"]) >= 3.5 and float(r["v5_score"]) >= 2.0),
        "H2": lambda r: _is_h2(r),
        "H3": lambda r: (int(r["in_v5"]) == 1 and (float(r["z_w2_mv"]) >= 1.2 or float(r["clip_ms_mv"]) >= 25.0)) or (float(r["z_w2_mv"]) >= 3.0 and float(r["v5_score"]) >= 1.5),
    }
    print("\n=== col=True Hybrid Fusion Candidates (200 Ironbow frames) ===", flush=True)
    ct_stats = {}
    for hname, hfn in hybrids.items():
        sub = [r for r in ct_rows if hfn(r)]
        kept = sum(1 for r in sub if int(r["in_v5"]) == 1)
        dropped = 1522 - kept
        added = len(sub) - kept
        ov_v4 = _overlap_with_set(sub, v4_ct, cx_by_tok)
        ov_bs = _overlap_with_set(sub, bs_ct, cx_by_tok)
        fcounts = Counter(r["frame_id"] for r in sub)
        k_str = {fid: int(fcounts.get(fid, 0)) for fid in key_fids}
        print(f"  {hname}: total={len(sub):4d} (v5_kept={kept:4d}, v5_drop={dropped:3d}, new={added:3d}) | in_v4(973)={ov_v4:3d} | in_BASE(484)={ov_bs:3d} | keys={k_str}", flush=True)
        ct_stats[hname] = {"total": len(sub), "v5_kept": kept, "v5_dropped": dropped, "new_added": added, "ov_v4": ov_v4, "ov_base": ov_bs, "key_frames": k_str}

    # Part 3: Step 14 Visual QA Montages
    vis_dir = PROJECT_DIR / "visualizations/panel_pipeline/step_14_wave2_calibrated_qa"
    vis_dir.mkdir(parents=True, exist_ok=True)

    cf_sampled = _render_context_grid(
        [
            ("Row 1: col=False NEW strong (in_v5==0 & z_stack_mv >= 3.5)", [r for r in cf_rows if int(r["in_v5"]) == 0 and float(r["z_stack_mv"]) >= 3.5]),
            ("Row 2: col=False NEW mid (in_v5==0 & 2.8 <= z_stack_mv < 3.5)", [r for r in cf_rows if int(r["in_v5"]) == 0 and 2.8 <= float(r["z_stack_mv"]) < 3.5]),
            ("Row 3: col=False V5-kept (in_v5==1 & z_stack_mv >= 3.0)", [r for r in cf_rows if int(r["in_v5"]) == 1 and float(r["z_stack_mv"]) >= 3.0]),
            ("Row 4: col=False V5-REJECTED (in_v5==1 & z_stack_mv < 3.0)", [r for r in cf_rows if int(r["in_v5"]) == 1 and float(r["z_stack_mv"]) < 3.0]),
        ],
        s1_by_tok,
        vis_dir / "montage_cf_zstack_bands.png",
        mode="cf",
    )
    ct_sampled = _render_context_grid(
        [
            ("Row 1: col=True NEW high (in_v5==0 & z_w2_mv >= 3.5 & v5_score >= 1.5)", [r for r in ct_rows if int(r["in_v5"]) == 0 and float(r["z_w2_mv"]) >= 3.5 and float(r["v5_score"]) >= 1.5]),
            ("Row 2: col=True NEW mid (in_v5==0 & 2.5 <= z_w2_mv < 3.5 & v5_score >= 1.5)", [r for r in ct_rows if int(r["in_v5"]) == 0 and 2.5 <= float(r["z_w2_mv"]) < 3.5 and float(r["v5_score"]) >= 1.5]),
            ("Row 3: col=True V5-kept borderline (in_v5==1 & 0.8 <= z_w2_mv < 1.5)", [r for r in ct_rows if int(r["in_v5"]) == 1 and 0.8 <= float(r["z_w2_mv"]) < 1.5]),
            ("Row 4: col=True V5-REJECTED low (in_v5==1 & z_w2_mv < 0.8 & clip < 25.0)", [r for r in ct_rows if int(r["in_v5"]) == 1 and float(r["z_w2_mv"]) < 0.8 and float(r["clip_ms_mv"]) < 25.0]),
            ("Row 5: col=True V5 bullseye-protected (in_v5==1 & z_w2_mv < 0.8 & clip >= 25.0)", [r for r in ct_rows if int(r["in_v5"]) == 1 and float(r["z_w2_mv"]) < 0.8 and float(r["clip_ms_mv"]) >= 25.0]),
        ],
        s1_by_tok,
        vis_dir / "montage_ct_v5_vs_zw2_bands.png",
        mode="ct",
    )
    _render_7frames_calibrated(test_cal_rows, s1_by_tok, vis_dir / "montage_ct_7frames_calibrated.png")
    _update_qa_hub()

    out_sum = PROJECT_DIR / "outputs/evaluations/wave2_ir_context/calibrated_qa_summary.json"
    out_sum.write_text(
        json.dumps(
            {
                "oof_calibrated_benchmarks": oof_results,
                "col_false_zstack_sweep": cf_stats,
                "col_true_hybrids": ct_stats,
                "sampled_cf": cf_sampled,
                "sampled_ct": ct_sampled,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n[Step 14] Saved calibrated QA summary & 3 montages -> {out_sum} and {vis_dir}", flush=True)


if __name__ == "__main__":
    main()
