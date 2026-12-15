"""Wave 4 Evaluation: Strict Nested 3-Fold Official TIoU_crack, Test Delta Analysis, & Step 17 Visual QA."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .analyze_wave2_calibrated_qa import _logit, bg50_center
from .dataset import load_ground_truth
from .fast_scoring import BinaryThresholdEvaluator
from .run_stage2_eo_v2_f1_fix import _evaluate_eo_fine
from .run_stage2_ir_v2_size_routed import _group_balanced_weights, fit_weighted_l2_logreg, predict_weighted_l2_logreg
from .scoring import polygon_from_points
from .splits import build_manifest

PROJECT_DIR = Path("/mnt/d/AI/AI cup/solar")
TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")
FOLDS = ("F0", "F1", "F2")
Z_GRID = [round(float(x), 4) for x in np.linspace(-2.0, 12.0, 281)]


def evaluate_eo_z_nested(
    oof_panels: list[dict],
    scores: np.ndarray,
    evaluator: BinaryThresholdEvaluator,
) -> dict:
    """Evaluate continuous score array for EO crack via strict nested 3-fold threshold tuning."""
    nested_mask = [False] * len(oof_panels)
    thr_by_fold: dict[str, float] = {}
    by_fold: dict[str, dict[str, float | int]] = {}

    for val_fold in FOLDS:
        tr_folds = {f for f in FOLDS if f != val_fold}
        best_f1 = -1.0
        best_thr = 3.0
        for thr in Z_GRID:
            m = evaluator.evaluate((scores >= thr).tolist(), allowed_folds=tr_folds)
            f1 = float(m["per_class"]["crack"]["f1"])
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
        thr_by_fold[val_fold] = float(best_thr)
        for i, p in enumerate(oof_panels):
            if p["fold"] == val_fold:
                nested_mask[i] = bool(float(scores[i]) >= best_thr)
        fm = evaluator.evaluate(nested_mask, allowed_folds={val_fold})
        by_fold[val_fold] = {
            "threshold": float(best_thr),
            "tiou_crack": float(fm["per_class"]["crack"]["f1"]),
            "crack_precision": float(fm["per_class"]["crack"]["precision"]),
            "crack_recall": float(fm["per_class"]["crack"]["recall"]),
            "tiou_solar_panel": float(fm["per_class"]["solar_panel"]["f1"]),
            "crack_preds": int(fm["per_class"]["crack"]["prediction_count"]),
        }

    np_all = evaluator.evaluate(nested_mask)
    pooled_best = {"threshold": 3.0, "tiou_crack": -1.0, "crack_precision": 0.0, "crack_recall": 0.0, "tiou_solar_panel": 0.0, "crack_preds": 0}
    for thr in Z_GRID:
        pm = evaluator.evaluate((scores >= thr).tolist())
        f1 = float(pm["per_class"]["crack"]["f1"])
        if f1 > pooled_best["tiou_crack"]:
            pooled_best = {
                "threshold": float(thr),
                "tiou_crack": f1,
                "crack_precision": float(pm["per_class"]["crack"]["precision"]),
                "crack_recall": float(pm["per_class"]["crack"]["recall"]),
                "tiou_solar_panel": float(pm["per_class"]["solar_panel"]["f1"]),
                "crack_preds": int(pm["per_class"]["crack"]["prediction_count"]),
            }

    pooled_mask = (scores >= pooled_best["threshold"]).tolist()
    pooled_by_fold = {}
    for fl in FOLDS:
        fm = evaluator.evaluate(pooled_mask, allowed_folds={fl})
        pooled_by_fold[fl] = {
            "tiou_crack": float(fm["per_class"]["crack"]["f1"]),
            "crack_precision": float(fm["per_class"]["crack"]["precision"]),
            "crack_recall": float(fm["per_class"]["crack"]["recall"]),
            "crack_preds": int(fm["per_class"]["crack"]["prediction_count"]),
        }
    pooled_best["by_fold"] = pooled_by_fold

    return {
        "nested_oof": {
            "tiou_crack": float(np_all["per_class"]["crack"]["f1"]),
            "crack_precision": float(np_all["per_class"]["crack"]["precision"]),
            "crack_recall": float(np_all["per_class"]["crack"]["recall"]),
            "tiou_solar_panel": float(np_all["per_class"]["solar_panel"]["f1"]),
            "crack_preds": int(np_all["per_class"]["crack"]["prediction_count"]),
            "thresholds_by_fold": thr_by_fold,
            "by_fold": by_fold,
        },
        "pooled_calibrated": pooled_best,
    }


def _make_pair_tile(
    img_bgr: np.ndarray,
    points: list,
    tile_w: int = 128,
    tile_h: int = 180,
) -> np.ndarray:
    """Create side-by-side [RGB 1.5x context w/ polygon | CLAHE panel view] tile."""
    pts = np.asarray(points, dtype=np.float32)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    pw, ph = max(8.0, float(x1 - x0)), max(8.0, float(y1 - y0))
    cx0 = max(0, int(round(x0 - 0.25 * pw)))
    cy0 = max(0, int(round(y0 - 0.25 * ph)))
    cx1 = min(img_bgr.shape[1], int(round(x1 + 0.25 * pw)))
    cy1 = min(img_bgr.shape[0], int(round(y1 + 0.25 * ph)))
    crop = img_bgr[cy0:cy1, cx0:cx1].copy()
    if crop.size == 0:
        crop = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)

    rel = np.round(pts - np.array([[cx0, cy0]], dtype=np.float32)).astype(np.int32)
    rgb_ctx = crop.copy()
    cv2.polylines(rgb_ctx, [rel], True, (0, 255, 0), 2, cv2.LINE_AA)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8)).apply(gray)
    clahe_bgr = cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)
    cv2.polylines(clahe_bgr, [rel], True, (0, 220, 255), 1, cv2.LINE_AA)

    interp = cv2.INTER_AREA if crop.shape[0] > tile_h else cv2.INTER_LINEAR
    left = cv2.resize(rgb_ctx, (tile_w, tile_h), interpolation=interp)
    right = cv2.resize(clahe_bgr, (tile_w, tile_h), interpolation=interp)
    return np.concatenate([left, right], axis=1)


def render_eo_montage(
    title: str,
    items: list[dict],
    poly_by_tok: dict[str, list],
    img_dir: Path,
    out_path: Path,
    *,
    n_cols: int = 5,
    mode: str = "test",
) -> None:
    tile_w, tile_h = 128, 176
    pair_w = tile_w * 2
    cell_w = pair_w + 12
    cell_h = tile_h + 44
    hdr_h = 34
    n_rows = max(1, math.ceil(len(items) / n_cols))
    canvas = np.full((hdr_h + n_rows * cell_h + 8, n_cols * cell_w, 3), 18, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], hdr_h), (34, 44, 58), -1)
    cv2.putText(canvas, f"{title} (n={len(items)}) [Left=RGB 1.5x, Right=CLAHE]", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    img_cache: dict[str, np.ndarray] = {}
    for idx, r in enumerate(items):
        row_i = idx // n_cols
        col_i = idx % n_cols
        fid = r["frame_id"]
        if fid not in img_cache:
            p = img_dir / f"{fid}.jpg"
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(p)
            img_cache[fid] = im
        pair = _make_pair_tile(img_cache[fid], poly_by_tok[r["panel_token"]], tile_w=tile_w, tile_h=tile_h)
        ox = col_i * cell_w + 6
        oy = hdr_h + row_i * cell_h + 4
        canvas[oy : oy + tile_h, ox : ox + pair_w] = pair

        ts = r["panel_token"].replace("test_", "t").replace("train_", "tr")
        if mode == "oof_f1":
            l1 = f"#{idx+1} {ts} w4p={r['w4_prob']:.3f} z={r['w4_bg50']:.2f}"
            l2 = f"old_v11={r['p_eo_v11_v1']:.3f} wf={r['p_wf_pc']:.2f} fus={r['p_fus_v11']:.2f}"
            col = (120, 255, 160) if r["w4_prob"] >= 0.5 else (110, 175, 255)
        else:
            l1 = f"#{r.get('disp_rank', idx+1)} {ts} w4={r['w4_blend']:.2f} (p={r['w4_prob']:.2f})"
            l2 = f"v7={r['score_eo']:.2f} f={r['w4_full']:.1f}/o={r['w4_oof3']:.1f} r={r['min_w']:.0f}x{r['min_h']:.0f}"
            if r["score_eo"] >= 0.5 and r["w4_blend"] < 0.0:
                col = (110, 130, 255)
            elif r["score_eo"] < 0.5 and r["w4_blend"] >= 2.0:
                col = (120, 255, 160)
            else:
                col = (225, 235, 245)

        cv2.putText(canvas, l1, (ox, oy + tile_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
        cv2.putText(canvas, l2, (ox, oy + tile_h + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (205, 210, 220), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def write_step17_html(out_dir: Path, oof_summary: dict, test_stats: dict) -> None:
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <title>Step 17 — Wave 4 EO Crack 6-Ch Context QA</title>
  <style>
    body {{ margin: 0; padding: 24px; background: #0f1218; color: #e6ecf5; font-family: "Segoe UI", "Microsoft JhengHei", sans-serif; }}
    h1 {{ margin-top: 0; color: #fff; }}
    .meta {{ background: #171c26; border: 1px solid #2a3342; border-radius: 10px; padding: 14px 18px; margin-bottom: 20px; line-height: 1.65; }}
    .card {{ background: #171c26; border: 1px solid #2a3342; border-radius: 10px; padding: 14px; margin-bottom: 22px; }}
    .card h2 {{ margin: 0 0 10px 0; font-size: 1.05rem; color: #38bdf8; }}
    img {{ max-width: 100%; height: auto; border-radius: 6px; border: 1px solid #2a3342; }}
    a {{ color: #4ade80; }}
  </style>
</head>
<body>
  <p><a href="../qa_hub.html">← 回 QA 總覽 Hub</a></p>
  <h1>Step 17 — Wave 4 EO Crack 曝光不變 6 通道上下文模型 QA</h1>
  <div class="meta">
    <b>Strict Nested 3-Fold Official TIoU_crack</b>：
    baseline <code>p_fus_v11</code> = <b>{oof_summary['baseline_p_fus_v11']['nested_oof']['tiou_crack']:.4f}</b> (F1={oof_summary['baseline_p_fus_v11']['nested_oof']['by_fold']['F1']['tiou_crack']:.4f}) →
    Wave 4 3-Arch Ensemble (<code>w4_raw_ens</code>) = <b>{oof_summary['w4_raw_ens']['nested_oof']['tiou_crack']:.4f}</b> (F1={oof_summary['w4_raw_ens']['nested_oof']['by_fold']['F1']['tiou_crack']:.4f}) /
    <code>w4_bg50_ens</code> = <b>{oof_summary['w4_bg50_ens']['nested_oof']['tiou_crack']:.4f}</b> (F1={oof_summary['w4_bg50_ens']['nested_oof']['by_fold']['F1']['tiou_crack']:.4f}) /
    <code>w4_plus_v2_nested</code> = <b>{oof_summary['w4_plus_v2_nested']['nested_oof']['tiou_crack']:.4f}</b> (F1={oof_summary['w4_plus_v2_nested']['nested_oof']['by_fold']['F1']['tiou_crack']:.4f})<br/>
    <b>Test EO 統計</b>：總共 {test_stats['total']} 塊，目前 v7 有 {test_stats['v7_count']} 顆，w4_blend >= 0 有 {test_stats['w4_pos_count']} 顆，w4_blend >= 2.0 有 {test_stats['w4_ge2_count']} 顆，v7 中被 Wave 4 評為 &lt; 0 有 {test_stats['v7_low_w4_count']} 顆。
  </div>
  <div class="card">
    <h2>1. v7 原有 46 顆按 Wave 4 分數低→高排序（檢查疑似誤報，如 #45/#46 細長矩陣爆框）</h2>
    <a href="montage_v7_all46_by_w4.png" target="_blank"><img src="montage_v7_all46_by_w4.png" alt="montage_v7_all46_by_w4" /></a>
  </div>
  <div class="card">
    <h2>2. Wave 4 新增候選 Top-40（score_eo &lt; 0.50，按 w4_blend 降序）</h2>
    <a href="montage_w4_new_top40.png" target="_blank"><img src="montage_w4_new_top40.png" alt="montage_w4_new_top40" /></a>
  </div>
  <div class="card">
    <h2>3. F1 類型 (126x203 亮面強反光) 排名 #20..#50 邊界檢視</h2>
    <a href="montage_w4_f1_126x203_borderline.png" target="_blank"><img src="montage_w4_f1_126x203_borderline.png" alt="montage_w4_f1_126x203_borderline" /></a>
  </div>
  <div class="card">
    <h2>4. Train OOF F1 全數 34 顆真實 Crack（Wave 4 零樣本跨站辨識力 vs 舊版 v11）</h2>
    <a href="montage_oof_f1_34cracks.png" target="_blank"><img src="montage_oof_f1_34cracks.png" alt="montage_oof_f1_34cracks" /></a>
  </div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")


def _update_qa_hub() -> None:
    hub_path = PROJECT_DIR / "visualizations/panel_pipeline/qa_hub.html"
    if not hub_path.is_file():
        return
    html = hub_path.read_text(encoding="utf-8")
    if "step_17_wave4_eo_crack_qa" in html:
        return
    section = """  <section>
    <h2>Step 17 — Wave 4 EO Crack 曝光不變 6 通道上下文模型 QA <span class="badge">Wave 4 EO 最新</span></h2>
    <div class="grid">
      <div class="card">
        <div class="card-header">
          <span class="card-title">v7 原有 46 顆 Crack 按 Wave 4 分數低→高檢視</span>
          <a class="btn" href="step_17_wave4_eo_crack_qa/montage_v7_all46_by_w4.png" target="_blank">開原圖 ↗</a>
        </div>
        <img class="preview" src="step_17_wave4_eo_crack_qa/montage_v7_all46_by_w4.png" alt="montage_v7_all46_by_w4" />
      </div>
      <div class="card">
        <div class="card-header">
          <span class="card-title">Wave 4 新增 Top-40 候選（補抓漏檢）</span>
          <a class="btn" href="step_17_wave4_eo_crack_qa/montage_w4_new_top40.png" target="_blank">開原圖 ↗</a>
        </div>
        <img class="preview" src="step_17_wave4_eo_crack_qa/montage_w4_new_top40.png" alt="montage_w4_new_top40" />
      </div>
      <div class="card">
        <div class="card-header">
          <span class="card-title">F1 類型 (126x203) #20..#50 邊界 & OOF F1 34 顆驗證</span>
          <a class="btn" href="step_17_wave4_eo_crack_qa/index.html" target="_blank">開完整報告 ↗</a>
        </div>
        <img class="preview" src="step_17_wave4_eo_crack_qa/montage_oof_f1_34cracks.png" alt="montage_oof_f1_34cracks" />
      </div>
    </div>
  </section>

  <section>
    <h2>Step 16"""
    if "  <section>\n    <h2>Step 16" in html:
        html = html.replace("  <section>\n    <h2>Step 16", section, 1)
        hub_path.write_text(html, encoding="utf-8")


def main() -> int:
    # Part 1: Strict Nested 3-Fold Official TIoU_crack on Train EO (27,134 panels, 352 GT cracks)
    oof_panels = json.loads((PROJECT_DIR / "outputs/evaluations/stage1_module_seg/selected_eo_oof_panels.json").read_text(encoding="utf-8"))
    v2_by_tok = {r["panel_token"]: r for r in csv.DictReader((PROJECT_DIR / "outputs/evaluations/stage2_eo_crack_v2/oof_scores.csv").open(encoding="utf-8-sig"))}
    w4_by_tok = {r["panel_token"]: r for r in csv.DictReader((PROJECT_DIR / "outputs/evaluations/wave4_eo_context/oof_eo_context_scores.csv").open(encoding="utf-8-sig"))}
    assert len(oof_panels) == len(v2_by_tok) == len(w4_by_tok) == 27134

    with (PROJECT_DIR / "docs/train_groups.csv").open(newline="", encoding="utf-8-sig") as f:
        fold_by_frame = {row["frame_id"]: row["fold"] for row in build_manifest(csv.DictReader(f))}
    gt_eo = [g for g in load_ground_truth(PROJECT_DIR / "data/raw/9_16_train_set/train") if g["modality"] == "EO"]
    gt_eo_geom = [{**g, "_geom": polygon_from_points(g["points"])} for g in gt_eo]
    panel_geoms = [polygon_from_points(p["points"]) for p in oof_panels]
    evaluator = BinaryThresholdEvaluator(gt_eo_geom, oof_panels, panel_geoms, "crack", fold_by_frame)

    p_fus_v11 = np.array([float(v2_by_tok[p["panel_token"]]["p_fus_v11"]) for p in oof_panels], dtype=np.float32)
    baseline_res = _evaluate_eo_fine(oof_panels, p_fus_v11, evaluator)
    base_nested = baseline_res["nested_oof"]["tiou_crack"]
    print(f"[Sanity Check] p_fus_v11 Nested={base_nested:.4f}, Pooled={baseline_res['pooled_calibrated']['tiou_crack']:.4f}", flush=True)
    if abs(base_nested - 0.8004) > 0.005:
        raise RuntimeError(f"Baseline TIoU_crack reproduction mismatch: got {base_nested:.4f}, expected ~0.8004")

    folds = np.array([p["fold"] for p in oof_panels])
    sample_w4 = next(iter(w4_by_tok.values()))
    active_tags = [t for t in ("cnx", "eff", "swin") if f"logit_{t}" in sample_w4]
    assert len(active_tags) >= 2, f"Expected >=2 arch columns, got {active_tags}"

    lg_by_tag = {
        t: np.array([float(w4_by_tok[p["panel_token"]][f"logit_{t}"]) for p in oof_panels], dtype=np.float32)
        for t in active_tags
    }
    pr_by_tag = {
        t: np.array([float(w4_by_tok[p["panel_token"]][f"prob_{t}"]) for p in oof_panels], dtype=np.float32)
        for t in active_tags
    }
    z_by_tag = {t: bg50_center(pr_by_tag[t], folds) for t in active_tags}

    w4_raw_ens = np.mean([lg_by_tag[t] for t in active_tags], axis=0).astype(np.float32)
    w4_bg50_ens = np.mean([z_by_tag[t] for t in active_tags], axis=0).astype(np.float32)

    # Previous v2 signals in logit space + strictly nested inner-fold stacking (no leakage)
    p_v11 = np.array([float(v2_by_tok[p["panel_token"]]["p_eo_v11_v1"]) for p in oof_panels], dtype=np.float32)
    p_hr11 = np.array([float(v2_by_tok[p["panel_token"]]["p_hr_v11"]) for p in oof_panels], dtype=np.float32)
    p_wf = np.array([float(v2_by_tok[p["panel_token"]]["p_wf_pc"]) for p in oof_panels], dtype=np.float32)
    lg_v11 = _logit(p_v11).astype(np.float32)
    lg_hr11 = _logit(p_hr11).astype(np.float32)
    lg_wf = _logit(p_wf).astype(np.float32)

    z_v11 = bg50_center(p_v11, folds)
    z_hr11 = bg50_center(p_hr11, folds)
    z_wf = bg50_center(p_wf, folds)
    w4_plus_v2_fixed = (0.65 * w4_bg50_ens + 0.15 * np.maximum(0.0, z_v11) * 0.3 + 0.10 * np.maximum(0.0, z_hr11) * 0.3 + 0.10 * np.maximum(0.0, z_wf) * 0.3).astype(np.float32)

    # Strictly nested inner-fold logreg stack
    y_all = np.array([1 if p["matched_gt_label"] == "crack" else 0 for p in oof_panels], dtype=np.int64)
    clean_mask = np.array([(p["matched_gt_label"] == "crack") or (float(p["best_defect_iou"]) < 0.1) for p in oof_panels], dtype=bool)
    X_stack = np.column_stack([z_by_tag[t] for t in active_tags] + [w4_bg50_ens, lg_v11, lg_hr11, lg_wf])
    groups = [p["fold"] for p in oof_panels]
    stack_probs = np.zeros(len(oof_panels), dtype=np.float32)
    for val_fold in FOLDS:
        tr = np.array([p["fold"] != val_fold for p in oof_panels], dtype=bool) & clean_mask
        va = np.array([p["fold"] == val_fold for p in oof_panels], dtype=bool)
        sw = _group_balanced_weights(y_all[tr], [groups[i] for i in np.flatnonzero(tr)], max_group_boost=4.0)
        lr = fit_weighted_l2_logreg(X_stack[tr], y_all[tr], sample_weights=sw, c_reg=0.25)
        stack_probs[va] = predict_weighted_l2_logreg(lr, X_stack[va])
    w4_plus_v2_nested = _logit(stack_probs).astype(np.float32)

    oof_tracks = {}
    for t in active_tags:
        oof_tracks[f"w4_{t}_raw"] = lg_by_tag[t]
    for t in active_tags:
        oof_tracks[f"w4_{t}_bg50"] = z_by_tag[t]
    oof_tracks["w4_raw_ens"] = w4_raw_ens
    oof_tracks["w4_bg50_ens"] = w4_bg50_ens
    oof_tracks["w4_plus_v2_fixed"] = w4_plus_v2_fixed
    oof_tracks["w4_plus_v2_nested"] = w4_plus_v2_nested
    evals = {"baseline_p_fus_v11": baseline_res}
    for name, arr in oof_tracks.items():
        evals[name] = evaluate_eo_z_nested(oof_panels, arr, evaluator)

    print("\n=== Wave 4 Strict Nested 3-Fold Official TIoU_crack Benchmark (27,134 panels, 352 GT) ===", flush=True)
    for name, res in evals.items():
        ne = res["nested_oof"]
        po = res["pooled_calibrated"]
        bf = ne["by_fold"]
        print(
            f"  {name:24s} | Nested={ne['tiou_crack']:.4f} (P={ne['crack_precision']:.3f} R={ne['crack_recall']:.3f} n={ne['crack_preds']:3d}) "
            f"[F0={bf['F0']['tiou_crack']:.3f} F1={bf['F1']['tiou_crack']:.3f} F2={bf['F2']['tiou_crack']:.3f}] | "
            f"Pooled={po['tiou_crack']:.4f} (n={po['crack_preds']:3d})",
            flush=True,
        )

    out_eval_dir = PROJECT_DIR / "outputs/evaluations/wave4_eo_context"
    out_eval_dir.mkdir(parents=True, exist_ok=True)
    (out_eval_dir / "wave4_summary.json").write_text(json.dumps(evals, indent=2), encoding="utf-8")

    # Part 2: Test EO Delta Analysis
    s1_te = json.loads((PROJECT_DIR / "outputs/predictions/stage3_full/stage1_eo_test_panels.json").read_text(encoding="utf-8"))
    te_w4 = list(csv.DictReader((PROJECT_DIR / "outputs/predictions/wave4_eo_context/test_eo_context_scores.csv").open(encoding="utf-8-sig")))
    te_v7 = {r["panel_token"]: r for r in csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_full_fixed/eo_test_scores.csv").open(encoding="utf-8-sig"))}
    assert len(s1_te) == len(te_w4) == len(te_v7) == 36752

    poly_test_by_tok: dict[str, list] = {}
    min_dims_by_tok: dict[str, tuple[float, float]] = {}
    for p in s1_te:
        tok = p["panel_token"]
        poly_test_by_tok[tok] = p["points"]
        rect = cv2.minAreaRect(np.asarray(p["points"], dtype=np.float32))
        mw, mh = sorted(rect[1])
        min_dims_by_tok[tok] = (float(mw), float(mh))

    w4_full_ens = np.array(
        [sum(float(r[f"logit_{t}_full"]) for t in active_tags) / len(active_tags) for r in te_w4],
        dtype=np.float32,
    )
    w4_oof3_ens = np.array(
        [sum(float(r[f"logit_{t}_oof3"]) for t in active_tags) / len(active_tags) for r in te_w4],
        dtype=np.float32,
    )
    w4_blend = (0.65 * w4_full_ens + 0.35 * w4_oof3_ens).astype(np.float32)
    te_grp = np.zeros(len(te_w4), dtype=np.int32)
    w4_full_bg50 = bg50_center(1.0 / (1.0 + np.exp(-np.clip(w4_full_ens, -30.0, 30.0))), te_grp)
    w4_oof3_bg50 = bg50_center(1.0 / (1.0 + np.exp(-np.clip(w4_oof3_ens, -30.0, 30.0))), te_grp)
    w4_blend_bg50 = (0.65 * w4_full_bg50 + 0.35 * w4_oof3_bg50).astype(np.float32)

    test_records = []
    out_csv = PROJECT_DIR / "outputs/predictions/wave4_eo_context/test_wave4_eo_scores.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        cols = [
            "panel_token", "frame_id", "tier", "min_w", "min_h", "rect_width", "rect_height",
            "score_eo", "in_v7", "w4_full", "w4_oof3", "w4_blend", "w4_prob",
            "w4_full_bg50", "w4_oof3_bg50", "w4_blend_bg50",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for i, r in enumerate(te_w4):
            tok = r["panel_token"]
            mw, mh = min_dims_by_tok[tok]
            sc_eo = float(r["score_eo"])
            wb = float(w4_blend[i])
            wp = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, wb)))))
            rec = {
                "panel_token": tok,
                "frame_id": r["frame_id"],
                "tier": r["tier"],
                "min_w": mw,
                "min_h": mh,
                "rect_width": float(r["rect_width"]),
                "rect_height": float(r["rect_height"]),
                "score_eo": sc_eo,
                "in_v7": 1 if sc_eo >= 0.5 else 0,
                "w4_full": float(w4_full_ens[i]),
                "w4_oof3": float(w4_oof3_ens[i]),
                "w4_blend": wb,
                "w4_prob": wp,
                "w4_full_bg50": float(w4_full_bg50[i]),
                "w4_oof3_bg50": float(w4_oof3_bg50[i]),
                "w4_blend_bg50": float(w4_blend_bg50[i]),
            }
            test_records.append(rec)
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in rec.items()})

    v7_cracks = sorted([r for r in test_records if r["in_v7"] == 1], key=lambda x: x["w4_blend"])
    print(f"\n=== ALL {len(v7_cracks)} v7 Test EO Cracks Sorted by w4_blend Ascending ===", flush=True)
    for i, r in enumerate(v7_cracks, 1):
        print(
            f"  v7#{i:2d} {r['panel_token']:15s} {r['tier']:6s} minR={r['min_w']:4.0f}x{r['min_h']:4.0f} csv={r['rect_width']:4.0f}x{r['rect_height']:4.0f} "
            f"v7={r['score_eo']:.4f} | w4_blend={r['w4_blend']:+.3f} (p={r['w4_prob']:.3f}) f={r['w4_full']:+.2f} o={r['w4_oof3']:+.2f}",
            flush=True,
        )

    new_cands = sorted([r for r in test_records if r["in_v7"] == 0], key=lambda x: x["w4_blend"], reverse=True)
    print("\n=== Top 40 NEW Test EO Candidates (in_v7 == 0) by w4_blend Descending ===", flush=True)
    for i, r in enumerate(new_cands[:40], 1):
        print(
            f"  NEW#{i:2d} {r['panel_token']:15s} {r['tier']:6s} minR={r['min_w']:4.0f}x{r['min_h']:4.0f} "
            f"v7={r['score_eo']:.4f} | w4_blend={r['w4_blend']:+.3f} (p={r['w4_prob']:.3f}) f={r['w4_full']:+.2f} o={r['w4_oof3']:+.2f}",
            flush=True,
        )

    # F1-like (126x203) frames in Test EO
    by_fid_test: dict[str, list[dict]] = defaultdict(list)
    for r in test_records:
        by_fid_test[r["frame_id"]].append(r)
    f1_like_fids = {
        fid for fid, lst in by_fid_test.items()
        if 115.0 <= float(np.median([x["min_w"] for x in lst])) <= 145.0
        and 180.0 <= float(np.median([x["min_h"] for x in lst])) <= 230.0
    }
    f1_like_sorted = sorted([r for r in test_records if r["frame_id"] in f1_like_fids], key=lambda x: x["w4_blend"], reverse=True)
    for idx, r in enumerate(f1_like_sorted, 1):
        r["disp_rank"] = idx
    print(f"\n=== F1-like (126x203, {len(f1_like_fids)} frames) Top 1..50 by w4_blend ===", flush=True)
    for i, r in enumerate(f1_like_sorted[:50], 1):
        print(
            f"  F1like#{i:2d} {r['panel_token']:15s} in_v7={r['in_v7']} v7={r['score_eo']:.4f} | "
            f"w4_blend={r['w4_blend']:+.3f} (p={r['w4_prob']:.3f}) f={r['w4_full']:+.2f} o={r['w4_oof3']:+.2f}",
            flush=True,
        )

    # Part 3: Step 17 Visual QA Montages + HTTP Hub
    qa_dir = PROJECT_DIR / "visualizations/panel_pipeline/step_17_wave4_eo_crack_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    te_img_dir = TMP_ROOT / "stage3_test_raw/EO"
    if not te_img_dir.is_dir():
        te_img_dir = PROJECT_DIR / "data/raw/9_30_test_set/test/EO/image"
    tr_img_dir = TMP_ROOT / "stage1_module_seg_folds/_raw_images/EO"

    render_eo_montage("v7 All 46 Cracks Sorted Lowest -> Highest w4_blend", v7_cracks, poly_test_by_tok, te_img_dir, qa_dir / "montage_v7_all46_by_w4.png", n_cols=5, mode="test")
    render_eo_montage("Wave 4 NEW Top-40 Candidates (Not in v7)", new_cands[:40], poly_test_by_tok, te_img_dir, qa_dir / "montage_w4_new_top40.png", n_cols=5, mode="test")
    render_eo_montage("F1-like (126x203) Borderline Ranks #20..#50 by w4_blend", f1_like_sorted[19:50], poly_test_by_tok, te_img_dir, qa_dir / "montage_w4_f1_126x203_borderline.png", n_cols=5, mode="test")

    poly_oof_by_tok = {p["panel_token"]: p["points"] for p in oof_panels}
    oof_f1_items = []
    for i, p in enumerate(oof_panels):
        if p["fold"] == "F1" and p["matched_gt_label"] == "crack":
            tok = p["panel_token"]
            w4_ens_prob = float(sum(pr_by_tag[t][i] for t in active_tags) / len(active_tags))
            oof_f1_items.append({
                "panel_token": tok,
                "frame_id": p["frame_id"],
                "w4_prob": w4_ens_prob,
                "w4_bg50": float(w4_bg50_ens[i]),
                "p_eo_v11_v1": float(v2_by_tok[tok]["p_eo_v11_v1"]),
                "p_wf_pc": float(v2_by_tok[tok]["p_wf_pc"]),
                "p_fus_v11": float(v2_by_tok[tok]["p_fus_v11"]),
            })
    oof_f1_items.sort(key=lambda x: x["w4_prob"], reverse=True)
    render_eo_montage("Train OOF F1 All 34 Real Cracks (Wave 4 Zero-Shot vs v11)", oof_f1_items, poly_oof_by_tok, tr_img_dir, qa_dir / "montage_oof_f1_34cracks.png", n_cols=5, mode="oof_f1")

    test_stats = {
        "total": len(test_records),
        "v7_count": len(v7_cracks),
        "w4_pos_count": sum(1 for r in test_records if r["w4_blend"] >= 0.0),
        "w4_ge2_count": sum(1 for r in test_records if r["w4_blend"] >= 2.0),
        "v7_low_w4_count": sum(1 for r in v7_cracks if r["w4_blend"] < 0.0),
    }
    write_step17_html(qa_dir, evals, test_stats)
    _update_qa_hub()
    print(f"[wave4/eval] Step 17 QA written to {qa_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
