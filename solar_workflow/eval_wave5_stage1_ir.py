"""Wave 5A Stage-1 IR OOF Benchmark, Winning Test IR 2-View Fusion Export, & Step 18 Visual QA."""
from __future__ import annotations

import csv
import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from .dataset import load_ground_truth
from .fast_scoring import fast_score_tiou as score_tiou
from .run_stage1_module_seg import TMP_ROOT
from .run_stage3_ir_gray_fix import _load_ir_gray_module, sanitize_polygon
from .scoring import polygon_from_points
from .splits import build_manifest
from .stage1_mask_fusion import fuse_frame_polygons, predict_yolo_seg_2view_hflip

PROJECT_DIR = Path("/mnt/d/AI/AI cup/solar")
FOLDS = ("F0", "F1", "F2")
SCORE_THRS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def _iou_bbox(ga, ba, gb, bb) -> float:
    if ba[2] <= bb[0] or bb[2] <= ba[0] or ba[3] <= bb[1] or bb[3] <= ba[1]:
        return 0.0
    inter = ga.intersection(gb).area
    if inter <= 0.0:
        return 0.0
    union = ga.area + gb.area - inter
    return float(inter / union) if union > 0.0 else 0.0


def _load_frame_sizes(fids: list[str], img_dir: Path) -> dict[str, tuple[int, int]]:
    sizes: dict[str, tuple[int, int]] = {}
    for fid in fids:
        im = cv2.imread(str(img_dir / f"{fid}.jpg"), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(img_dir / f"{fid}.jpg")
        h, w = im.shape[:2]
        sizes[fid] = (w, h)
    return sizes


def _load_2view_preds(arch: str, modality: str = "IR") -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    orig_all: dict[str, list[dict]] = {}
    hflip_all: dict[str, list[dict]] = {}
    for fold in FOLDS:
        d = PROJECT_DIR / "outputs/predictions/wave5_stage1" / arch / fold / modality
        orig_all.update(json.loads((d / "preds_orig.json").read_text(encoding="utf-8")))
        hflip_all.update(json.loads((d / "preds_hflip.json").read_text(encoding="utf-8")))
    return orig_all, hflip_all


def _build_fused_oof(
    frame_ids: list[str],
    frame_sizes: dict[str, tuple[int, int]],
    fold_by_frame: dict[str, str],
    weighted_sources: list[tuple[float, dict[str, list[dict]]]],
    *,
    min_score_thr: float = 0.25,
) -> list[dict]:
    preds = []
    for fid in frame_ids:
        w, h = frame_sizes[fid]
        src_list = [(wt, src_dict.get(fid, [])) for wt, src_dict in weighted_sources]
        fused = fuse_frame_polygons(
            src_list,
            width=w,
            height=h,
            iou_thr=0.50,
            score_thr=min_score_thr,
            mask_thr=0.50,
            max_vertices=100,
            max_det=500,
        )
        fold = fold_by_frame[fid]
        for det in fused:
            gm = polygon_from_points(det["points"])
            if gm is None:
                continue
            preds.append({
                "image_id": f"IR/{fid}",
                "frame_id": fid,
                "modality": "IR",
                "fold": fold,
                "label": "solar_panel",
                "points": det["points"],
                "score": float(det["score"]),
                "_geom": gm,
                "_bounds": gm.bounds,
            })
    return preds


def _evaluate_oof_preds(
    preds: list[dict],
    gt_ir_mod: list[dict],
    gt_hotspot_by_frame: dict[str, list[dict]],
    fold_by_frame: dict[str, str],
    thrs: tuple[float, ...] = SCORE_THRS,
) -> dict:
    sweep = []
    for thr in thrs:
        kept = [p for p in preds if float(p["score"]) >= thr]
        pooled = score_tiou(gt_ir_mod, kept)["per_class"]["solar_panel"]
        sweep.append({
            "thr": float(thr),
            "tiou_module": float(pooled["f1"]),
            "precision": float(pooled["precision"]),
            "recall": float(pooled["recall"]),
            "pred_count": int(pooled["prediction_count"]),
        })
    best_pooled = max(sweep, key=lambda r: (r["tiou_module"], r["recall"]))

    # Strict nested 3-fold threshold selection
    nested_kept = []
    thr_by_fold = {}
    for val_fold in FOLDS:
        tr_folds = {f for f in FOLDS if f != val_fold}
        gt_tr = [g for g in gt_ir_mod if fold_by_frame[g["frame_id"]] in tr_folds]
        best_tr_thr = best_pooled["thr"]
        best_tr_f1 = -1.0
        for thr in thrs:
            p_tr = [p for p in preds if p["fold"] in tr_folds and float(p["score"]) >= thr]
            f1 = float(score_tiou(gt_tr, p_tr)["per_class"]["solar_panel"]["f1"])
            if f1 > best_tr_f1:
                best_tr_f1 = f1
                best_tr_thr = thr
        thr_by_fold[val_fold] = float(best_tr_thr)
        for p in preds:
            if p["fold"] == val_fold and float(p["score"]) >= best_tr_thr:
                nested_kept.append(p)

    nested_pooled = score_tiou(gt_ir_mod, nested_kept)["per_class"]["solar_panel"]

    # Per-fold breakdown & defect recall at nested thresholds and at best pooled threshold
    def _fold_and_defect(kept_list: list[dict]) -> tuple[dict, int, int]:
        kept_by_f: dict[str, list[dict]] = defaultdict(list)
        for p in kept_list:
            kept_by_f[p["frame_id"]].append(p)
        by_fold = {}
        tot_def = 0
        tot_hits = 0
        for fl in FOLDS:
            f_gt = [g for g in gt_ir_mod if fold_by_frame[g["frame_id"]] == fl]
            f_pr = [p for p in kept_list if p["fold"] == fl]
            f_res = score_tiou(f_gt, f_pr)["per_class"]["solar_panel"]
            d_tot = 0
            d_hit = 0
            for fid, d_list in gt_hotspot_by_frame.items():
                if fold_by_frame[fid] != fl:
                    continue
                plist = kept_by_f.get(fid, [])
                for dg in d_list:
                    d_tot += 1
                    best_iou = max((_iou_bbox(dg["_geom"], dg["_bounds"], p["_geom"], p["_bounds"]) for p in plist), default=0.0)
                    if best_iou >= 0.50:
                        d_hit += 1
            tot_def += d_tot
            tot_hits += d_hit
            by_fold[fl] = {
                "tiou_module": float(f_res["f1"]),
                "precision": float(f_res["precision"]),
                "recall": float(f_res["recall"]),
                "pred_count": int(f_res["prediction_count"]),
                "defect_hits": d_hit,
                "defect_gt": d_tot,
            }
        return by_fold, tot_hits, tot_def

    nested_bf, nested_hits, nested_def = _fold_and_defect(nested_kept)
    pooled_kept = [p for p in preds if float(p["score"]) >= best_pooled["thr"]]
    pooled_bf, pooled_hits, pooled_def = _fold_and_defect(pooled_kept)

    return {
        "nested_oof": {
            "tiou_module": float(nested_pooled["f1"]),
            "precision": float(nested_pooled["precision"]),
            "recall": float(nested_pooled["recall"]),
            "pred_count": int(nested_pooled["prediction_count"]),
            "defect_hits_iou50": nested_hits,
            "defect_gt": nested_def,
            "thr_by_fold": thr_by_fold,
            "by_fold": nested_bf,
        },
        "pooled_calibrated": {
            **best_pooled,
            "defect_hits_iou50": pooled_hits,
            "defect_gt": pooled_def,
            "by_fold": pooled_bf,
        },
    }


def _ensure_test_ir_gray_dir() -> Path:
    gray_dir = TMP_ROOT / "stage3_test_raw_gray/IR"
    gray_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = PROJECT_DIR / "data/raw/9_30_test_set/test/IR/image"
    src_jpgs = sorted(raw_dir.glob("*.jpg"))
    assert len(src_jpgs) == 696, f"Expected 696 test IR images, got {len(src_jpgs)}"
    existing = len(list(gray_dir.glob("*.jpg")))
    if existing == 696:
        return gray_dir
    ir_mod = _load_ir_gray_module(PROJECT_DIR)
    for src in src_jpgs:
        dst = gray_dir / src.name
        if not dst.is_file():
            gray = ir_mod.load_grayscale_array(src)
            cv2.imwrite(str(dst), gray, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert len(list(gray_dir.glob("*.jpg"))) == 696
    return gray_dir


def _render_compare_6frames(
    old_by_f: dict[str, list[dict]],
    new_by_f: dict[str, list[dict]],
    out_path: Path,
) -> None:
    rows = []
    raw_dir = PROJECT_DIR / "data/raw/9_30_test_set/test/IR/image"
    for fid in ("test_230", "test_531", "test_351", "test_011", "test_002", "test_104"):
        im = cv2.imread(str(raw_dir / f"{fid}.jpg"), cv2.IMREAD_COLOR)
        left = im.copy()
        right = im.copy()
        for d in old_by_f.get(fid, []):
            pts = np.round(np.asarray(d["points"], dtype=np.float32)).astype(np.int32)
            cv2.polylines(left, [pts], True, (0, 210, 255), 1, cv2.LINE_AA)
        for d in new_by_f.get(fid, []):
            pts = np.round(np.asarray(d["points"], dtype=np.float32)).astype(np.int32)
            cv2.polylines(right, [pts], True, (0, 255, 110), 1, cv2.LINE_AA)

        cv2.rectangle(left, (0, 0), (310, 26), (0, 0, 0), -1)
        cv2.putText(left, f"{fid} OLD 26s@640 (n={len(old_by_f.get(fid, []))})", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.rectangle(right, (0, 0), (330, 26), (0, 0, 0), -1)
        cv2.putText(right, f"{fid} Wave-5 Fused (n={len(new_by_f.get(fid, []))})", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1, cv2.LINE_AA)
        rows.append(np.concatenate([cv2.resize(left, (480, 384)), cv2.resize(right, (480, 384))], axis=1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.concatenate(rows, axis=0))


def _update_qa_hub() -> None:
    hub_path = PROJECT_DIR / "visualizations/panel_pipeline/qa_hub.html"
    if not hub_path.is_file():
        return
    html = hub_path.read_text(encoding="utf-8")
    if "step_18_wave5_stage1_ir_qa" in html:
        return
    section = """  <section>
    <h2>Step 18 — Wave 5A Stage-1 IR 多模型多尺度 2-View 像素遮罩融合 QA <span class="badge">Wave 5A IR</span></h2>
    <div class="grid">
      <div class="card">
        <div class="card-header">
          <span class="card-title">關鍵 6 圖框對比：舊版 yolo26s-seg@640 vs Wave 5A 多模型融合多邊形</span>
          <a class="btn" href="step_18_wave5_stage1_ir_qa/compare_6frames_ir.png" target="_blank">開原圖 ↗</a>
        </div>
        <img class="preview" src="step_18_wave5_stage1_ir_qa/compare_6frames_ir.png" alt="compare_6frames_ir" />
      </div>
    </div>
  </section>

"""
    anchor = "  <section>\n    <h2>Step "
    if anchor in html:
        html = html.replace(anchor, section + anchor, 1)
        hub_path.write_text(html, encoding="utf-8")


def main() -> int:
    t0 = time.time()
    with (PROJECT_DIR / "docs/train_groups.csv").open(newline="", encoding="utf-8-sig") as f:
        fold_by_frame = {row["frame_id"]: row["fold"] for row in build_manifest(csv.DictReader(f))}
    frame_ids = sorted(fold_by_frame.keys())
    frame_sizes = _load_frame_sizes(frame_ids, TMP_ROOT / "stage1_module_seg_folds/_raw_images/IR")

    gt_all = load_ground_truth(PROJECT_DIR / "data/raw/9_16_train_set/train")
    gt_ir_mod = []
    gt_hotspot_by_frame: dict[str, list[dict]] = defaultdict(list)
    for g in gt_all:
        if g["modality"] != "IR":
            continue
        gm = polygon_from_points(g["points"])
        item = {
            "image_id": g["image_id"],
            "frame_id": g["frame_id"],
            "label": "solar_panel",
            "orig_label": g["label"],
            "points": g["points"],
            "_geom": gm,
            "_bounds": gm.bounds if gm is not None else (0.0, 0.0, 0.0, 0.0),
        }
        gt_ir_mod.append(item)
        if g["label"] == "hotspot":
            gt_hotspot_by_frame[g["frame_id"]].append(item)

    # Load baseline 26s@640 predictions
    base_26s_preds = []
    for fl in FOLDS:
        raw = json.loads((PROJECT_DIR / f"outputs/predictions/stage1_module_seg/yolo26s-seg/{fl}/IR/predictions.json").read_text(encoding="utf-8"))
        for r in raw:
            gm = polygon_from_points(r["points"])
            if gm is None:
                continue
            base_26s_preds.append({**r, "fold": fl, "_geom": gm, "_bounds": gm.bounds})

    # Load Wave 5A 2-view caches
    p11m_o, p11m_h = _load_2view_preds("yolo11m-seg", "IR")
    p26m_o, p26m_h = _load_2view_preds("yolo26m-seg", "IR")
    p11s_o, p11s_h = _load_2view_preds("yolo11s-seg", "IR")
    p26s_o, p26s_h = _load_2view_preds("yolo26s-seg", "IR")

    results: dict[str, dict] = {}
    results["baseline_26s_orig"] = _evaluate_oof_preds(base_26s_preds, gt_ir_mod, gt_hotspot_by_frame, fold_by_frame, thrs=(0.50, 0.60, 0.70, 0.75))
    print(
        f"[Sanity] baseline_26s_orig pooled={results['baseline_26s_orig']['pooled_calibrated']['tiou_module']:.4f} "
        f"(def={results['baseline_26s_orig']['pooled_calibrated']['defect_hits_iou50']}/444)",
        flush=True,
    )

    configs = {
        "11m_960_orig": [(1.0, p11m_o)],
        "11m_960_2view": [(1.0, p11m_o), (1.0, p11m_h)],
        "26m_960_orig": [(1.0, p26m_o)],
        "26m_960_2view": [(1.0, p26m_o), (1.0, p26m_h)],
        "ens_2arch_m960_4view": [(1.0, p11m_o), (1.0, p11m_h), (1.0, p26m_o), (1.0, p26m_h)],
        "ens_4arch_ms_8view": [
            (1.5, p11m_o), (1.5, p11m_h),
            (1.5, p26m_o), (1.5, p26m_h),
            (1.0, p11s_o), (1.0, p11s_h),
            (1.0, p26s_o), (1.0, p26s_h),
        ],
    }

    for name, src_spec in configs.items():
        fused_oof = _build_fused_oof(frame_ids, frame_sizes, fold_by_frame, src_spec, min_score_thr=0.25)
        results[name] = _evaluate_oof_preds(fused_oof, gt_ir_mod, gt_hotspot_by_frame, fold_by_frame)

    print("\n=== Wave 5A Stage-1 IR Strict OOF TIoU_module Benchmark (26,700 GT, 444 hotspots) ===", flush=True)
    for name, res in results.items():
        ne = res["nested_oof"]
        po = res["pooled_calibrated"]
        bf = ne["by_fold"]
        print(
            f"  {name:24s} | Nested={ne['tiou_module']:.4f} (P={ne['precision']:.4f} R={ne['recall']:.4f} n={ne['pred_count']:5d} def={ne['defect_hits_iou50']}/444) "
            f"[F0={bf['F0']['tiou_module']:.4f} F1={bf['F1']['tiou_module']:.4f} F2={bf['F2']['tiou_module']:.4f}] | "
            f"Pooled={po['tiou_module']:.4f}@{po['thr']:.2f} (def={po['defect_hits_iou50']}/444)",
            flush=True,
        )

    out_eval_dir = PROJECT_DIR / "outputs/evaluations/wave5_stage1"
    out_eval_dir.mkdir(parents=True, exist_ok=True)
    (out_eval_dir / "ir_oof_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Select winning ensemble between ens_2arch_m960_4view and ens_4arch_ms_8view (and check strict improvement guard)
    cand_names = ["ens_2arch_m960_4view", "ens_4arch_ms_8view"]
    winner_name = max(cand_names, key=lambda k: (results[k]["nested_oof"]["tiou_module"], results[k]["nested_oof"]["defect_hits_iou50"]))
    win_nested_tiou = float(results[winner_name]["nested_oof"]["tiou_module"])
    win_hits = int(results[winner_name]["nested_oof"]["defect_hits_iou50"])

    if win_nested_tiou <= 0.8831 or win_hits < 430:
        print(
            f"[HOLD Test Export] Winner {winner_name} Nested TIoU={win_nested_tiou:.4f} (<=0.8831) or def={win_hits} (<430). "
            "Skipping Test IR export per guard.",
            flush=True,
        )
        return 0

    win_thr = float(results[winner_name]["pooled_calibrated"]["thr"])
    print(f"\n[WINNING IR STAGE-1] {winner_name}: Nested={win_nested_tiou:.4f}, Pooled={results[winner_name]['pooled_calibrated']['tiou_module']:.4f}@{win_thr:.2f}, def={win_hits}/444", flush=True)

    # Part 2: Conditional Test IR 2-View Prediction + Winning Fusion Export
    test_gray_dir = _ensure_test_ir_gray_dir()
    test_fids = sorted(p.stem for p in test_gray_dir.glob("*.jpg"))
    test_sizes = _load_frame_sizes(test_fids, test_gray_dir)

    w5_train = PROJECT_DIR / "outputs/training/wave5_stage1"
    s1_train = PROJECT_DIR / "outputs/training/stage1_module_seg"
    if winner_name == "ens_2arch_m960_4view":
        model_specs = [
            ("yolo11m-seg", 1.0, 960, w5_train / "yolo11m-seg/full/IR/weights/best.pt"),
            ("yolo26m-seg", 1.0, 960, w5_train / "yolo26m-seg/full/IR/weights/best.pt"),
        ]
    else:
        model_specs = [
            ("yolo11m-seg", 1.5, 960, w5_train / "yolo11m-seg/full/IR/weights/best.pt"),
            ("yolo26m-seg", 1.5, 960, w5_train / "yolo26m-seg/full/IR/weights/best.pt"),
            ("yolo11s-seg", 1.0, 640, s1_train / "yolo11s-seg/full/IR/weights/best.pt"),
            ("yolo26s-seg", 1.0, 640, s1_train / "yolo26s-seg/full/IR/weights/best.pt"),
        ]

    test_weighted_sources: list[tuple[float, dict[str, list[dict]]]] = []
    for arch, wt, imgsz, ckpt in model_specs:
        pred_dir = PROJECT_DIR / "outputs/predictions/wave5_stage1" / arch / "test/IR"
        po_path = pred_dir / "preds_orig.json"
        ph_path = pred_dir / "preds_hflip.json"
        if po_path.is_file() and ph_path.is_file():
            po = json.loads(po_path.read_text(encoding="utf-8"))
            ph = json.loads(ph_path.read_text(encoding="utf-8"))
        else:
            po, ph = predict_yolo_seg_2view_hflip(
                ckpt,
                test_gray_dir,
                "IR",
                imgsz,
                conf=0.15,
                iou=0.70,
                max_det=500,
                max_vertices=100,
                batch=8,
                device="0",
            )
            pred_dir.mkdir(parents=True, exist_ok=True)
            po_path.write_text(json.dumps(po, ensure_ascii=False), encoding="utf-8")
            ph_path.write_text(json.dumps(ph, ensure_ascii=False), encoding="utf-8")
            gc.collect()
            torch.cuda.empty_cache()
        test_weighted_sources.append((wt, po))
        test_weighted_sources.append((wt, ph))

    exported_panels: list[dict] = []
    new_by_f: dict[str, list[dict]] = defaultdict(list)
    max_verts_seen = 0
    for fid in test_fids:
        w, h = test_sizes[fid]
        fused = fuse_frame_polygons(
            [(wt, src.get(fid, [])) for wt, src in test_weighted_sources],
            width=w,
            height=h,
            iou_thr=0.50,
            score_thr=win_thr,
            mask_thr=0.50,
            max_vertices=100,
            max_det=500,
        )
        for idx, det in enumerate(fused):
            pts = sanitize_polygon(det["points"], max_vertices=100)
            if pts is None:
                continue
            gm = polygon_from_points(pts)
            assert gm is not None and gm.is_valid and not gm.is_empty and gm.area > 0
            max_verts_seen = max(max_verts_seen, len(pts))
            rec = {
                "image_id": f"IR/{fid}",
                "frame_id": fid,
                "modality": "IR",
                "fold": "test",
                "panel_idx": idx,
                "panel_token": f"{fid}_P{idx:03d}",
                "label": "solar_panel",
                "points": pts,
                "score": round(float(det["score"]), 6),
            }
            exported_panels.append(rec)
            new_by_f[fid].append(rec)

    counts_per_frame = [len(new_by_f[fid]) for fid in test_fids]
    empty_frames = sum(1 for c in counts_per_frame if c == 0)
    assert empty_frames == 0, f"Found {empty_frames} empty Test IR frames!"
    assert max(counts_per_frame) <= 500
    assert max_verts_seen <= 100

    out_json = PROJECT_DIR / "outputs/predictions/wave5_stage1/stage1_ir_test_panels_w5.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(exported_panels, ensure_ascii=False), encoding="utf-8")

    # Diff stats vs old stage1_ir_test_panels.json
    old_panels = json.loads((PROJECT_DIR / "outputs/predictions/stage3_full_fixed/stage1_ir_test_panels.json").read_text(encoding="utf-8"))
    old_by_f: dict[str, list[dict]] = defaultdict(list)
    for p in old_panels:
        old_by_f[p["frame_id"]].append(p)
    v3_rows = list(csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_v3_hybrid/ir_test_scores.csv").open(encoding="utf-8-sig")))
    ct_fids = {r["frame_id"] for r in v3_rows if int(r["is_pseudo_color"]) == 1}

    old_ct = sum(len(old_by_f[fid]) for fid in ct_fids)
    old_cf = len(old_panels) - old_ct
    new_ct = sum(len(new_by_f[fid]) for fid in ct_fids)
    new_cf = len(exported_panels) - new_ct
    diff_summary = {
        "winner_track": winner_name,
        "winner_thr": win_thr,
        "old_total": len(old_panels),
        "old_col_true": old_ct,
        "old_col_false": old_cf,
        "new_total": len(exported_panels),
        "new_col_true": new_ct,
        "new_col_false": new_cf,
        "min_per_frame": min(counts_per_frame),
        "max_per_frame": max(counts_per_frame),
        "empty_frames": empty_frames,
        "max_verts": max_verts_seen,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_eval_dir / "ir_test_export_summary.json").write_text(json.dumps(diff_summary, indent=2), encoding="utf-8")
    print(f"\n[Wave 5A Test IR Diff] {json.dumps(diff_summary)}", flush=True)

    qa_path = PROJECT_DIR / "visualizations/panel_pipeline/step_18_wave5_stage1_ir_qa/compare_6frames_ir.png"
    _render_compare_6frames(old_by_f, new_by_f, qa_path)
    _update_qa_hub()
    print(f"[Wave 5A QA] Rendered {qa_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
