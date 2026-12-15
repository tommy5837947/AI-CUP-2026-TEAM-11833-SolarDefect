"""Wave 5B Stage-1 EO OOF Benchmark, Winning Test EO Export, Crack Alignment Audit & Step 19 QA."""
from __future__ import annotations

import argparse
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
from .run_stage3_ir_gray_fix import sanitize_polygon
from .scoring import polygon_from_points
from .splits import build_manifest
from .stage1_mask_fusion import fuse_frame_polygons, predict_yolo_seg_2view_hflip

PROJECT_DIR = Path("/mnt/d/AI/AI cup/solar")
FOLDS = ("F0", "F1", "F2")
SCORE_THRS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def _iou_bbox(ga, ba, gb, bb) -> float:
    if ba[2] <= bb[0] or bb[2] <= ba[0] or ba[3] <= bb[1] or ba[3] <= ba[1]:
        return 0.0
    inter = ga.intersection(gb).area
    if inter <= 0.0:
        return 0.0
    union = ga.area + gb.area - inter
    return float(inter / union) if union > 0.0 else 0.0


def _load_frame_sizes(fids: list[str], img_dir: Path) -> dict[str, tuple[int, int]]:
    sizes: dict[str, tuple[int, int]] = {}
    for fid in fids:
        im = cv2.imread(str(img_dir / f"{fid}.jpg"), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(img_dir / f"{fid}.jpg")
        h, w = im.shape[:2]
        sizes[fid] = (w, h)
    return sizes


def _load_2view_preds(pred_tag: str, modality: str = "EO") -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    orig_all: dict[str, list[dict]] = {}
    hflip_all: dict[str, list[dict]] = {}
    for fold in FOLDS:
        d = PROJECT_DIR / "outputs/predictions/wave5_stage1" / pred_tag / fold / modality
        orig_all.update(json.loads((d / "preds_orig.json").read_text(encoding="utf-8")))
        hflip_all.update(json.loads((d / "preds_hflip.json").read_text(encoding="utf-8")))
    return orig_all, hflip_all


def _build_fused_oof_eo(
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
                "image_id": f"EO/{fid}",
                "frame_id": fid,
                "modality": "EO",
                "fold": fold,
                "label": "solar_panel",
                "points": det["points"],
                "score": float(det["score"]),
                "_geom": gm,
                "_bounds": gm.bounds,
            })
    return preds


def _evaluate_oof_preds_eo(
    preds: list[dict],
    gt_eo_mod: list[dict],
    gt_crack_by_frame: dict[str, list[dict]],
    fold_by_frame: dict[str, str],
    thrs: tuple[float, ...] = SCORE_THRS,
) -> dict:
    sweep = []
    for thr in thrs:
        kept = [p for p in preds if float(p["score"]) >= thr]
        pooled = score_tiou(gt_eo_mod, kept)["per_class"]["solar_panel"]
        sweep.append({
            "thr": float(thr),
            "tiou_module": float(pooled["f1"]),
            "precision": float(pooled["precision"]),
            "recall": float(pooled["recall"]),
            "pred_count": int(pooled["prediction_count"]),
        })
    best_pooled = max(sweep, key=lambda r: (r["tiou_module"], r["recall"]))

    nested_kept = []
    thr_by_fold = {}
    for val_fold in FOLDS:
        tr_folds = {f for f in FOLDS if f != val_fold}
        gt_tr = [g for g in gt_eo_mod if fold_by_frame[g["frame_id"]] in tr_folds]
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

    nested_pooled = score_tiou(gt_eo_mod, nested_kept)["per_class"]["solar_panel"]

    def _fold_and_defect(kept_list: list[dict]) -> tuple[dict, int, int]:
        kept_by_f: dict[str, list[dict]] = defaultdict(list)
        for p in kept_list:
            kept_by_f[p["frame_id"]].append(p)
        by_fold = {}
        tot_def = 0
        tot_hits = 0
        for fl in FOLDS:
            f_gt = [g for g in gt_eo_mod if fold_by_frame[g["frame_id"]] == fl]
            f_pr = [p for p in kept_list if p["fold"] == fl]
            f_res = score_tiou(f_gt, f_pr)["per_class"]["solar_panel"]
            d_tot = 0
            d_hit = 0
            for fid, d_list in gt_crack_by_frame.items():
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


def _render_compare_6frames_eo(
    old_by_f: dict[str, list[dict]],
    new_by_f: dict[str, list[dict]],
    out_path: Path,
) -> None:
    raw_dir = TMP_ROOT / "stage3_test_raw/EO"
    if not raw_dir.is_dir():
        raw_dir = PROJECT_DIR / "data/raw/9_30_test_set/test/EO/image"
    rows = []
    for fid in ("test_289", "test_346", "test_001", "test_352", "test_625", "test_230"):
        im = cv2.imread(str(raw_dir / f"{fid}.jpg"), cv2.IMREAD_COLOR)
        left = im.copy()
        right = im.copy()
        for d in old_by_f.get(fid, []):
            pts = np.round(np.asarray(d["points"], dtype=np.float32)).astype(np.int32)
            cv2.polylines(left, [pts], True, (255, 220, 0), 2, cv2.LINE_AA)
        for d in new_by_f.get(fid, []):
            pts = np.round(np.asarray(d["points"], dtype=np.float32)).astype(np.int32)
            cv2.polylines(right, [pts], True, (0, 255, 110), 2, cv2.LINE_AA)

        cv2.rectangle(left, (0, 0), (420, 34), (0, 0, 0), -1)
        cv2.putText(left, f"{fid} OLD 11s@1280 (n={len(old_by_f.get(fid, []))})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2, cv2.LINE_AA)
        cv2.rectangle(right, (0, 0), (450, 34), (0, 0, 0), -1)
        cv2.putText(right, f"{fid} Wave-5 EO Fused (n={len(new_by_f.get(fid, []))})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 120), 2, cv2.LINE_AA)
        rows.append(np.concatenate([cv2.resize(left, (640, 360)), cv2.resize(right, (640, 360))], axis=1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.concatenate(rows, axis=0))


def _update_qa_hub() -> None:
    hub_path = PROJECT_DIR / "visualizations/panel_pipeline/qa_hub.html"
    if not hub_path.is_file():
        return
    html = hub_path.read_text(encoding="utf-8")
    if "step_19_wave5_stage1_eo_qa" in html:
        return
    section = """  <section>
    <h2>Step 19 — Wave 5B Stage-1 EO 多模型高解析 2-View 像素遮罩融合 QA <span class="badge">Wave 5B EO</span></h2>
    <div class="grid">
      <div class="card">
        <div class="card-header">
          <span class="card-title">關鍵 6 圖框對比：舊版 yolo11s-seg@1280 (青) vs Wave 5B 融合多邊形 (綠)</span>
          <a class="btn" href="step_19_wave5_stage1_eo_qa/compare_6frames_eo.png" target="_blank">開原圖 ↗</a>
        </div>
        <img class="preview" src="step_19_wave5_stage1_eo_qa/compare_6frames_eo.png" alt="compare_6frames_eo" />
      </div>
    </div>
  </section>

"""
    anchor = "  <section>\n    <h2>Step "
    if anchor in html:
        html = html.replace(anchor, section + anchor, 1)
        hub_path.write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_eval_dir = PROJECT_DIR / "outputs/evaluations/wave5_stage1"
    out_eval_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_eval_dir / "eo_oof_summary.json"

    if args.test_only and summary_path.is_file():
        results = json.loads(summary_path.read_text(encoding="utf-8"))
        print(f"[Loaded saved OOF] {summary_path}", flush=True)
    else:
        with (PROJECT_DIR / "docs/train_groups.csv").open(newline="", encoding="utf-8-sig") as f:
            fold_by_frame = {row["frame_id"]: row["fold"] for row in build_manifest(csv.DictReader(f))}
        frame_ids = sorted(fold_by_frame.keys())
        frame_sizes = _load_frame_sizes(frame_ids, TMP_ROOT / "stage1_module_seg_folds/_raw_images/EO")

        gt_all = load_ground_truth(PROJECT_DIR / "data/raw/9_16_train_set/train")
        gt_eo_mod = []
        gt_crack_by_frame: dict[str, list[dict]] = defaultdict(list)
        for g in gt_all:
            if g["modality"] != "EO":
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
            gt_eo_mod.append(item)
            if g["label"] == "crack":
                gt_crack_by_frame[g["frame_id"]].append(item)

        base_11s_preds = []
        for fl in FOLDS:
            raw = json.loads((PROJECT_DIR / f"outputs/predictions/stage1_module_seg/yolo11s-seg/{fl}/EO/predictions.json").read_text(encoding="utf-8"))
            for r in raw:
                gm = polygon_from_points(r["points"])
                if gm is None:
                    continue
                base_11s_preds.append({**r, "fold": fl, "_geom": gm, "_bounds": gm.bounds})

        p11m_1280_o, p11m_1280_h = _load_2view_preds("yolo11m-seg_1280", "EO")
        p11m_1536_o, p11m_1536_h = _load_2view_preds("yolo11m-seg_1536", "EO")
        p11s_o, p11s_h = _load_2view_preds("yolo11s-seg", "EO")
        p26s_o, p26s_h = _load_2view_preds("yolo26s-seg", "EO")

        results = {}
        results["baseline_11s_orig"] = _evaluate_oof_preds_eo(base_11s_preds, gt_eo_mod, gt_crack_by_frame, fold_by_frame, thrs=(0.50, 0.60, 0.70, 0.75))
        print(
            f"[Sanity] baseline_11s_orig pooled={results['baseline_11s_orig']['pooled_calibrated']['tiou_module']:.4f} "
            f"(def={results['baseline_11s_orig']['pooled_calibrated']['defect_hits_iou50']}/352)",
            flush=True,
        )

        configs = {
            "11m_1280_orig": [(1.0, p11m_1280_o)],
            "11m_1280_2view": [(1.0, p11m_1280_o), (1.0, p11m_1280_h)],
            "11m_1536_orig": [(1.0, p11m_1536_o)],
            "11m_1536_2view": [(1.0, p11m_1536_o), (1.0, p11m_1536_h)],
            "11m_ms_4view": [(1.0, p11m_1536_o), (1.0, p11m_1536_h), (1.0, p11m_1280_o), (1.0, p11m_1280_h)],
            "ens_3arch_ms_6view": [
                (1.6, p11m_1536_o), (1.6, p11m_1536_h),
                (1.0, p11s_o), (1.0, p11s_h),
                (1.0, p26s_o), (1.0, p26s_h),
            ],
            "ens_3arch_ms_8view": [
                (1.5, p11m_1536_o), (1.5, p11m_1536_h),
                (1.5, p11m_1280_o), (1.5, p11m_1280_h),
                (1.0, p11s_o), (1.0, p11s_h),
                (1.0, p26s_o), (1.0, p26s_h),
            ],
            "ens_11m_26s_4view": [
                (2.0, p11m_1536_o), (2.0, p11m_1536_h),
                (1.0, p26s_o), (1.0, p26s_h),
            ],
        }

        for name, src_spec in configs.items():
            fused_oof = _build_fused_oof_eo(frame_ids, frame_sizes, fold_by_frame, src_spec, min_score_thr=0.25)
            results[name] = _evaluate_oof_preds_eo(fused_oof, gt_eo_mod, gt_crack_by_frame, fold_by_frame)

        summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Wave 5B Stage-1 EO Strict OOF TIoU_module Benchmark (29,904 GT, 352 cracks) ===", flush=True)
    for name, res in results.items():
        ne = res["nested_oof"]
        po = res["pooled_calibrated"]
        bf = ne["by_fold"]
        print(
            f"  {name:24s} | Nested={ne['tiou_module']:.4f} (P={ne['precision']:.4f} R={ne['recall']:.4f} n={ne['pred_count']:5d} def={ne['defect_hits_iou50']}/352) "
            f"[F0={bf['F0']['tiou_module']:.4f} F1={bf['F1']['tiou_module']:.4f} F2={bf['F2']['tiou_module']:.4f}] | "
            f"Pooled={po['tiou_module']:.4f}@{po['thr']:.2f} (def={po['defect_hits_iou50']}/352)",
            flush=True,
        )

    cand_names = [
        "11m_1280_2view",
        "11m_1536_2view",
        "11m_ms_4view",
        "ens_3arch_ms_6view",
        "ens_3arch_ms_8view",
        "ens_11m_26s_4view",
    ]
    winner_name = max(cand_names, key=lambda k: (results[k]["nested_oof"]["tiou_module"], results[k]["nested_oof"]["defect_hits_iou50"]))
    win_nested_tiou = float(results[winner_name]["nested_oof"]["tiou_module"])
    win_hits = int(results[winner_name]["nested_oof"]["defect_hits_iou50"])

    if win_nested_tiou <= 0.8532 or win_hits < 351:
        print(
            f"[HOLD Test EO Export] Winner {winner_name} Nested TIoU={win_nested_tiou:.4f} (<=0.8532) or def={win_hits} (<351). "
            "Skipping Test EO export per guard.",
            flush=True,
        )
        return 0

    win_thr = float(results[winner_name]["pooled_calibrated"]["thr"])
    print(f"\n[WINNING EO STAGE-1] {winner_name}: Nested={win_nested_tiou:.4f}, Pooled={results[winner_name]['pooled_calibrated']['tiou_module']:.4f}@{win_thr:.2f}, def={win_hits}/352", flush=True)

    test_eo_dir = TMP_ROOT / "stage3_test_raw/EO"
    if not test_eo_dir.is_dir():
        test_eo_dir = PROJECT_DIR / "data/raw/9_30_test_set/test/EO/image"
    test_fids = sorted(p.stem for p in test_eo_dir.glob("*.jpg"))
    assert len(test_fids) == 696
    test_sizes = _load_frame_sizes(test_fids, test_eo_dir)

    w5_train = PROJECT_DIR / "outputs/training/wave5_stage1"
    s1_train = PROJECT_DIR / "outputs/training/stage1_module_seg"
    spec_map = {
        "11m_1280_2view": [("yolo11m-seg_1280", 1.0, 1280, w5_train / "yolo11m-seg/full/EO/weights/best.pt")],
        "11m_1536_2view": [("yolo11m-seg_1536", 1.0, 1536, w5_train / "yolo11m-seg/full/EO/weights/best.pt")],
        "11m_ms_4view": [
            ("yolo11m-seg_1536", 1.0, 1536, w5_train / "yolo11m-seg/full/EO/weights/best.pt"),
            ("yolo11m-seg_1280", 1.0, 1280, w5_train / "yolo11m-seg/full/EO/weights/best.pt"),
        ],
        "ens_3arch_ms_6view": [
            ("yolo11m-seg_1536", 1.6, 1536, w5_train / "yolo11m-seg/full/EO/weights/best.pt"),
            ("yolo11s-seg", 1.0, 1280, s1_train / "yolo11s-seg/full/EO/weights/best.pt"),
            ("yolo26s-seg", 1.0, 1280, s1_train / "yolo26s-seg/full/EO/weights/best.pt"),
        ],
        "ens_3arch_ms_8view": [
            ("yolo11m-seg_1536", 1.5, 1536, w5_train / "yolo11m-seg/full/EO/weights/best.pt"),
            ("yolo11m-seg_1280", 1.5, 1280, w5_train / "yolo11m-seg/full/EO/weights/best.pt"),
            ("yolo11s-seg", 1.0, 1280, s1_train / "yolo11s-seg/full/EO/weights/best.pt"),
            ("yolo26s-seg", 1.0, 1280, s1_train / "yolo26s-seg/full/EO/weights/best.pt"),
        ],
        "ens_11m_26s_4view": [
            ("yolo11m-seg_1536", 2.0, 1536, w5_train / "yolo11m-seg/full/EO/weights/best.pt"),
            ("yolo26s-seg", 1.0, 1280, s1_train / "yolo26s-seg/full/EO/weights/best.pt"),
        ],
    }

    test_weighted_sources: list[tuple[float, dict[str, list[dict]]]] = []
    for pred_tag, wt, imgsz, ckpt in spec_map[winner_name]:
        pred_dir = PROJECT_DIR / "outputs/predictions/wave5_stage1" / pred_tag / "test/EO"
        po_path = pred_dir / "preds_orig.json"
        ph_path = pred_dir / "preds_hflip.json"
        if po_path.is_file() and ph_path.is_file():
            po = json.loads(po_path.read_text(encoding="utf-8"))
            ph = json.loads(ph_path.read_text(encoding="utf-8"))
        else:
            po, ph = predict_yolo_seg_2view_hflip(
                ckpt,
                test_eo_dir,
                "EO",
                imgsz,
                conf=0.15,
                iou=0.70,
                max_det=500,
                max_vertices=100,
                batch=4,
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
                "image_id": f"EO/{fid}",
                "frame_id": fid,
                "modality": "EO",
                "fold": "test",
                "panel_idx": idx,
                "panel_token": f"{fid}_P{idx:03d}",
                "label": "solar_panel",
                "points": pts,
                "score": round(float(det["score"]), 6),
                "_geom": gm,
                "_bounds": gm.bounds,
            }
            exported_panels.append(rec)
            new_by_f[fid].append(rec)

    counts_per_frame = [len(new_by_f[fid]) for fid in test_fids]
    empty_frames = sum(1 for c in counts_per_frame if c == 0)
    assert empty_frames == 0, f"Found {empty_frames} empty Test EO frames!"
    assert max(counts_per_frame) <= 500
    assert max_verts_seen <= 100

    clean_export = [{k: v for k, v in rec.items() if not k.startswith("_")} for rec in exported_panels]
    out_json = PROJECT_DIR / "outputs/predictions/wave5_stage1/stage1_eo_test_panels_w5.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(clean_export, ensure_ascii=False), encoding="utf-8")

    # Diff vs old Test EO & Crucial 46 v7 EO Crack Alignment Audit
    old_panels = json.loads((PROJECT_DIR / "outputs/predictions/stage3_full/stage1_eo_test_panels.json").read_text(encoding="utf-8"))
    old_by_tok = {p["panel_token"]: p for p in old_panels}
    old_by_f: dict[str, list[dict]] = defaultdict(list)
    for p in old_panels:
        old_by_f[p["frame_id"]].append(p)

    v7_rows = list(csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_full_fixed/eo_test_scores.csv").open(encoding="utf-8-sig")))
    v7_cracks = [r for r in v7_rows if float(r["score_eo"]) >= 0.50]
    assert len(v7_cracks) == 46

    crack_ious = []
    unmatched = []
    for r in sorted(v7_cracks, key=lambda x: float(x["score_eo"]), reverse=True):
        tok = r["panel_token"]
        fid = r["frame_id"]
        og = polygon_from_points(old_by_tok[tok]["points"])
        ob = og.bounds
        best_iou = 0.0
        best_new_tok = None
        for np_rec in new_by_f[fid]:
            iou = _iou_bbox(og, ob, np_rec["_geom"], np_rec["_bounds"])
            if iou > best_iou:
                best_iou = iou
                best_new_tok = np_rec["panel_token"]
        crack_ious.append(best_iou)
        if best_iou < 0.50:
            unmatched.append((tok, best_new_tok, round(best_iou, 4)))

    crack_ious_arr = np.asarray(crack_ious, dtype=np.float64)
    crack_audit = {
        "n_v7_cracks": len(v7_cracks),
        "matched_iou80": int((crack_ious_arr >= 0.80).sum()),
        "matched_iou50": int((crack_ious_arr >= 0.50).sum()),
        "min_iou": round(float(crack_ious_arr.min()), 4),
        "median_iou": round(float(np.median(crack_ious_arr)), 4),
        "unmatched_lt50": unmatched,
    }
    diff_summary = {
        "winner_track": winner_name,
        "winner_thr": win_thr,
        "old_total": len(old_panels),
        "new_total": len(clean_export),
        "min_per_frame": min(counts_per_frame),
        "max_per_frame": max(counts_per_frame),
        "empty_frames": empty_frames,
        "max_verts": max_verts_seen,
        "crack_audit": crack_audit,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_eval_dir / "eo_test_export_summary.json").write_text(json.dumps(diff_summary, indent=2), encoding="utf-8")
    print(f"\n[Wave 5B Test EO Diff] {json.dumps(diff_summary)}", flush=True)

    qa_path = PROJECT_DIR / "visualizations/panel_pipeline/step_19_wave5_stage1_eo_qa/compare_6frames_eo.png"
    _render_compare_6frames_eo(old_by_f, new_by_f, qa_path)
    _update_qa_hub()
    print(f"[Wave 5B QA] Rendered {qa_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
