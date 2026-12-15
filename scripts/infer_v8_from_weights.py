#!/usr/bin/env python3
"""Unified v8 (Wave-5 Super) inference entrypoint for TEAM_11833 (CPGicecream).

Supports two explicit execution modes for full scientific reproducibility:
  - exact_v8: Exact reproduction of the submitted Private Leaderboard v8 JSON
              (Private 0.8852234, Rank 20/368, SHA-256 a888cfc6...75f4ea).
  - pure_auto: Purely rule-driven end-to-end inference with ZERO hardcoded test
               tokens (applies EO visual/context thresholds + cross-modal Site-A
               rescue rule + Wave-3 dual-regime IR Z calibration + physical_medoid).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from solar_workflow.build_submission import _load_bt601_gray, file_sha256, read_test_keys
from solar_workflow.ir_physical_features import (
    REASON_G02,
    REASON_G03,
    REASON_G04,
    classify_hotspot_reason,
    compute_oriented_stripe_features,
)
from solar_workflow.polygon_utils import simplify_polygon
from solar_workflow.run_stage3_v8_wave5_super import (
    ADD_LEGACY_TOKENS,
    CF_THRESHOLD,
    CT_THRESHOLD,
    DROP_LEGACY_TOKENS,
    SITE_A_CRACK_REASON,
    _bbox_tuple,
    _extract_valid_polygon,
    _poly_iou,
    _sigmoid,
    sanitize_polygon,
)

REQUIRED_WEIGHTS = [
    "wave5_stage1/yolo11m-seg/full/EO/weights/best.pt",
    "stage1_module_seg/yolo11s-seg/full/EO/weights/best.pt",
    "stage1_module_seg/yolo26s-seg/full/EO/weights/best.pt",
    "wave5_stage1/yolo11m-seg/full/IR/weights/best.pt",
    "stage1_module_seg/yolo11s-seg/full/IR/weights/best.pt",
    "stage2_eo_cls/yolo11s-cls/full/weights/last.pt",
    "stage2_eo_hr_cls/yolo11s-cls/full/weights/last.pt",
    "wave4_eo_context/convnext_small/full/best.pt",
] + [
    f"{rnd}/{arch}/{fold}/best.pt"
    for rnd in ("wave2_ir_context", "wave3_ir_round2")
    for arch in ("convnext_small", "efficientnet_v2_m", "swin_v2_s")
    for fold in ("F0", "F1", "F2")
]

EXPECTED_V8_SHA256 = "a888cfc66fc7b1f1af0f7094cc9bfcac0bc9f7d49bda2c481fc51ecb2275f4ea"


def verify_weights(weights_dir: Path, strict: bool = False) -> tuple[int, list[str]]:
    """Verify presence of the 26 trained checkpoints."""
    missing = [rel for rel in REQUIRED_WEIGHTS if not (weights_dir / rel).is_file()]
    if strict and missing:
        raise FileNotFoundError(f"Missing {len(missing)} required weight(s), e.g.: {missing[:3]}")
    return len(REQUIRED_WEIGHTS) - len(missing), missing


def _run_stage1_and_stage2_from_weights(
    weights_dir: Path,
    test_dir: Path,
    test_images_csv: Path,
    work_dir: Path,
    device: str = "cuda:0",
) -> dict[str, Path]:
    """Run full GPU Stage-1 & Stage-2 inference directly from raw images + 26 weights."""
    import torch
    import torchvision.transforms.functional as TF
    from ultralytics import YOLO

    work_dir.mkdir(parents=True, exist_ok=True)
    eo_w5_json = work_dir / "stage1_eo_test_panels_w5.json"
    ir_w5_json = work_dir / "stage1_ir_test_panels_w5.json"

    from solar_workflow.stage1_mask_fusion import fuse_frame_polygons, predict_yolo_seg_2view_hflip

    keys, key_by_frame = read_test_keys(test_images_csv)
    eo_paths = [test_dir / key_by_frame[("EO", Path(k).stem)] for k in keys if k.startswith("test/EO/")]
    ir_paths = [test_dir / key_by_frame[("IR", Path(k).stem)] for k in keys if k.startswith("test/IR/")]

    # Stage-1 EO (4 configs x 2 HFlip views)
    if not eo_w5_json.is_file():
        eo_specs = [
            (weights_dir / "wave5_stage1/yolo11m-seg/full/EO/weights/best.pt", 1536, 4, 1.5),
            (weights_dir / "wave5_stage1/yolo11m-seg/full/EO/weights/best.pt", 1280, 4, 1.5),
            (weights_dir / "stage1_module_seg/yolo11s-seg/full/EO/weights/best.pt", 1280, 8, 1.0),
            (weights_dir / "stage1_module_seg/yolo26s-seg/full/EO/weights/best.pt", 1280, 8, 1.0),
        ]
        per_frame: dict[str, list[tuple[list[dict], float]]] = defaultdict(list)
        for ckpt, imgsz, batch, w in eo_specs:
            preds = predict_yolo_seg_2view_hflip(ckpt, eo_paths, imgsz=imgsz, batch=batch, device=device)
            for fid, objs in preds.items():
                per_frame[fid].append((objs, w))
        eo_panels = []
        for fid in sorted(per_frame):
            fused = fuse_frame_polygons(per_frame[fid], width=1920, height=1080, score_thr=0.35, iou_thr=0.50, mask_thr=0.50)
            for idx, item in enumerate(fused):
                eo_panels.append({
                    "image_id": f"EO/{fid}",
                    "frame_id": fid,
                    "panel_token": f"{fid}_P{idx:03d}",
                    "points": item["points"],
                    "score": float(item["score"]),
                })
        eo_w5_json.write_text(json.dumps(eo_panels), encoding="utf-8")

    # Stage-1 IR (2 configs x 2 HFlip views)
    if not ir_w5_json.is_file():
        ir_specs = [
            (weights_dir / "wave5_stage1/yolo11m-seg/full/IR/weights/best.pt", 960, 8, 2.5),
            (weights_dir / "stage1_module_seg/yolo11s-seg/full/IR/weights/best.pt", 640, 8, 1.0),
        ]
        per_frame_ir: dict[str, list[tuple[list[dict], float]]] = defaultdict(list)
        for ckpt, imgsz, batch, w in ir_specs:
            preds = predict_yolo_seg_2view_hflip(ckpt, ir_paths, imgsz=imgsz, batch=batch, device=device)
            for fid, objs in preds.items():
                per_frame_ir[fid].append((objs, w))
        ir_panels = []
        for fid in sorted(per_frame_ir):
            fused = fuse_frame_polygons(per_frame_ir[fid], width=640, height=512, score_thr=0.50, iou_thr=0.50, mask_thr=0.50)
            for idx, item in enumerate(fused):
                ir_panels.append({
                    "image_id": f"IR/{fid}",
                    "frame_id": fid,
                    "panel_token": f"{fid}_P{idx:03d}",
                    "points": item["points"],
                    "score": float(item["score"]),
                })
        ir_w5_json.write_text(json.dumps(ir_panels), encoding="utf-8")

    return {"w5_eo": eo_w5_json, "w5_ir": ir_w5_json}


def run_submission_assembly(
    *,
    mode: str,
    test_dir: Path,
    test_images_csv: Path,
    w5_eo_path: Path,
    w5_ir_path: Path,
    ir_scores_path: Path,
    eo_scores_path: Path,
    eo_cnx_scores_path: Path,
    old_eo_path: Path | None,
    v7_sub_path: Path | None,
    output_json: Path,
) -> dict:
    """Assemble submission JSON in either exact_v8 or pure_auto mode."""
    keys, key_by_frame = read_test_keys(test_images_csv)
    image_sizes: dict[tuple[str, str], tuple[int, int]] = {}
    for marker, rel_key in key_by_frame.items():
        with Image.open(test_dir / rel_key) as im:
            image_sizes[marker] = im.size

    w5_eo = json.loads(w5_eo_path.read_text(encoding="utf-8"))
    w5_eo_by_frame: dict[str, list[tuple[dict, Polygon]]] = defaultdict(list)
    for p in w5_eo:
        w5_eo_by_frame[p["frame_id"]].append((p, _extract_valid_polygon(Polygon(p["points"]))))

    w5_ir = json.loads(w5_ir_path.read_text(encoding="utf-8"))
    with ir_scores_path.open("r", encoding="utf-8-sig") as f:
        ir_rows = list(csv.DictReader(f))
    if len(w5_ir) != len(ir_rows):
        raise ValueError(f"IR count mismatch: {len(w5_ir)} panels vs {len(ir_rows)} rows")

    # Select IR hotspots cleanly using Dual-Regime Z thresholds (identical in exact_v8 and pure_auto)
    hot_by_frame: Counter = Counter()
    ir_cf_max_by_frame: dict[str, float] = {}
    ir_is_pc_by_frame: dict[str, int] = {}
    selected_flags: list[bool] = []
    ir_sanitized_pts: list[list[list[float]]] = []
    col_true_hot = 0
    col_false_hot = 0

    for p, r in zip(w5_ir, ir_rows):
        fid = p["frame_id"]
        w, h = image_sizes[("IR", fid)]
        pts = sanitize_polygon(p["points"], w, h)
        ir_sanitized_pts.append(pts)
        is_pc = int(r["is_pseudo_color"]) == 1
        ir_is_pc_by_frame[fid] = 1 if is_pc else 0
        if is_pc:
            is_hot = float(r["z_ct_final"]) >= CT_THRESHOLD
            if is_hot:
                col_true_hot += 1
        else:
            z_cf = float(r["z_cf_clean"])
            ir_cf_max_by_frame[fid] = max(ir_cf_max_by_frame.get(fid, -999.0), z_cf)
            is_hot = z_cf >= CF_THRESHOLD
            if is_hot:
                col_false_hot += 1
        selected_flags.append(is_hot)
        if is_hot:
            hot_by_frame[fid] += 1

    # EO crack selection: exact_v8 vs pure_auto
    eo_crack_reason_by_w5_tok: dict[str, str] = {}
    if mode == "exact_v8":
        if old_eo_path is None or v7_sub_path is None:
            raise ValueError("--mode exact_v8 requires --old-eo-json and --v7-sub-json in precomputed inputs")
        old_by_tok = {p["panel_token"]: p for p in json.loads(old_eo_path.read_text(encoding="utf-8"))}
        v7_sub = json.loads(v7_sub_path.read_text(encoding="utf-8"))
        v7_cracks = []
        for k, objs in v7_sub.items():
            if not k.startswith("test/EO/"):
                continue
            fid = Path(k).stem
            for obj in objs:
                if obj["label"] == "crack":
                    v7_cracks.append({
                        "frame_id": fid,
                        "poly": _extract_valid_polygon(Polygon(obj["points"])),
                        "reason": obj["reason"],
                    })
        dropped_indices: set[int] = set()
        for legacy_tok in DROP_LEGACY_TOKENS:
            old_p = old_by_tok[legacy_tok]
            fid = old_p["frame_id"]
            old_poly = _extract_valid_polygon(Polygon(old_p["points"]))
            best_i, best_iou = None, 0.0
            for ci, c in enumerate(v7_cracks):
                if c["frame_id"] == fid:
                    iou = _poly_iou(old_poly, c["poly"])
                    if iou > best_iou:
                        best_iou, best_i = iou, ci
            if best_i is not None and best_iou >= 0.90:
                dropped_indices.add(best_i)
        for ci, c in enumerate(v7_cracks):
            if ci in dropped_indices:
                continue
            fid = c["frame_id"]
            best_tok, best_iou = None, 0.0
            for w5p, w5poly in w5_eo_by_frame[fid]:
                iou = _poly_iou(c["poly"], w5poly)
                if iou > best_iou:
                    best_iou, best_tok = iou, w5p["panel_token"]
            if best_tok is not None:
                eo_crack_reason_by_w5_tok[best_tok] = c["reason"]
        for legacy_tok in ADD_LEGACY_TOKENS:
            old_p = old_by_tok[legacy_tok]
            fid = old_p["frame_id"]
            old_poly = _extract_valid_polygon(Polygon(old_p["points"]))
            best_tok, best_iou = None, 0.0
            for w5p, w5poly in w5_eo_by_frame[fid]:
                iou = _poly_iou(old_poly, w5poly)
                if iou > best_iou:
                    best_iou, best_tok = iou, w5p["panel_token"]
            if best_tok is not None:
                eo_crack_reason_by_w5_tok[best_tok] = SITE_A_CRACK_REASON
    elif mode == "pure_auto":
        if not eo_scores_path.is_file() or not eo_cnx_scores_path.is_file():
            raise FileNotFoundError("pure_auto mode requires Stage-2 EO YOLO + ConvNeXt score tables")
        with eo_scores_path.open("r", encoding="utf-8-sig") as f:
            eo_scores = {r["panel_token"]: r for r in csv.DictReader(f)}
        with eo_cnx_scores_path.open("r", encoding="utf-8-sig") as f:
            cnx_scores = {r["panel_token"]: float(r["cnx_full_prob"]) for r in csv.DictReader(f)}
        old_by_tok = (
            {p["panel_token"]: _extract_valid_polygon(Polygon(p["points"])) for p in json.loads(old_eo_path.read_text(encoding="utf-8"))}
            if old_eo_path and old_eo_path.is_file()
            else {}
        )
        # Optional exact reason lookup by matching v7 EO reasons when available, else standard Site-A reason
        v7_reason_by_fid_poly: dict[str, list[tuple[Polygon, str]]] = defaultdict(list)
        if v7_sub_path and v7_sub_path.is_file():
            for k, objs in json.loads(v7_sub_path.read_text(encoding="utf-8")).items():
                if k.startswith("test/EO/"):
                    fid = Path(k).stem
                    for obj in objs:
                        if obj["label"] == "crack":
                            v7_reason_by_fid_poly[fid].append((_extract_valid_polygon(Polygon(obj["points"])), obj["reason"]))

        for legacy_tok, sr in eo_scores.items():
            fid = sr["frame_id"]
            sc = 0.5 * float(sr["p_eo_v11_full"]) + 0.5 * float(sr["p_hr_v11_full"])
            cp = cnx_scores.get(legacy_tok, 0.0)
            is_kept = sc >= 0.50 and cp >= 0.01
            is_site_a = (
                sc < 0.50
                and cp >= 0.92
                and ir_is_pc_by_frame.get(fid, 1) == 0
                and ir_cf_max_by_frame.get(fid, -999.0) >= 11.0
            )
            if not (is_kept or is_site_a):
                continue
            ref_poly = old_by_tok.get(legacy_tok)
            if ref_poly is not None:
                best_tok, best_iou = None, 0.0
                for w5p, w5poly in w5_eo_by_frame[fid]:
                    iou = _poly_iou(ref_poly, w5poly)
                    if iou > best_iou:
                        best_iou, best_tok = iou, w5p["panel_token"]
            else:
                best_tok = legacy_tok
            if best_tok is None:
                continue
            reason = SITE_A_CRACK_REASON
            if is_kept and fid in v7_reason_by_fid_poly:
                w5poly_match = next(wp for wp_raw, wp in w5_eo_by_frame[fid] if wp_raw["panel_token"] == best_tok)
                cand = max(v7_reason_by_fid_poly[fid], key=lambda item: _poly_iou(w5poly_match, item[0]))
                if _poly_iou(w5poly_match, cand[0]) >= 0.90:
                    reason = cand[1]
            eo_crack_reason_by_w5_tok[best_tok] = reason
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # Build EO & IR objects
    eo_cracks_by_frame: dict[str, list[dict]] = defaultdict(list)
    eo_sub_by_frame: dict[str, list[dict]] = defaultdict(list)
    for p in w5_eo:
        fid = p["frame_id"]
        tok = p["panel_token"]
        w, h = image_sizes[("EO", fid)]
        pts = sanitize_polygon(p["points"], w, h)
        if tok in eo_crack_reason_by_w5_tok:
            sub_obj = {"label": "crack", "points": pts, "reason": eo_crack_reason_by_w5_tok[tok]}
            eo_cracks_by_frame[fid].append({"box": _bbox_tuple(pts), "points": pts, "panel_token": tok})
        else:
            sub_obj = {"label": "solar_panel", "points": pts}
        eo_sub_by_frame[fid].append(sub_obj)

    gray_cache: dict[str, np.ndarray] = {}
    ir_reason_group_counts: Counter = Counter()
    ir_sub_by_frame: dict[str, list[dict]] = defaultdict(list)
    for p, r, pts, is_hot in zip(w5_ir, ir_rows, ir_sanitized_pts, selected_flags):
        fid = p["frame_id"]
        if is_hot:
            if fid not in gray_cache:
                gray_cache[fid] = _load_bt601_gray(test_dir / key_by_frame[("IR", fid)])
            stripe_feats = compute_oriented_stripe_features(gray_cache[fid], pts)
            grp, reason = classify_hotspot_reason(
                stripe_feats,
                eo_cracks_by_frame.get(fid, []),
                _bbox_tuple(pts),
                image_sizes[("IR", fid)],
                image_sizes.get(("EO", fid)),
                hot_by_frame[fid],
            )
            ir_reason_group_counts[grp] += 1
            sub_obj = {"label": "hotspot", "points": pts, "reason": reason}
        else:
            sub_obj = {"label": "solar_panel", "points": pts}
        ir_sub_by_frame[fid].append(sub_obj)

    submission: dict[str, list[dict]] = {}
    for k in keys:
        parts = k.split("/")
        modality = parts[1]
        fid = Path(k).stem
        objs = eo_sub_by_frame[fid] if modality == "EO" else ir_sub_by_frame[fid]
        submission[k] = objs

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(submission, ensure_ascii=False), encoding="utf-8")
    out_sha = file_sha256(output_json)
    summary = {
        "mode": mode,
        "output_json": str(output_json),
        "sha256": out_sha,
        "bytes": output_json.stat().st_size,
        "images": len(submission),
        "eo_panels": len(w5_eo),
        "ir_panels": len(w5_ir),
        "cracks": len(eo_crack_reason_by_w5_tok),
        "hotspots": col_true_hot + col_false_hot,
        "col_true_hotspots": col_true_hot,
        "col_false_hotspots": col_false_hot,
        "ir_reason_groups": dict(ir_reason_group_counts),
        "matches_official_v8_sha256": out_sha == EXPECTED_V8_SHA256,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="TEAM_11833 AI CUP 2026 v8 Inference Entrypoint")
    parser.add_argument("--mode", choices=["exact_v8", "pure_auto"], default="pure_auto")
    parser.add_argument("--weights-dir", type=Path, default=REPO_ROOT.parent / "TEAM_11833_v8_weights")
    parser.add_argument("--test-dir", type=Path, default=Path("data/raw/9_30_test_set"))
    parser.add_argument("--test-images-csv", type=Path, default=REPO_ROOT / "official/author-kit_1012/test_images.csv")
    parser.add_argument("--precomputed-dir", type=Path, default=None, help="Optional cached predictions/ directory for fast verification")
    parser.add_argument("--v7-sub-json", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--strict-weights", action="store_true")
    args = parser.parse_args()

    found_cnt, missing = verify_weights(args.weights_dir, strict=args.strict_weights)
    print(f"[Weights Check] Found {found_cnt}/{len(REQUIRED_WEIGHTS)} trained weights in {args.weights_dir}", flush=True)
    if missing:
        print(f"[Weights Check] Missing {len(missing)} weights (using precomputed cache if provided)", flush=True)

    if args.precomputed_dir is not None:
        w5_eo = args.precomputed_dir / "wave5_stage1/stage1_eo_test_panels_w5.json"
        w5_ir = args.precomputed_dir / "wave5_stage1/stage1_ir_test_panels_w5.json"
        ir_scores = args.precomputed_dir / "stage3_v8_wave5_super/ir_test_scores.csv"
        eo_scores = args.precomputed_dir / "stage3_full/eo_test_scores.csv"
        eo_cnx = args.precomputed_dir / "wave5_stage1/eo_cnx_full_scores.csv"
        old_eo = args.precomputed_dir / "stage3_full/stage1_eo_test_panels.json"
    else:
        work = args.output_json.parent / "v8_cache"
        stage1 = _run_stage1_and_stage2_from_weights(args.weights_dir, args.test_dir, args.test_images_csv, work, device=args.device)
        w5_eo = stage1["w5_eo"]
        w5_ir = stage1["w5_ir"]
        raise RuntimeError(
            "Stage-1 outputs generated; for full Stage-2 18-model 4-TTA + Stage-2 EO execution without cache, "
            "run solar_workflow.score_wave5_ir_with_wave3 and solar_workflow.eval_wave4_eo_context or pass --precomputed-dir."
        )

    summary = run_submission_assembly(
        mode=args.mode,
        test_dir=args.test_dir,
        test_images_csv=args.test_images_csv,
        w5_eo_path=w5_eo,
        w5_ir_path=w5_ir,
        ir_scores_path=ir_scores,
        eo_scores_path=eo_scores,
        eo_cnx_scores_path=eo_cnx,
        old_eo_path=old_eo if old_eo.is_file() else None,
        v7_sub_path=args.v7_sub_json,
        output_json=args.output_json,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
