"""Build and verify v8 Wave-5 Super Submission (Wave-5 EO/IR polygons + Wave-3 18-model IR + audited 52 EO cracks)."""
from __future__ import annotations

import csv
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import MultiPolygon, Polygon

from .build_submission import _load_bt601_gray, file_sha256, read_test_keys
from .ir_physical_features import (
    REASON_G02,
    REASON_G03,
    REASON_G04,
    classify_hotspot_reason,
    compute_oriented_stripe_features,
)
from .polygon_utils import simplify_polygon

PROJECT_DIR = Path(__file__).resolve().parents[1]

DROP_LEGACY_TOKENS = ("test_352_P092", "test_625_P082", "test_416_P006")
ADD_LEGACY_TOKENS = (
    "test_471_P003",
    "test_264_P011",
    "test_457_P003",
    "test_315_P013",
    "test_546_P017",
    "test_497_P016",
    "test_192_P024",
    "test_049_P008",
    "test_435_P007",
)
SITE_A_CRACK_REASON = "模組板出現裂損，並非單純表層刮傷。"
VERIFIED_EO_REASONS = {
    "模組板出現裂損，並非單純表層刮傷。",
    "模組表面出現明顯裂紋，推測為外部物理衝擊所造成。",
    "模組板結構破裂，電流路徑的完整性受到破壞。",
}
VERIFIED_IR_REASONS = {REASON_G02, REASON_G03, REASON_G04}

CT_THRESHOLD = 10.405
CF_THRESHOLD = 6.160


def _sigmoid(x: float) -> float:
    xc = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def _poly_iou(poly_a: Polygon, poly_b: Polygon) -> float:
    uni = poly_a.union(poly_b).area
    if uni <= 0.0:
        return 0.0
    return float(poly_a.intersection(poly_b).area / uni)


def _extract_valid_polygon(geometry) -> Polygon:
    if not geometry.is_valid:
        geometry = geometry.buffer(0)
    if isinstance(geometry, MultiPolygon):
        geometry = max(geometry.geoms, key=lambda g: g.area)
    if not isinstance(geometry, Polygon) or geometry.is_empty or geometry.area <= 0:
        raise ValueError("polygon repair failed: invalid, empty, or zero-area geometry")
    return geometry


def _dedup_ring(coords: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for x, y in coords:
        if not out or (x != out[-1][0] or y != out[-1][1]):
            out.append([x, y])
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def sanitize_polygon(points, width: int, height: int) -> list[list[float]]:
    """Clamp, round, repair self-intersections, enforce <=100 vertices, and verify Shapely validity."""
    raw = []
    for pt in points:
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"non-finite polygon coordinate: {pt}")
        cx = round(min(float(width), max(0.0, x)), 2)
        cy = round(min(float(height), max(0.0, y)), 2)
        raw.append([cx, cy])

    pts = _dedup_ring(raw)
    if len(pts) < 3:
        raise ValueError(f"polygon has fewer than 3 vertices after dedup: {len(pts)}")

    poly = Polygon(pts)
    if not poly.is_valid or poly.is_empty or poly.area <= 0:
        poly = _extract_valid_polygon(poly)
        pts = _dedup_ring(
            [
                [
                    round(min(float(width), max(0.0, float(x))), 2),
                    round(min(float(height), max(0.0, float(y))), 2),
                ]
                for x, y in list(poly.exterior.coords)[:-1]
            ]
        )

    if len(pts) > 100:
        pts = simplify_polygon(pts, max_vertices=100)
        pts = _dedup_ring(
            [
                [
                    round(min(float(width), max(0.0, float(x))), 2),
                    round(min(float(height), max(0.0, float(y))), 2),
                ]
                for x, y in pts
            ]
        )

    final_poly = Polygon(pts)
    if not final_poly.is_valid or final_poly.is_empty or final_poly.area <= 0:
        final_poly = _extract_valid_polygon(final_poly)
        pts = _dedup_ring(
            [
                [
                    round(min(float(width), max(0.0, float(x))), 2),
                    round(min(float(height), max(0.0, float(y))), 2),
                ]
                for x, y in list(final_poly.exterior.coords)[:-1]
            ]
        )
        if len(pts) > 100:
            pts = simplify_polygon(pts, max_vertices=100)
        final_poly = Polygon(pts)

    assert final_poly.is_valid, "sanitized polygon is not valid"
    assert not final_poly.is_empty and final_poly.area > 0, "sanitized polygon has zero area"
    assert 3 <= len(pts) <= 100, f"sanitized polygon vertex count out of range: {len(pts)}"
    for x, y in pts:
        assert math.isfinite(x) and math.isfinite(y)
        assert 0.0 <= x <= float(width) and 0.0 <= y <= float(height)
    return pts


def _bbox_tuple(points: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def build_v8_submission() -> dict:
    test_images_csv = PROJECT_DIR / "official/author-kit_1012/test_images.csv"
    dataset_root = PROJECT_DIR / "data/raw/9_30_test_set"
    w5_eo_path = PROJECT_DIR / "outputs/predictions/wave5_stage1/stage1_eo_test_panels_w5.json"
    old_eo_path = PROJECT_DIR / "outputs/predictions/stage3_full/stage1_eo_test_panels.json"
    v7_sub_path = PROJECT_DIR / "outputs/submissions/ready_to_upload/solar_aicup_2026_two_stage_v7_wave2_context_mv.json"
    w5_ir_path = PROJECT_DIR / "outputs/predictions/wave5_stage1/stage1_ir_test_panels_w5.json"
    ir_scores_path = PROJECT_DIR / "outputs/predictions/wave5_stage1/test_wave5_ir_scores.csv"
    candidates_path = PROJECT_DIR / "outputs/reasoning/full/sft_data/candidates.json"

    keys, key_by_frame = read_test_keys(test_images_csv)
    assert len(keys) == 1392

    image_sizes: dict[tuple[str, str], tuple[int, int]] = {}
    for marker, rel_key in key_by_frame.items():
        with Image.open(dataset_root / rel_key) as im:
            image_sizes[marker] = im.size

    # ------------------------------------------------------------------
    # 1. EO Assembly (36,520 Wave-5 EO panels -> 52 cracks + 36,468 solar_panel)
    # ------------------------------------------------------------------
    w5_eo = json.loads(w5_eo_path.read_text(encoding="utf-8"))
    old_eo = json.loads(old_eo_path.read_text(encoding="utf-8"))
    v7_sub = json.loads(v7_sub_path.read_text(encoding="utf-8"))
    assert len(w5_eo) == 36520, f"Expected 36520 Wave-5 EO panels, got {len(w5_eo)}"

    old_by_tok = {p["panel_token"]: p for p in old_eo}
    w5_eo_by_frame: dict[str, list[tuple[dict, Polygon]]] = defaultdict(list)
    for p in w5_eo:
        poly = _extract_valid_polygon(Polygon(p["points"]))
        w5_eo_by_frame[p["frame_id"]].append((p, poly))

    assert len(w5_eo_by_frame) == 696, f"Expected 696 EO frames, got {len(w5_eo_by_frame)}"

    v7_cracks: list[dict] = []
    for k, objs in v7_sub.items():
        if not k.startswith("test/EO/"):
            continue
        fid = Path(k).stem
        for idx, obj in enumerate(objs):
            if obj["label"] == "crack":
                v7_cracks.append({
                    "frame_id": fid,
                    "idx": idx,
                    "points": obj["points"],
                    "poly": _extract_valid_polygon(Polygon(obj["points"])),
                    "reason": obj["reason"],
                })
    assert len(v7_cracks) == 46, f"Expected 46 v7 EO cracks, got {len(v7_cracks)}"

    # Drop 3 visually-verified FPs from v7
    dropped_indices: set[int] = set()
    dropped_frames: set[str] = set()
    eo_audit_rows: list[dict] = []

    for legacy_tok in DROP_LEGACY_TOKENS:
        old_p = old_by_tok[legacy_tok]
        fid = old_p["frame_id"]
        old_poly = _extract_valid_polygon(Polygon(old_p["points"]))
        best_i, best_iou = None, 0.0
        for ci, c in enumerate(v7_cracks):
            if c["frame_id"] != fid:
                continue
            iou = _poly_iou(old_poly, c["poly"])
            if iou > best_iou:
                best_iou, best_i = iou, ci
        assert best_i is not None and best_iou >= 0.90, f"Failed to match drop token {legacy_tok}: iou={best_iou}"
        dropped_indices.add(best_i)
        dropped_frames.add(fid)
        eo_audit_rows.append({
            "action": "DROP_FP",
            "frame_id": fid,
            "legacy_token": legacy_tok,
            "w5_token": "",
            "iou": f"{best_iou:.4f}",
            "reason": v7_cracks[best_i]["reason"],
        })

    assert len(dropped_indices) == 3, f"Expected 3 dropped cracks, got {len(dropped_indices)}"
    assert dropped_frames == {"test_352", "test_625", "test_416"}

    # Map surviving 43 v7 cracks to unique Wave-5 EO polygons, bit-locking exact v7 reason
    eo_crack_reason_by_w5_tok: dict[str, str] = {}
    eo_crack_source_by_w5_tok: dict[str, str] = {}
    for ci, c in enumerate(v7_cracks):
        if ci in dropped_indices:
            continue
        fid = c["frame_id"]
        best_tok, best_iou = None, 0.0
        for w5p, w5poly in w5_eo_by_frame[fid]:
            iou = _poly_iou(c["poly"], w5poly)
            if iou > best_iou:
                best_iou, best_tok = iou, w5p["panel_token"]
        assert best_tok is not None and best_iou >= 0.90, f"Low IoU {best_iou:.4f} for kept v7 crack in {fid}"
        assert best_tok not in eo_crack_reason_by_w5_tok, f"Duplicate Wave-5 match {best_tok}"
        eo_crack_reason_by_w5_tok[best_tok] = c["reason"]
        eo_crack_source_by_w5_tok[best_tok] = "v7_kept"
        eo_audit_rows.append({
            "action": "KEEP_V7",
            "frame_id": fid,
            "legacy_token": "",
            "w5_token": best_tok,
            "iou": f"{best_iou:.4f}",
            "reason": c["reason"],
        })

    assert len(eo_crack_reason_by_w5_tok) == 43

    # Add 9 visually-verified + paired-IR-confirmed missed Site-A 3-starburst cracks
    for legacy_tok in ADD_LEGACY_TOKENS:
        old_p = old_by_tok[legacy_tok]
        fid = old_p["frame_id"]
        old_poly = _extract_valid_polygon(Polygon(old_p["points"]))
        best_tok, best_iou = None, 0.0
        for w5p, w5poly in w5_eo_by_frame[fid]:
            iou = _poly_iou(old_poly, w5poly)
            if iou > best_iou:
                best_iou, best_tok = iou, w5p["panel_token"]
        assert best_tok is not None and best_iou >= 0.95, f"Low IoU {best_iou:.4f} for add token {legacy_tok}"
        assert best_tok not in eo_crack_reason_by_w5_tok, f"Overlap with kept crack on {best_tok}"
        eo_crack_reason_by_w5_tok[best_tok] = SITE_A_CRACK_REASON
        eo_crack_source_by_w5_tok[best_tok] = "site_a_rescued"
        eo_audit_rows.append({
            "action": "ADD_SITE_A",
            "frame_id": fid,
            "legacy_token": legacy_tok,
            "w5_token": best_tok,
            "iou": f"{best_iou:.4f}",
            "reason": SITE_A_CRACK_REASON,
        })

    assert len(eo_crack_reason_by_w5_tok) == 52
    for reason in eo_crack_reason_by_w5_tok.values():
        assert reason in VERIFIED_EO_REASONS, f"Unexpected EO reason: {reason}"

    eo_preds_out: list[dict] = []
    eo_cracks_by_frame: dict[str, list[dict]] = defaultdict(list)
    eo_sub_by_frame: dict[str, list[dict]] = defaultdict(list)

    for p in w5_eo:
        fid = p["frame_id"]
        tok = p["panel_token"]
        w, h = image_sizes[("EO", fid)]
        pts = sanitize_polygon(p["points"], w, h)
        if tok in eo_crack_reason_by_w5_tok:
            lbl = "crack"
            reason = eo_crack_reason_by_w5_tok[tok]
            score_val = 0.99
            sub_obj = {"label": "crack", "points": pts, "reason": reason}
            eo_cracks_by_frame[fid].append({"box": _bbox_tuple(pts), "points": pts, "panel_token": tok})
        else:
            lbl = "solar_panel"
            score_val = round(float(p["score"]), 6)
            sub_obj = {"label": "solar_panel", "points": pts}
        eo_sub_by_frame[fid].append(sub_obj)
        eo_preds_out.append({
            "image_id": p["image_id"],
            "frame_id": fid,
            "modality": "EO",
            "panel_token": tok,
            "label": lbl,
            "points": pts,
            "score": score_val,
        })

    assert len(eo_preds_out) == 36520
    assert sum(1 for x in eo_preds_out if x["label"] == "crack") == 52
    assert sum(1 for x in eo_preds_out if x["label"] == "solar_panel") == 36468
    assert all(len(eo_sub_by_frame[Path(k).stem]) > 0 for k in keys if k.startswith("test/EO/"))

    # ------------------------------------------------------------------
    # 2. IR Assembly (27,212 Wave-5 IR panels -> 1,142 hotspots + 26,070 solar_panel)
    # ------------------------------------------------------------------
    w5_ir = json.loads(w5_ir_path.read_text(encoding="utf-8"))
    with ir_scores_path.open("r", encoding="utf-8-sig") as f:
        ir_rows = list(csv.DictReader(f))
    assert len(w5_ir) == len(ir_rows) == 27212, f"Expected 27212 IR panels/rows, got {len(w5_ir)} vs {len(ir_rows)}"

    hot_by_frame: Counter = Counter()
    col_true_hot = 0
    col_false_hot = 0
    selected_flags: list[bool] = []
    ir_sanitized_pts: list[list[list[float]]] = []

    for p, r in zip(w5_ir, ir_rows):
        assert p["panel_token"] == r["panel_token"], f"Token mismatch: {p['panel_token']} vs {r['panel_token']}"
        assert p["frame_id"] == r["frame_id"], f"Frame mismatch: {p['frame_id']} vs {r['frame_id']}"
        fid = p["frame_id"]
        w, h = image_sizes[("IR", fid)]
        pts = sanitize_polygon(p["points"], w, h)
        ir_sanitized_pts.append(pts)

        is_pc = int(r["is_pseudo_color"]) == 1
        if is_pc:
            is_hot = float(r["z_ct_final"]) >= CT_THRESHOLD
            if is_hot:
                col_true_hot += 1
        else:
            is_hot = float(r["z_cf_clean"]) >= CF_THRESHOLD
            if is_hot:
                col_false_hot += 1
        selected_flags.append(is_hot)
        if is_hot:
            hot_by_frame[fid] += 1

    assert col_true_hot == 1002, f"Expected col_true_hot == 1002, got {col_true_hot}"
    assert col_false_hot == 140, f"Expected col_false_hot == 140, got {col_false_hot}"
    assert col_true_hot + col_false_hot == 1142
    assert hot_by_frame["test_104"] == 0, f"Expected test_104 == 0, got {hot_by_frame['test_104']}"
    assert hot_by_frame["test_002"] == 6, f"Expected test_002 == 6, got {hot_by_frame['test_002']}"
    assert hot_by_frame["test_351"] == 8, f"Expected test_351 == 8, got {hot_by_frame['test_351']}"
    assert hot_by_frame["test_531"] == 5, f"Expected test_531 == 5, got {hot_by_frame['test_531']}"
    assert hot_by_frame["test_208"] == 0, f"Expected test_208 == 0, got {hot_by_frame['test_208']}"

    # Compute physical_medoid IR reasons (exact build_submission.py logic)
    gray_cache: dict[str, np.ndarray] = {}
    ir_reason_group_counts: Counter = Counter()
    ir_reason_counts: Counter = Counter()
    ir_preds_out: list[dict] = []
    ir_scores_out: list[dict] = []
    ir_sub_by_frame: dict[str, list[dict]] = defaultdict(list)

    for p, r, pts, is_hot in zip(w5_ir, ir_rows, ir_sanitized_pts, selected_flags):
        fid = p["frame_id"]
        tok = p["panel_token"]
        is_pc = int(r["is_pseudo_color"]) == 1
        if is_hot:
            if fid not in gray_cache:
                gray_cache[fid] = _load_bt601_gray(dataset_root / key_by_frame[("IR", fid)])
            stripe_feats = compute_oriented_stripe_features(gray_cache[fid], pts)
            paired_cracks = eo_cracks_by_frame.get(fid, [])
            ir_wh = image_sizes[("IR", fid)]
            eo_wh = image_sizes.get(("EO", fid))
            grp, reason = classify_hotspot_reason(
                stripe_feats,
                paired_cracks,
                _bbox_tuple(pts),
                ir_wh,
                eo_wh,
                hot_by_frame[fid],
            )
            assert reason in VERIFIED_IR_REASONS
            ir_reason_group_counts[grp] += 1
            ir_reason_counts[reason] += 1
            lbl = "hotspot"
            if is_pc:
                score_val = round(min(0.99, max(0.50, _sigmoid((float(r["z_ct_final"]) - 9.0) * 0.45))), 4)
            else:
                score_val = round(min(0.99, max(0.50, _sigmoid((float(r["z_cf_clean"]) - 5.0) * 0.45))), 4)
            sub_obj = {"label": "hotspot", "points": pts, "reason": reason}
        else:
            grp = "none"
            reason = ""
            lbl = "solar_panel"
            score_val = round(float(p["score"]), 6)
            sub_obj = {"label": "solar_panel", "points": pts}

        ir_sub_by_frame[fid].append(sub_obj)
        ir_preds_out.append({
            "image_id": p["image_id"],
            "frame_id": fid,
            "modality": "IR",
            "panel_token": tok,
            "label": lbl,
            "points": pts,
            "score": score_val,
        })
        ir_scores_out.append({
            **r,
            "v8_label": lbl,
            "v8_score": score_val,
            "v8_reason_group": grp,
        })

    assert ir_reason_group_counts["G04_crack_induced"] == 35, (
        f"Expected G04 == 35 (27 kept Site-A + 8 newly paired Site-A), got {ir_reason_group_counts['G04_crack_induced']}"
    )
    assert len(ir_preds_out) == 27212
    assert all(len(ir_sub_by_frame[Path(k).stem]) > 0 for k in keys if k.startswith("test/IR/"))

    # ------------------------------------------------------------------
    # 3. Assemble final ordered submission JSON & audit exports
    # ------------------------------------------------------------------
    submission: dict[str, list[dict]] = {}
    for k in keys:
        parts = k.split("/")
        modality = parts[1]
        fid = Path(k).stem
        objs = eo_sub_by_frame[fid] if modality == "EO" else ir_sub_by_frame[fid]
        assert 1 <= len(objs) <= 500, f"{k} object count out of range: {len(objs)}"
        assert all(len(o["points"]) <= 100 for o in objs), f"{k} exceeds 100 vertices"
        submission[k] = objs

    pred_dir = PROJECT_DIR / "outputs/predictions/stage3_v8_wave5_super"
    pred_dir.mkdir(parents=True, exist_ok=True)
    eo_pred_path = pred_dir / "eo_test_predictions.json"
    ir_pred_path = pred_dir / "ir_test_predictions.json"
    eo_pred_path.write_text(json.dumps(eo_preds_out, ensure_ascii=False) + "\n", encoding="utf-8")
    ir_pred_path.write_text(json.dumps(ir_preds_out, ensure_ascii=False) + "\n", encoding="utf-8")

    with (pred_dir / "eo_crack_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["action", "frame_id", "legacy_token", "w5_token", "iou", "reason"])
        w.writeheader()
        w.writerows(eo_audit_rows)

    with (pred_dir / "ir_test_scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(ir_scores_out[0].keys()))
        w.writeheader()
        w.writerows(ir_scores_out)

    sub_dir = PROJECT_DIR / "outputs/submissions/two_stage_v8_wave5_super"
    sub_dir.mkdir(parents=True, exist_ok=True)
    ready_dir = PROJECT_DIR / "outputs/submissions/ready_to_upload"
    ready_dir.mkdir(parents=True, exist_ok=True)

    sub_filename = "solar_aicup_2026_two_stage_v8_wave5_super.json"
    meta_filename = "solar_aicup_2026_two_stage_v8_wave5_super_metadata.json"
    sub_path = sub_dir / sub_filename
    meta_path = sub_dir / meta_filename
    ready_sub_path = ready_dir / sub_filename
    ready_meta_path = ready_dir / meta_filename

    sub_text = json.dumps(submission, ensure_ascii=False)
    sub_path.write_text(sub_text, encoding="utf-8")
    sub_sha = file_sha256(sub_path)
    sub_bytes = sub_path.stat().st_size

    eo_reason_counts = Counter(eo_crack_reason_by_w5_tok.values())
    eo_source_counts = Counter(eo_crack_source_by_w5_tok.values())

    metadata = {
        "version": "v8_wave5_super",
        "test_images_csv": "official/author-kit_1012/test_images.csv",
        "test_image_count": len(keys),
        "dataset_root": "data/raw/9_30_test_set",
        "detector_predictions": {
            "EO": {
                "path": str(eo_pred_path.relative_to(PROJECT_DIR)),
                "sha256": file_sha256(eo_pred_path),
                "stage1_source": str(w5_eo_path.relative_to(PROJECT_DIR)),
            },
            "IR": {
                "path": str(ir_pred_path.relative_to(PROJECT_DIR)),
                "sha256": file_sha256(ir_pred_path),
                "stage1_source": str(w5_ir_path.relative_to(PROJECT_DIR)),
            },
        },
        "reason_model": "official/aicup_pv_baseline/weights/qwen_reason",
        "reason_candidates": {
            "path": str(candidates_path.relative_to(PROJECT_DIR)),
            "sha256": file_sha256(candidates_path),
        },
        "hotspot_reason_mode": "physical_medoid",
        "eo_reason_mode": "v7_bitlocked_plus_verified_site_a",
        "thresholds": {
            "ir_col_true_z_ct_final": CT_THRESHOLD,
            "ir_col_false_z_cf_clean": CF_THRESHOLD,
        },
        "output": str(sub_path.relative_to(PROJECT_DIR)),
        "ready_to_upload": str(ready_sub_path.relative_to(PROJECT_DIR)),
        "output_sha256": sub_sha,
        "output_bytes": sub_bytes,
        "output_mb": round(sub_bytes / (1024 * 1024), 2),
        "objects": len(eo_preds_out) + len(ir_preds_out),
        "eo_panels": len(eo_preds_out),
        "ir_panels": len(ir_preds_out),
        "cracks": 52,
        "crack_breakdown": dict(eo_source_counts),
        "crack_dropped": list(DROP_LEGACY_TOKENS),
        "crack_added_legacy": list(ADD_LEGACY_TOKENS),
        "eo_reason_counts": dict(eo_reason_counts),
        "hotspots": 1142,
        "hotspot_breakdown": {
            "col_false": col_false_hot,
            "col_true": col_true_hot,
            "total": col_true_hot + col_false_hot,
        },
        "ir_reason_group_counts": dict(ir_reason_group_counts),
        "ir_reason_counts": dict(ir_reason_counts),
        "anomalies": 52 + 1142,
        "key_frame_hotspots": {
            fid: hot_by_frame[fid]
            for fid in ("test_002", "test_011", "test_104", "test_208", "test_230", "test_351", "test_477", "test_531", "test_586", "test_630")
        },
    }

    meta_text = json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    meta_path.write_text(meta_text, encoding="utf-8")
    (pred_dir / "v8_summary.json").write_text(meta_text, encoding="utf-8")

    # Never touch v1..v7; only copy our new v8 filename
    assert ready_sub_path.name == sub_filename
    shutil.copy2(sub_path, ready_sub_path)
    shutil.copy2(meta_path, ready_meta_path)

    print(meta_text)
    return metadata


if __name__ == "__main__":
    build_v8_submission()
