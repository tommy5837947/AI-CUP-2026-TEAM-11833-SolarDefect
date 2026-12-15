"""Step 1 of Stage 3 fix: Convert pseudo-color test IR to BT.601 grayscale, re-run Stage 1+2 IR, and sanitize polygons."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from ultralytics import YOLO

from .polygon_utils import simplify_polygon
from .prepare_stage2_auto_crops import _process_ir_frame
from .run_stage2_ir_hotspot import extract_ir_thermal_features, fit_l2_logreg, fit_mlp_binary, predict_l2_logreg

TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")
THRESHOLD_IR_V2 = 0.01108


def _load_ir_gray_module(project: Path):
    spec = importlib.util.spec_from_file_location(
        "official_ir_gray", project / "official/aicup_pv_baseline/tools/ir_gray.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def sanitize_polygon(points: list, max_vertices: int = 100) -> list[list[float]] | None:
    """Repair self-intersecting polygons via Shapely buffer(0) and ensure <= max_vertices and valid area."""
    if not points or len(points) < 2:
        return None
    if len(points) == 2:
        (x1, y1), (x2, y2) = points[0], points[1]
        pts = [[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]
    else:
        pts = [[float(p[0]), float(p[1])] for p in points]

    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, MultiPolygon) or getattr(poly, "geom_type", "") == "MultiPolygon":
        geoms = [g for g in poly.geoms if not g.is_empty and g.area > 0]
        if not geoms:
            return None
        poly = max(geoms, key=lambda g: g.area)
    if getattr(poly, "geom_type", "") == "GeometryCollection":
        polys = [g for g in poly.geoms if getattr(g, "geom_type", "") == "Polygon" and g.area > 0]
        if not polys:
            return None
        poly = max(polys, key=lambda g: g.area)
    if poly.is_empty or poly.area <= 0 or getattr(poly, "geom_type", "") != "Polygon":
        return None

    coords = [[round(float(x), 1), round(float(y), 1)] for x, y in list(poly.exterior.coords)[:-1]]
    if len(coords) < 3:
        return None

    if len(coords) > max_vertices:
        try:
            simp = simplify_polygon(coords, max_vertices=max_vertices)
            coords = [[round(float(x), 1), round(float(y), 1)] for x, y in simp]
        except ValueError:
            coords = coords[:max_vertices]

    chk = Polygon(coords)
    if not chk.is_valid or chk.is_empty or chk.area <= 0 or len(coords) > max_vertices:
        for tol in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
            s = poly.simplify(tol, preserve_topology=True)
            if not s.is_valid:
                s = s.buffer(0)
            if getattr(s, "geom_type", "") == "MultiPolygon":
                geoms = [g for g in s.geoms if g.area > 0]
                s = max(geoms, key=lambda g: g.area) if geoms else s
            if getattr(s, "geom_type", "") == "Polygon" and s.is_valid and not s.is_empty and s.area > 0:
                c2 = [[round(float(x), 1), round(float(y), 1)] for x, y in list(s.exterior.coords)[:-1]]
                chk2 = Polygon(c2)
                if 3 <= len(c2) <= max_vertices and chk2.is_valid and chk2.area > 0:
                    return c2
        minx, miny, maxx, maxy = poly.bounds
        rect = [
            [round(float(minx), 1), round(float(miny), 1)],
            [round(float(maxx), 1), round(float(miny), 1)],
            [round(float(maxx), 1), round(float(maxy), 1)],
            [round(float(minx), 1), round(float(maxy), 1)],
        ]
        if Polygon(rect).is_valid and Polygon(rect).area > 0:
            return rect
        return None
    return coords


def prepare_gray_test_ir(project: Path) -> tuple[Path, set[str], set[str]]:
    ir_gray = _load_ir_gray_module(project)
    src_dir = project / "data/raw/9_30_test_set/test/IR/image"
    dst_dir = TMP_ROOT / "stage3_test_raw_gray/IR"
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    pseudo_color_ids: set[str] = set()
    native_gray_ids: set[str] = set()
    for p in sorted(src_dir.glob("*.jpg")):
        im = ir_gray.read(str(p))
        out = dst_dir / p.name
        if ir_gray.is_color(im):
            pseudo_color_ids.add(p.stem)
            ir_gray.write(str(out), ir_gray.to_gray(im))
        else:
            native_gray_ids.add(p.stem)
            shutil.copy2(p, out)

    remaining_color = sum(1 for p in dst_dir.glob("*.jpg") if ir_gray.is_color(ir_gray.read(str(p))))
    total = len(list(dst_dir.glob("*.jpg")))
    assert total == 696, f"expected 696 IR gray images, got {total}"
    assert remaining_color == 0, f"found {remaining_color} still-color images after BT.601 conversion"
    print(f"[stage3/ir_fix] BT.601 gray ready: total=696 (converted={len(pseudo_color_ids)}, native_gray={len(native_gray_ids)}, remaining_color=0)", flush=True)
    return dst_dir, pseudo_color_ids, native_gray_ids


def detect_ir_gray_panels(
    project: Path,
    gray_dir: Path,
    out_dir: Path,
    *,
    device: str = "0",
) -> tuple[list[dict], dict]:
    weights = project / "outputs/training/stage1_module_seg/yolo26s-seg/full/IR/weights/best.pt"
    model = YOLO(str(weights))
    by_frame: dict[str, list[dict]] = defaultdict(list)
    invalid_repaired_dropped = 0
    for res in model.predict(
        source=str(gray_dir),
        imgsz=640,
        conf=0.70,
        iou=0.70,
        max_det=500,
        batch=16,
        device=device,
        retina_masks=True,
        stream=True,
        verbose=False,
        save=False,
    ):
        fid = Path(res.path).stem
        by_frame.setdefault(fid, [])
        if res.boxes is None or res.masks is None:
            continue
        confs = res.boxes.conf.detach().cpu().tolist()
        polys = res.masks.xy
        h, w = res.orig_shape
        for conf, poly in zip(confs, polys):
            raw_pts = [
                [round(min(float(w), max(0.0, float(x))), 1), round(min(float(h), max(0.0, float(y))), 1)]
                for x, y in poly
            ]
            pts = sanitize_polygon(raw_pts, max_vertices=100)
            if pts is None:
                invalid_repaired_dropped += 1
                continue
            by_frame[fid].append({
                "image_id": f"IR/{fid}",
                "frame_id": fid,
                "modality": "IR",
                "fold": "test",
                "label": "solar_panel",
                "points": pts,
                "score": float(conf),
                "det_score": float(conf),
            })

    panels = []
    empty_frames = []
    max_per_img = 0
    for fid in sorted(by_frame):
        items = sorted(by_frame[fid], key=lambda r: r["det_score"], reverse=True)[:500]
        if not items:
            empty_frames.append(fid)
        max_per_img = max(max_per_img, len(items))
        for idx, item in enumerate(items):
            item["panel_token"] = f"{fid}_P{idx:03d}"
            panels.append(item)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage1_ir_test_panels.json").write_text(json.dumps(panels, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = {
        "modality": "IR",
        "weights": str(weights),
        "img_size": 640,
        "conf": 0.70,
        "frames_seen": len(by_frame),
        "empty_frames": len(empty_frames),
        "panels": len(panels),
        "max_panels_per_image": max_per_img,
        "dropped_unrepairable": invalid_repaired_dropped,
    }
    print(f"[stage3/ir_fix] Stage 1 gray detections: {len(panels)} panels across {len(by_frame)} imgs (empty={len(empty_frames)}, max/img={max_per_img})", flush=True)
    return panels, meta


def _score_ir_cls(ckpt: Path, img_paths: list[str], device: str = "0") -> np.ndarray:
    model = YOLO(str(ckpt))
    out = np.zeros(len(img_paths), dtype=np.float32)
    for s in range(0, len(img_paths), 256):
        chunk = img_paths[s : s + 256]
        res_list = model.predict(source=chunk, imgsz=224, batch=128, device=device, verbose=False, save=False)
        for j, res in enumerate(res_list):
            hotspot_cls = [k for k, v in res.names.items() if v == "hotspot"][0]
            out[s + j] = float(res.probs.data[hotspot_cls].item())
    return out


def run_stage3_ir_gray_fix(project: Path, device: str = "0", workers: int = 12) -> dict:
    t0 = time.time()
    gray_dir, pseudo_color_ids, native_gray_ids = prepare_gray_test_ir(project)
    out_dir = project / "outputs/predictions/stage3_full_fixed"
    panels, s1_meta = detect_ir_gray_panels(project, gray_dir, out_dir, device=device)

    crop_root = TMP_ROOT / "stage3_test_crops_fixed"
    if (crop_root / "IR").exists():
        shutil.rmtree(crop_root / "IR")
    (crop_root / "IR").mkdir(parents=True, exist_ok=True)
    by_frame = defaultdict(list)
    for p in panels:
        by_frame[p["frame_id"]].append(p)
    ir_test_panels = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(_process_ir_frame, fid, by_frame[fid], gray_dir / f"{fid}.jpg", crop_root)
            for fid in sorted(by_frame)
        ]
        for k, fut in enumerate(as_completed(futs), 1):
            ir_test_panels.extend(fut.result())
            if k % 200 == 0 or k == len(futs):
                print(f"[stage3/ir_fix/crops] frames {k}/{len(futs)}", flush=True)
    ir_test_panels.sort(key=lambda r: (r["frame_id"], r["panel_token"]))
    (crop_root / "manifest_ir_test.json").write_text(json.dumps(ir_test_panels, ensure_ascii=False) + "\n", encoding="utf-8")

    ir_train_panels = json.loads((TMP_ROOT / "stage2_crops/manifest_ir.json").read_text(encoding="utf-8"))
    tr_img_root = TMP_ROOT / "stage1_module_seg_folds/_raw_images/IR"
    if not tr_img_root.is_dir():
        tr_img_root = project / "data/raw/9_16_train_set/train/IR/image"

    print("[stage3/ir_fix] Extracting thermal features on train + BT.601 gray test...", flush=True)
    X_tr, _ = extract_ir_thermal_features(ir_train_panels, tr_img_root)
    X_te, _ = extract_ir_thermal_features(ir_test_panels, gray_dir)
    y_tr = np.asarray([1 if p["matched_gt_label"] == "hotspot" else 0 for p in ir_train_panels], dtype=np.int64)
    clean = np.asarray(
        [(p["matched_gt_label"] == "hotspot") or (float(p["best_defect_iou"]) < 0.1) for p in ir_train_panels],
        dtype=bool,
    )

    lr = fit_l2_logreg(X_tr[clean], y_tr[clean], c_reg=0.15)
    p_lr = predict_l2_logreg(lr, X_te)
    mlp_preds = [
        fit_mlp_binary(X_tr[clean], y_tr[clean], X_te, seed=seed, device=f"cuda:{device}")
        for seed in (42, 1024, 2026)
    ]
    p_mlp = np.mean(mlp_preds, axis=0).astype(np.float32)
    p_therm_v1 = (0.5 * p_lr + 0.5 * p_mlp).astype(np.float32)

    full_ckpt = project / "outputs/training/stage2_ir_cls/yolo26s-cls/full/weights/last.pt"
    oof_ckpts = [
        project / f"outputs/training/stage2_ir_cls/yolo26s-cls/{fold}/weights/best.pt"
        for fold in ("F0", "F1", "F2")
    ]
    ctx_paths = [p["context_3ch_path"] for p in ir_test_panels]
    p_full_cls = _score_ir_cls(full_ckpt, ctx_paths, device=device)
    p_oof_cls = np.mean([_score_ir_cls(ck, ctx_paths, device=device) for ck in oof_ckpts], axis=0).astype(np.float32)
    p_ir_v26 = (0.5 * p_full_cls + 0.5 * p_oof_cls).astype(np.float32)

    min_sides = np.asarray([min(int(p["rect_width"]), int(p["rect_height"])) for p in ir_test_panels], dtype=np.int32)
    is_large = (min_sides >= 48).astype(np.float32)
    score_ir = (p_therm_v1 + 0.03 * is_large * p_ir_v26).astype(np.float32)

    csv_path = out_dir / "ir_test_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        fieldnames = [
            "frame_id", "panel_token", "is_pseudo_color", "tier", "min_side", "det_score",
            "p_therm_lr", "p_therm_mlp", "p_therm_v1", "p_ir_v26_full", "p_ir_v26_oof3", "p_ir_v26_blend",
            "score_ir", "pred_label",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for i, p in enumerate(ir_test_panels):
            lbl = "hotspot" if float(score_ir[i]) >= THRESHOLD_IR_V2 else "solar_panel"
            writer.writerow({
                "frame_id": p["frame_id"],
                "panel_token": p["panel_token"],
                "is_pseudo_color": int(p["frame_id"] in pseudo_color_ids),
                "tier": p["tier"],
                "min_side": int(min_sides[i]),
                "det_score": round(float(p["det_score"]), 6),
                "p_therm_lr": round(float(p_lr[i]), 6),
                "p_therm_mlp": round(float(p_mlp[i]), 6),
                "p_therm_v1": round(float(p_therm_v1[i]), 6),
                "p_ir_v26_full": round(float(p_full_cls[i]), 6),
                "p_ir_v26_oof3": round(float(p_oof_cls[i]), 6),
                "p_ir_v26_blend": round(float(p_ir_v26[i]), 6),
                "score_ir": round(float(score_ir[i]), 6),
                "pred_label": lbl,
            })

    preds = []
    hot_large = hot_small = hot_pseudo = hot_gray = panels_pseudo = panels_gray = 0
    for i, p in enumerate(ir_test_panels):
        raw_s = float(score_ir[i])
        lbl = "hotspot" if raw_s >= THRESHOLD_IR_V2 else "solar_panel"
        is_pc = p["frame_id"] in pseudo_color_ids
        if is_pc:
            panels_pseudo += 1
        else:
            panels_gray += 1
        if lbl == "hotspot":
            if is_large[i] > 0.5:
                hot_large += 1
            else:
                hot_small += 1
            if is_pc:
                hot_pseudo += 1
            else:
                hot_gray += 1
        preds.append({
            "image_id": p["image_id"],
            "frame_id": p["frame_id"],
            "modality": "IR",
            "label": lbl,
            "points": p["points"],
            "score": min(1.0, max(0.0, raw_s)),
        })

    (out_dir / "ir_test_predictions.json").write_text(json.dumps(preds, ensure_ascii=False) + "\n", encoding="utf-8")
    n_hot = hot_large + hot_small
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "threshold": THRESHOLD_IR_V2,
        "stage1_meta": s1_meta,
        "total_panels": len(ir_test_panels),
        "hotspot_preds": n_hot,
        "solar_panel_preds": len(ir_test_panels) - n_hot,
        "hotspot_rate": round(n_hot / max(1, len(ir_test_panels)), 5),
        "train_oof_v2_hotspot_rate": round(597 / 24883, 5),
        "size_split_counts": {
            "large_ge48_total": int(is_large.sum()),
            "small_lt48_total": int((1.0 - is_large).sum()),
            "large_hotspot_preds": hot_large,
            "small_hotspot_preds": hot_small,
        },
        "colormap_breakdown": {
            "pseudo_color_images": len(pseudo_color_ids),
            "native_gray_images": len(native_gray_ids),
            "pseudo_color_panels": panels_pseudo,
            "native_gray_panels": panels_gray,
            "pseudo_color_hotspots": hot_pseudo,
            "native_gray_hotspots": hot_gray,
        },
        "tier_counts": dict(Counter(p["tier"] for p in ir_test_panels)),
    }
    (out_dir / "ir_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stage3/ir_fix] SUMMARY: total={len(ir_test_panels)}, hotspots={n_hot} ({summary['hotspot_rate']:.2%}) "
        f"| pseudo_color(200 imgs): panels={panels_pseudo}, hotspots={hot_pseudo} "
        f"| native_gray(496 imgs): panels={panels_gray}, hotspots={hot_gray}",
        flush=True,
    )
    return summary


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run_stage3_ir_gray_fix(project, device=args.device, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
