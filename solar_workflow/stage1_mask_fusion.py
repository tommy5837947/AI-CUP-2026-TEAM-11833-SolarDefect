"""Stage-1 2-view HFlip YOLO-Seg inference and weighted pixel-mask polygon consensus fusion."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO

from .polygon_utils import simplify_polygon
from .run_stage3_ir_gray_fix import sanitize_polygon
from .scoring import polygon_from_points


def unflip_polygon_h(points: list[list[float]], width: int | float) -> list[list[float]]:
    """Mirror polygon coordinates horizontally back from an H-flipped image of given width."""
    w = float(width)
    return [[round(min(w, max(0.0, w - float(x))), 1), round(float(y), 1)] for x, y in points]


def _extract_result_detections(result, modality: str, max_vertices: int, *, flip_h: bool = False) -> list[dict]:
    if result.boxes is None or result.masks is None:
        return []
    frame_id = Path(result.path).stem if getattr(result, "path", None) else ""
    confidences = result.boxes.conf.detach().cpu().tolist()
    polygons = result.masks.xy
    height, width = result.orig_shape
    dets = []
    for confidence, polygon in zip(confidences, polygons):
        points = [
            [
                round(min(float(width), max(0.0, float(x))), 1),
                round(min(float(height), max(0.0, float(y))), 1),
            ]
            for x, y in polygon
        ]
        if flip_h:
            points = unflip_polygon_h(points, width)
        if len({(pt[0], pt[1]) for pt in points}) < 3:
            continue
        try:
            points = simplify_polygon(points, max_vertices=max_vertices)
        except ValueError:
            continue
        points = [[round(x, 1), round(y, 1)] for x, y in points]
        dets.append({
            "image_id": f"{modality}/{frame_id}" if frame_id else "",
            "frame_id": frame_id,
            "modality": modality,
            "label": "solar_panel",
            "points": points,
            "score": float(confidence),
            "width": int(width),
            "height": int(height),
        })
    return dets


def predict_yolo_seg_2view_hflip(
    weights_path: Path,
    images_dir: Path,
    modality: str,
    img_size: int,
    *,
    conf: float = 0.15,
    iou: float = 0.70,
    max_det: int = 500,
    max_vertices: int = 100,
    batch: int = 8,
    device: str = "0",
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Run orig and H-flipped 2-view YOLO-Seg inference, returning frame-indexed detection dicts."""
    img_paths = sorted(images_dir.glob("*.jpg"))
    if not img_paths:
        raise FileNotFoundError(f"No .jpg images in {images_dir}")

    model = YOLO(str(weights_path))
    preds_orig: dict[str, list[dict]] = {}
    preds_hflip: dict[str, list[dict]] = {}

    for p in img_paths:
        preds_orig[p.stem] = []
        preds_hflip[p.stem] = []

    # View 0: original orientation (fast streaming)
    for result in model.predict(
        source=str(images_dir),
        imgsz=img_size,
        conf=conf,
        iou=iou,
        max_det=max_det,
        batch=batch,
        device=device,
        retina_masks=True,
        stream=True,
        verbose=False,
        save=False,
    ):
        fid = Path(result.path).stem
        preds_orig[fid] = _extract_result_detections(result, modality, max_vertices, flip_h=False)

    # View 1: horizontally flipped images in chunks
    for start in range(0, len(img_paths), batch):
        chunk_paths = img_paths[start : start + batch]
        imgs_flipped = []
        fids = []
        for p in chunk_paths:
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(p)
            imgs_flipped.append(cv2.flip(im, 1))
            fids.append(p.stem)
        results = model.predict(
            source=imgs_flipped,
            imgsz=img_size,
            conf=conf,
            iou=iou,
            max_det=max_det,
            batch=len(imgs_flipped),
            device=device,
            retina_masks=True,
            stream=False,
            verbose=False,
            save=False,
        )
        for fid, res in zip(fids, results):
            dets = _extract_result_detections(res, modality, max_vertices, flip_h=True)
            for d in dets:
                d["frame_id"] = fid
                d["image_id"] = f"{modality}/{fid}"
            preds_hflip[fid] = dets

    return preds_orig, preds_hflip


def _poly_iou_fast(g1: Polygon, b1: tuple[float, float, float, float], g2: Polygon, b2: tuple[float, float, float, float]) -> float:
    if b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1]:
        return 0.0
    inter = g1.intersection(g2).area
    if inter <= 0.0:
        return 0.0
    union = g1.area + g2.area - inter
    return float(inter / union) if union > 0.0 else 0.0


def fuse_frame_polygons(
    sources: list[tuple[float, list[dict]]],
    width: int,
    height: int,
    *,
    iou_thr: float = 0.50,
    score_thr: float = 0.45,
    mask_thr: float = 0.50,
    max_vertices: int = 100,
    max_det: int = 500,
) -> list[dict]:
    """Fuse multi-model/view polygons via greedy IoU clustering (max 1/source) and soft pixel-mask consensus."""
    total_w = float(sum(w for w, _ in sources))
    if total_w <= 0.0:
        return []

    flat = []
    for src_idx, (src_w, dets) in enumerate(sources):
        if src_w <= 0.0:
            continue
        for det in dets:
            pts = det.get("points")
            if not pts or len(pts) < 3:
                continue
            gm = polygon_from_points(pts)
            if gm is None or gm.area < 4.0:
                continue
            sc = float(det.get("score", 1.0))
            flat.append({
                "src_idx": src_idx,
                "src_w": float(src_w),
                "score": sc,
                "weight": float(src_w) * sc,
                "points": pts,
                "geom": gm,
                "bounds": gm.bounds,
            })

    flat.sort(key=lambda x: x["weight"], reverse=True)

    clusters: list[dict] = []
    for item in flat:
        src_idx = item["src_idx"]
        gm = item["geom"]
        b = item["bounds"]
        best_cl = None
        best_iou = iou_thr
        for cl in clusters:
            if src_idx in cl["used_sources"]:
                continue
            iou = _poly_iou_fast(gm, b, cl["rep_geom"], cl["rep_bounds"])
            if iou >= best_iou:
                best_iou = iou
                best_cl = cl
        if best_cl is None:
            clusters.append({
                "rep_geom": gm,
                "rep_bounds": b,
                "used_sources": {src_idx},
                "members": [item],
            })
        else:
            best_cl["used_sources"].add(src_idx)
            best_cl["members"].append(item)

    candidates: list[dict] = []
    for cl in clusters:
        members = cl["members"]
        fused_score = sum(m["weight"] for m in members) / total_w
        if fused_score < score_thr:
            continue

        top_member = max(members, key=lambda m: m["weight"])
        if len(members) == 1:
            san = sanitize_polygon(top_member["points"], max_vertices=max_vertices)
            if san is None:
                continue
            gm_out = polygon_from_points(san)
            if gm_out is None or gm_out.area < 4.0:
                continue
            candidates.append({"points": san, "score": float(fused_score), "_geom": gm_out, "_bounds": gm_out.bounds})
            continue

        minx = min(m["bounds"][0] for m in members)
        miny = min(m["bounds"][1] for m in members)
        maxx = max(m["bounds"][2] for m in members)
        maxy = max(m["bounds"][3] for m in members)
        x0 = max(0, int(math.floor(minx)) - 2)
        y0 = max(0, int(math.floor(miny)) - 2)
        x1 = min(int(width), int(math.ceil(maxx)) + 2)
        y1 = min(int(height), int(math.ceil(maxy)) + 2)
        bw = max(1, x1 - x0)
        bh = max(1, y1 - y0)
        scale = 2 if min(bw, bh) < 64 else 1

        rw = max(2, bw * scale)
        rh = max(2, bh * scale)
        acc = np.zeros((rh, rw), dtype=np.float32)
        w_sum = 0.0
        origin = np.array([[x0, y0]], dtype=np.float32)
        blur_k = 3 if scale == 1 else 5
        blur_sigma = 0.8 if scale == 1 else 1.4

        for m in members:
            mask = np.zeros((rh, rw), dtype=np.uint8)
            pts_arr = np.asarray(m["points"], dtype=np.float32)
            rel = np.round((pts_arr - origin) * float(scale)).astype(np.int32)
            cv2.fillPoly(mask, [rel], 255)
            soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (blur_k, blur_k), sigmaX=blur_sigma)
            acc += float(m["weight"]) * soft
            w_sum += float(m["weight"])

        bin_mask = (acc >= (mask_thr * w_sum)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        pts_out = None
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= 4.0 * (scale * scale):
                raw_pts = largest.reshape(-1, 2).astype(np.float32)
                pts_float = [
                    [
                        round(min(float(width), max(0.0, float(x0) + float(pt[0]) / float(scale))), 1),
                        round(min(float(height), max(0.0, float(y0) + float(pt[1]) / float(scale))), 1),
                    ]
                    for pt in raw_pts
                ]
                pts_out = sanitize_polygon(pts_float, max_vertices=max_vertices)

        if pts_out is None:
            pts_out = sanitize_polygon(top_member["points"], max_vertices=max_vertices)
        if pts_out is None:
            continue
        gm_out = polygon_from_points(pts_out)
        if gm_out is None or gm_out.area < 4.0:
            continue
        candidates.append({"points": pts_out, "score": float(fused_score), "_geom": gm_out, "_bounds": gm_out.bounds})

    # Final intra-frame deduplication + max_det cap
    candidates.sort(key=lambda c: c["score"], reverse=True)
    kept: list[dict] = []
    for cand in candidates:
        dup = False
        for prev in kept:
            if _poly_iou_fast(cand["_geom"], cand["_bounds"], prev["_geom"], prev["_bounds"]) >= iou_thr:
                dup = True
                break
        if not dup:
            kept.append(cand)
            if len(kept) >= max_det:
                break

    return [{"points": c["points"], "score": float(min(1.0, max(0.0, c["score"])))} for c in kept]
