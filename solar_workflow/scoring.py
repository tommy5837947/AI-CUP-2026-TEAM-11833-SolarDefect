"""Exact implementation of the AI CUP 2026 evaluation-kit F1_TIoU rules."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Iterable, Mapping, Sequence

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

CLASSES = ("solar_panel", "hotspot", "crack")


def polygon_from_points(points):
    """Convert official points to a Shapely geometry; invalid/zero-area => None.

    The evaluation kit interprets exactly two points as opposite rectangle corners
    and repairs invalid polygons with ``buffer(0)`` before scoring.
    """
    if not isinstance(points, (list, tuple)):
        return None
    try:
        coords = [(float(point[0]), float(point[1])) for point in points]
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if any(not isfinite(x) or not isfinite(y) for x, y in coords):
        return None
    try:
        if len(coords) == 2:
            (x1, y1), (x2, y2) = coords
            geom = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        elif len(coords) >= 3:
            geom = Polygon(coords)
            if not geom.is_valid:
                geom = geom.buffer(0)
        else:
            return None
    except (TypeError, ValueError):
        return None
    if geom.is_empty or geom.area <= 0:
        return None
    return geom


def _normalise_objects(objects: Iterable[Mapping], source: str):
    result = []
    for index, item in enumerate(objects):
        if not isinstance(item, Mapping):
            raise ValueError(f"{source}[{index}] must be a mapping")
        try:
            image_id = str(item["image_id"])
            label = str(item["label"])
        except KeyError as exc:
            raise ValueError(f"{source}[{index}] is missing {exc.args[0]}") from exc
        if label not in CLASSES:
            raise ValueError(f"{source}[{index}] has unsupported label {label!r}")
        result.append({
            "image_id": image_id,
            "label": label,
            "geometry": polygon_from_points(item.get("points")),
        })
    return result


def _iou(first, second, intersection_area: float) -> float:
    union_area = first.area + second.area - intersection_area
    return intersection_area / union_area if union_area > 0 else 0.0


def score_tiou(ground_truth: Iterable[Mapping], predictions: Iterable[Mapping]) -> dict:
    """Score polygons with the official class-wise localization metric.

    Each object requires ``image_id``, ``label`` and ``points``. Invalid
    prediction polygons remain in the prediction denominator, as in the kit.
    """
    gt = _normalise_objects(ground_truth, "ground_truth")
    pred = _normalise_objects(predictions, "predictions")
    gt_by_key = defaultdict(list)
    pred_by_key = defaultdict(list)
    for item in gt:
        gt_by_key[(item["image_id"], item["label"])].append(item["geometry"])
    for item in pred:
        pred_by_key[(item["image_id"], item["label"])].append(item["geometry"])

    per_class = {}
    active_f1 = []
    for label in CLASSES:
        gt_count = sum(len(items) for (image_id, cls), items in gt_by_key.items() if cls == label)
        pred_count = sum(len(items) for (image_id, cls), items in pred_by_key.items() if cls == label)
        recall_sum = 0.0
        precision_sum = 0.0

        keys = sorted(
            {key for key in gt_by_key if key[1] == label}
            | {key for key in pred_by_key if key[1] == label}
        )
        for key in keys:
            image_gt = gt_by_key.get(key, [])
            image_pred = pred_by_key.get(key, [])
            intersections = [
                [
                    p.intersection(g).area if p is not None and g is not None else 0.0
                    for p in image_pred
                ]
                for g in image_gt
            ]

            # Recall uses the largest intersection area, even if that prediction
            # is later penalized as a duplicate in the precision calculation.
            for gt_index, g in enumerate(image_gt):
                if g is None or not image_pred:
                    continue
                best_pred = max(
                    range(len(image_pred)),
                    key=lambda pred_index: (intersections[gt_index][pred_index], -pred_index),
                )
                inter = intersections[gt_index][best_pred]
                if inter > 0:
                    p = image_pred[best_pred]
                    recall_sum += _iou(g, p, inter) * (inter / g.area)

            # Precision chooses the GT with largest intersection, then discounts
            # overlap with the union of other same-class GTs outside that GT.
            assigned = defaultdict(list)
            raw_scores = [0.0] * len(image_pred)
            for pred_index, p in enumerate(image_pred):
                if p is None or not image_gt:
                    continue
                best_gt = max(
                    range(len(image_gt)),
                    key=lambda gt_index: (intersections[gt_index][pred_index], -gt_index),
                )
                inter = intersections[best_gt][pred_index]
                g = image_gt[best_gt]
                if inter <= 0 or g is None:
                    continue
                others = [
                    other for gt_index, other in enumerate(image_gt)
                    if gt_index != best_gt and other is not None
                ]
                spill = 0.0
                if others:
                    other_union = unary_union(others)
                    outside_selected_gt = other_union.difference(g)
                    spill = p.intersection(outside_selected_gt).area / p.area
                spill = min(1.0, max(0.0, spill))
                raw_scores[pred_index] = _iou(p, g, inter) * (1.0 - spill)
                assigned[best_gt].append(pred_index)

            # For duplicate detections, retain only the highest precision score;
            # ties keep the earlier prediction. Every prediction stays in P's denominator.
            kept = set()
            for pred_indices in assigned.values():
                kept.add(max(pred_indices, key=lambda index: (raw_scores[index], -index)))
            precision_sum += sum(raw_scores[index] for index in kept)

        recall = recall_sum / gt_count if gt_count else 0.0
        precision = precision_sum / pred_count if pred_count else 0.0
        f1 = 2 * recall * precision / (recall + precision) if recall + precision > 0 else 0.0
        per_class[label] = {
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "ground_truth_count": gt_count,
            "prediction_count": pred_count,
        }
        if gt_count or pred_count:
            active_f1.append(f1)

    result = {f"TIoU_{label}": per_class[label]["f1"] for label in CLASSES}
    result["F1_TIoU"] = sum(active_f1) / len(active_f1) if active_f1 else 0.0
    result["per_class"] = per_class
    return result