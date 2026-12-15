"""Exact, fast implementation of AI CUP 2026 F1_TIoU scoring using bbox pruning."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

from shapely.ops import unary_union

from .scoring import CLASSES, _iou, polygon_from_points


def _bbox_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def fast_score_tiou(
    ground_truth: Iterable[Mapping],
    predictions: Iterable[Mapping],
    *,
    geom_cache: dict | None = None,
) -> dict:
    """Mathematically identical to solar_workflow.scoring.score_tiou, with bbox pruning.

    Optionally accepts ``geom_cache`` mapping object ``id`` or custom key if callers
    pass precomputed geometries via ``item["_geom"]``.
    """
    gt_by_key = defaultdict(list)
    pred_by_key = defaultdict(list)

    for item in ground_truth:
        image_id = str(item["image_id"])
        label = str(item["label"])
        if label not in CLASSES:
            raise ValueError(f"unsupported label {label!r}")
        geom = item.get("_geom") if "_geom" in item else polygon_from_points(item.get("points"))
        bounds = geom.bounds if geom is not None else None
        gt_by_key[(image_id, label)].append((geom, bounds))

    for item in predictions:
        image_id = str(item["image_id"])
        label = str(item["label"])
        if label not in CLASSES:
            raise ValueError(f"unsupported label {label!r}")
        geom = item.get("_geom") if "_geom" in item else polygon_from_points(item.get("points"))
        bounds = geom.bounds if geom is not None else None
        pred_by_key[(image_id, label)].append((geom, bounds))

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
            n_g = len(image_gt)
            n_p = len(image_pred)
            intersections = [[0.0] * n_p for _ in range(n_g)]

            for gi, (g, gb) in enumerate(image_gt):
                if g is None:
                    continue
                for pi, (p, pb) in enumerate(image_pred):
                    if p is not None and _bbox_overlaps(gb, pb):
                        intersections[gi][pi] = p.intersection(g).area

            for gi, (g, _) in enumerate(image_gt):
                if g is None or not n_p:
                    continue
                best_pred = max(range(n_p), key=lambda pi: (intersections[gi][pi], -pi))
                inter = intersections[gi][best_pred]
                if inter > 0:
                    p = image_pred[best_pred][0]
                    recall_sum += _iou(g, p, inter) * (inter / g.area)

            assigned = defaultdict(list)
            raw_scores = [0.0] * n_p
            for pi, (p, pb) in enumerate(image_pred):
                if p is None or not n_g:
                    continue
                best_gt = max(range(n_g), key=lambda gi: (intersections[gi][pi], -gi))
                inter = intersections[best_gt][pi]
                g = image_gt[best_gt][0]
                if inter <= 0 or g is None:
                    continue
                # Only other GTs whose bbox overlaps p can contribute to spill.
                overlapping_others = [
                    other
                    for gi, (other, ob) in enumerate(image_gt)
                    if gi != best_gt and other is not None and _bbox_overlaps(pb, ob)
                ]
                spill = 0.0
                if overlapping_others:
                    other_union = unary_union(overlapping_others)
                    outside_selected_gt = other_union.difference(g)
                    spill = p.intersection(outside_selected_gt).area / p.area
                spill = min(1.0, max(0.0, spill))
                raw_scores[pi] = _iou(p, g, inter) * (1.0 - spill)
                assigned[best_gt].append(pi)

            for pred_indices in assigned.values():
                kept_idx = max(pred_indices, key=lambda idx: (raw_scores[idx], -idx))
                precision_sum += raw_scores[kept_idx]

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


class BinaryThresholdEvaluator:
    """Exact precomputed evaluator for sweeping binary defect thresholds on fixed panels.

    For a fixed candidate panel set and ground truth, intersection/IoU/spill terms
    for each (panel, ground_truth) pair are invariant across thresholds. Precomputing
    them once reduces thousands of full-dataset threshold sweeps from ~1 hour to a
    few seconds with exact numerical parity (diff == 0.0) against fast_score_tiou.
    """

    def __init__(
        self,
        ground_truth: Iterable[Mapping],
        panels: list[Mapping],
        panel_geoms: list,
        defect_label: str,
        fold_by_frame: Mapping[str, str],
    ) -> None:
        if defect_label not in ("crack", "hotspot"):
            raise ValueError(f"unsupported defect_label {defect_label!r}")
        self.defect_label = defect_label
        self.target_classes = (defect_label, "solar_panel")
        self.n_panels = len(panels)

        gt_by_key = defaultdict(list)
        gt_fold_by_key = {}
        for item in ground_truth:
            label = str(item["label"])
            if label not in self.target_classes:
                continue
            image_id = str(item["image_id"])
            frame_id = str(item["frame_id"])
            geom = item.get("_geom") if "_geom" in item else polygon_from_points(item.get("points"))
            bounds = geom.bounds if geom is not None else None
            gt_by_key[(image_id, label)].append((geom, bounds))
            gt_fold_by_key[image_id] = str(fold_by_frame[frame_id])

        panels_by_image = defaultdict(list)
        self.panel_folds = []
        for gi, p in enumerate(panels):
            image_id = str(p["image_id"])
            panels_by_image[image_id].append(gi)
            self.panel_folds.append(str(p["fold"]))
            if image_id not in gt_fold_by_key:
                gt_fold_by_key[image_id] = str(p["fold"])

        # For each class and fold, store lightweight per-image structures:
        # (n_gt, gt_recall_cands, panel_items)
        # where gt_recall_cands[gi] = [(panel_idx, recall_term), ...] sorted best-first,
        # and panel_items = [(panel_idx, best_gt_idx_or_-1, raw_score), ...].
        self._records: dict[str, list[tuple[str, int, list[list[tuple[int, float]]], list[tuple[int, int, float]]]]] = {
            cls_name: [] for cls_name in self.target_classes
        }

        all_images = sorted({img for img, _ in gt_by_key} | set(panels_by_image.keys()))
        for cls_name in self.target_classes:
            for image_id in all_images:
                image_gt = gt_by_key.get((image_id, cls_name), [])
                img_panel_idxs = panels_by_image.get(image_id, [])
                n_g = len(image_gt)
                n_p = len(img_panel_idxs)
                if n_g == 0 and n_p == 0:
                    continue

                intersections = [[0.0] * n_p for _ in range(n_g)]
                for gi, (g, gb) in enumerate(image_gt):
                    if g is None:
                        continue
                    for lp, gp in enumerate(img_panel_idxs):
                        p = panel_geoms[gp]
                        if p is not None and _bbox_overlaps(gb, p.bounds):
                            intersections[gi][lp] = p.intersection(g).area

                gt_recall_cands: list[list[tuple[int, float]]] = []
                for gi, (g, _) in enumerate(image_gt):
                    if g is None or n_p == 0:
                        gt_recall_cands.append([])
                        continue
                    cands = []
                    for lp, gp in enumerate(img_panel_idxs):
                        inter = intersections[gi][lp]
                        if inter > 0.0:
                            rterm = _iou(g, panel_geoms[gp], inter) * (inter / g.area)
                            cands.append((inter, -lp, gp, rterm))
                    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
                    gt_recall_cands.append([(gp, rterm) for _, _, gp, rterm in cands])

                panel_items: list[tuple[int, int, float]] = []
                for lp, gp in enumerate(img_panel_idxs):
                    p = panel_geoms[gp]
                    if p is None or n_g == 0:
                        panel_items.append((gp, -1, 0.0))
                        continue
                    pb = p.bounds
                    best_gt = max(range(n_g), key=lambda gi: (intersections[gi][lp], -gi))
                    inter = intersections[best_gt][lp]
                    g = image_gt[best_gt][0]
                    if inter <= 0.0 or g is None:
                        panel_items.append((gp, -1, 0.0))
                        continue
                    overlapping_others = [
                        other
                        for gi, (other, ob) in enumerate(image_gt)
                        if gi != best_gt and other is not None and _bbox_overlaps(pb, ob)
                    ]
                    spill = 0.0
                    if overlapping_others:
                        other_union = unary_union(overlapping_others)
                        outside_selected_gt = other_union.difference(g)
                        spill = p.intersection(outside_selected_gt).area / p.area
                    spill = min(1.0, max(0.0, spill))
                    raw = _iou(p, g, inter) * (1.0 - spill)
                    panel_items.append((gp, best_gt, raw))

                self._records[cls_name].append((gt_fold_by_key[image_id], n_g, gt_recall_cands, panel_items))

    def evaluate(
        self,
        is_defect: list[bool] | tuple[bool, ...],
        *,
        allowed_folds: set[str] | None = None,
    ) -> dict:
        """Compute exact TIoU metrics for a boolean per-panel defect mask."""
        defect = self.defect_label
        per_class = {}
        active_f1 = []

        for cls_name in CLASSES:
            if cls_name not in self.target_classes:
                per_class[cls_name] = {
                    "recall": 0.0,
                    "precision": 0.0,
                    "f1": 0.0,
                    "ground_truth_count": 0,
                    "prediction_count": 0,
                }
                continue

            want_defect = cls_name == defect
            gt_count = 0
            pred_count = 0
            recall_sum = 0.0
            precision_sum = 0.0

            for img_fold, n_g, gt_recall_cands, panel_items in self._records[cls_name]:
                if allowed_folds is not None and img_fold not in allowed_folds:
                    continue
                gt_count += n_g

                bucket_max: dict[int, float] = {}
                for gp, best_gt, raw in panel_items:
                    if bool(is_defect[gp]) != want_defect:
                        continue
                    pred_count += 1
                    if best_gt >= 0:
                        prev = bucket_max.get(best_gt)
                        if prev is None or raw > prev:
                            bucket_max[best_gt] = raw

                if pred_count == 0 and not bucket_max:
                    pass
                for raw_best in bucket_max.values():
                    precision_sum += raw_best

                for cands in gt_recall_cands:
                    for gp, rterm in cands:
                        if bool(is_defect[gp]) == want_defect:
                            recall_sum += rterm
                            break

            recall = recall_sum / gt_count if gt_count else 0.0
            precision = precision_sum / pred_count if pred_count else 0.0
            f1 = 2 * recall * precision / (recall + precision) if recall + precision > 0 else 0.0
            per_class[cls_name] = {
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
