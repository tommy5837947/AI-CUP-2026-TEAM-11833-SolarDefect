import unittest

from solar_workflow.fast_scoring import BinaryThresholdEvaluator, fast_score_tiou
from solar_workflow.scoring import polygon_from_points, score_tiou


def item(image_id, label, points):
    return {"image_id": image_id, "label": label, "points": points}


class OfficialTiouTests(unittest.TestCase):
    def test_exact_polygon_scores_one(self):
        gt = [item("a", "crack", [[0, 0], [10, 0], [10, 10], [0, 10]])]
        result = score_tiou(gt, gt)
        self.assertAlmostEqual(result["TIoU_crack"], 1.0)
        self.assertAlmostEqual(result["F1_TIoU"], 1.0)

    def test_half_width_prediction_uses_official_recall_and_precision(self):
        gt = [item("a", "crack", [[0, 0], [10, 0], [10, 10], [0, 10]])]
        pred = [item("a", "crack", [[0, 0], [5, 0], [5, 10], [0, 10]])]
        result = score_tiou(gt, pred)
        self.assertAlmostEqual(result["per_class"]["crack"]["recall"], 0.25)
        self.assertAlmostEqual(result["per_class"]["crack"]["precision"], 0.5)
        self.assertAlmostEqual(result["TIoU_crack"], 1 / 3)

    def test_duplicate_prediction_stays_in_precision_denominator(self):
        gt = [item("a", "crack", [[0, 0], [10, 0], [10, 10], [0, 10]])]
        pred = gt + gt
        result = score_tiou(gt, pred)
        self.assertAlmostEqual(result["per_class"]["crack"]["precision"], 0.5)
        self.assertEqual(result["per_class"]["crack"]["prediction_count"], 2)
        self.assertAlmostEqual(result["TIoU_crack"], 2 / 3)

    def test_prediction_spilling_into_other_ground_truth_is_penalized(self):
        gt = [
            item("a", "crack", [[0, 0], [10, 0], [10, 10], [0, 10]]),
            item("a", "crack", [[8, 0], [18, 0], [18, 10], [8, 10]]),
        ]
        pred = [item("a", "crack", [[0, 0], [20, 0], [20, 10], [0, 10]])]
        result = score_tiou(gt, pred)
        self.assertAlmostEqual(result["per_class"]["crack"]["precision"], 0.3)
        self.assertAlmostEqual(result["per_class"]["crack"]["recall"], 0.5)
        self.assertAlmostEqual(result["TIoU_crack"], 0.375)

    def test_nested_polygons_follow_official_max_intersection_tie_order(self):
        gt = [
            item("a", "crack", [[0, 0], [10, 0], [10, 10], [0, 10]]),
            item("a", "crack", [[2, 2], [8, 2], [8, 8], [2, 8]]),
        ]
        result = score_tiou(gt, gt)
        self.assertAlmostEqual(result["per_class"]["crack"]["recall"], 0.68)
        self.assertAlmostEqual(result["per_class"]["crack"]["precision"], 0.5)
        self.assertAlmostEqual(result["TIoU_crack"], 34 / 59)
    def test_two_points_are_an_axis_aligned_rectangle(self):
        gt = [item("a", "hotspot", [[2, 3], [7, 9]])]
        result = score_tiou(gt, gt)
        self.assertAlmostEqual(result["TIoU_hotspot"], 1.0)

    def test_invalid_polygon_counts_in_prediction_denominator(self):
        gt = [item("a", "crack", [[0, 0], [10, 0], [10, 10], [0, 10]])]
        pred = gt + [item("a", "crack", [[12, 0], [12, 10]])]
        result = score_tiou(gt, pred)
        self.assertEqual(result["per_class"]["crack"]["prediction_count"], 2)
        self.assertAlmostEqual(result["per_class"]["crack"]["precision"], 0.5)
        self.assertAlmostEqual(result["TIoU_crack"], 2 / 3)
    def test_class_mismatch_activates_both_classes_with_zero_score(self):
        gt = [item("a", "crack", [[0, 0], [10, 0], [10, 10], [0, 10]])]
        pred = [item("a", "hotspot", [[0, 0], [10, 0], [10, 10], [0, 10]])]
        result = score_tiou(gt, pred)
        self.assertAlmostEqual(result["TIoU_crack"], 0.0)
        self.assertAlmostEqual(result["TIoU_hotspot"], 0.0)
        self.assertAlmostEqual(result["F1_TIoU"], 0.0)

    def test_binary_threshold_evaluator_matches_official_score_tiou_exactly(self):
        gt = [
            {"image_id": "img1", "frame_id": "f1", "label": "hotspot", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]},
            {"image_id": "img1", "frame_id": "f1", "label": "hotspot", "points": [[8, 0], [18, 0], [18, 10], [8, 10]]},
            {"image_id": "img1", "frame_id": "f1", "label": "solar_panel", "points": [[20, 0], [30, 0], [30, 10], [20, 10]]},
            {"image_id": "img2", "frame_id": "f2", "label": "solar_panel", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]},
            {"image_id": "img3", "frame_id": "f3", "label": "hotspot", "points": [[0, 0], [5, 0], [5, 5], [0, 5]]},
        ]
        panels = [
            {"image_id": "img1", "frame_id": "f1", "fold": "F0", "points": [[0, 0], [20, 0], [20, 10], [0, 10]]},
            {"image_id": "img1", "frame_id": "f1", "fold": "F0", "points": [[1, 1], [9, 1], [9, 9], [1, 9]]},
            {"image_id": "img1", "frame_id": "f1", "fold": "F0", "points": [[20, 0], [29, 0], [29, 10], [20, 10]]},
            {"image_id": "img2", "frame_id": "f2", "fold": "F1", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]},
            {"image_id": "img3", "frame_id": "f3", "fold": "F0", "points": [[10, 10], [15, 10], [15, 15], [10, 15]]},
        ]
        panel_geoms = [polygon_from_points(p["points"]) for p in panels]
        fold_by_frame = {"f1": "F0", "f2": "F1", "f3": "F0"}
        evaluator = BinaryThresholdEvaluator(gt, panels, panel_geoms, "hotspot", fold_by_frame)

        for mask in (
            [True, False, False, False, True],
            [True, True, False, True, False],
            [False, False, False, False, False],
            [True, True, True, True, True],
        ):
            preds = [
                {**p, "label": "hotspot" if m else "solar_panel", "_geom": g}
                for p, m, g in zip(panels, mask, panel_geoms)
            ]
            ref = score_tiou(gt, preds)
            fast_ref = fast_score_tiou(gt, preds)
            ev = evaluator.evaluate(mask)
            for cls_name in ("hotspot", "solar_panel"):
                for metric in ("recall", "precision", "f1", "ground_truth_count", "prediction_count"):
                    self.assertAlmostEqual(ev["per_class"][cls_name][metric], ref["per_class"][cls_name][metric], places=12)
                    self.assertAlmostEqual(ev["per_class"][cls_name][metric], fast_ref["per_class"][cls_name][metric], places=12)
            self.assertAlmostEqual(ev["F1_TIoU"], ref["F1_TIoU"], places=12)

            # Check F0 subset parity too
            gt_f0 = [g for g in gt if fold_by_frame[g["frame_id"]] == "F0"]
            preds_f0 = [pr for pr in preds if pr["fold"] == "F0"]
            ref_f0 = score_tiou(gt_f0, preds_f0)
            ev_f0 = evaluator.evaluate(mask, allowed_folds={"F0"})
            for cls_name in ("hotspot", "solar_panel"):
                self.assertAlmostEqual(ev_f0["per_class"][cls_name]["f1"], ref_f0["per_class"][cls_name]["f1"], places=12)
            self.assertAlmostEqual(ev_f0["F1_TIoU"], ref_f0["F1_TIoU"], places=12)


if __name__ == "__main__":
    unittest.main()