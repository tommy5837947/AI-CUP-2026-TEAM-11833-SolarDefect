"""Release verification tests for AI CUP 2026 TEAM_11833 v8 pipeline."""
from __future__ import annotations

import unittest
from pathlib import Path

from solar_workflow.ir_physical_features import classify_hotspot_reason
from scripts.infer_v8_from_weights import REQUIRED_WEIGHTS


class V8ReleaseIntegrityTests(unittest.TestCase):
    def test_required_weight_count_is_26(self) -> None:
        self.assertEqual(len(REQUIRED_WEIGHTS), 26)
        self.assertIn("stage2_eo_cls/yolo11s-cls/full/weights/last.pt", REQUIRED_WEIGHTS)
        self.assertIn("stage2_eo_hr_cls/yolo11s-cls/full/weights/last.pt", REQUIRED_WEIGHTS)

    def test_physical_medoid_rules(self) -> None:
        g3, _ = classify_hotspot_reason(
            {"stripe3_z": 7.5, "stripe3_q25d": 22.0, "hot_frac": 0.25},
            [],
            (100, 100, 160, 160),
            (640, 512),
            (1920, 1080),
            1,
        )
        self.assertEqual(g3, "G03_bypass_stripe")

        g4, _ = classify_hotspot_reason(
            {"stripe3_z": 2.0, "stripe3_q25d": 5.0, "hot_frac": 0.10},
            [{"box": (300, 200, 480, 340)}],
            (100, 100, 160, 160),
            (640, 512),
            (1920, 1080),
            1,
        )
        self.assertEqual(g4, "G04_crack_induced")

        g2, _ = classify_hotspot_reason(
            {"stripe3_z": 1.2, "stripe3_q25d": 4.0, "hot_frac": 0.05},
            [],
            (100, 100, 160, 160),
            (640, 512),
            (1920, 1080),
            1,
        )
        self.assertEqual(g2, "G02_microcrack_electrical")


if __name__ == "__main__":
    unittest.main()
