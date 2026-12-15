"""Unit tests for paired IR hotspot filtering in solar_workflow.build_submission."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "official" / "aicup_pv_baseline" / "reason"))

from common import bbox, describe
from solar_workflow.build_submission import _filter_paired_objects_for_prompt


class TestPairedIrHotspotPromptFilter(unittest.TestCase):
    def setUp(self):
        self.eo_crack = {
            "label": "crack",
            "points": [[100.0, 100.0], [300.0, 400.0]],
            "box": bbox([[100.0, 100.0], [300.0, 400.0]]),
            "score": 0.9,
        }
        self.eo_objs = [
            self.eo_crack,
            {
                "label": "solar_panel",
                "points": [[100.0, 100.0], [300.0, 400.0]],
                "box": bbox([[100.0, 100.0], [300.0, 400.0]]),
                "score": 0.98,
            },
        ]
        self.ir_hotspot_low = {
            "label": "hotspot",
            "points": [[30.0, 30.0], [100.0, 120.0]],
            "box": bbox([[30.0, 30.0], [100.0, 120.0]]),
            "score": 0.48,
        }
        self.ir_hotspot_high = {
            "label": "hotspot",
            "points": [[150.0, 30.0], [220.0, 120.0]],
            "box": bbox([[150.0, 30.0], [220.0, 120.0]]),
            "score": 0.95,
        }

    def test_zero_threshold_is_noop(self):
        paired = [self.ir_hotspot_low]
        filtered = _filter_paired_objects_for_prompt("crack", paired, 0.0)
        self.assertEqual(filtered[0]["label"], "hotspot")

    def test_filters_low_conf_ir_hotspot_without_mutating_input(self):
        paired = [self.ir_hotspot_low, self.ir_hotspot_high]
        snapshot = copy.deepcopy(paired)
        filtered = _filter_paired_objects_for_prompt("crack", paired, 0.70)
        self.assertEqual(paired, snapshot)
        self.assertEqual(filtered[0]["label"], "solar_panel")
        self.assertEqual(filtered[1]["label"], "hotspot")

    def test_hotspot_target_leaves_paired_eo_untouched(self):
        paired = [self.eo_crack]
        filtered = _filter_paired_objects_for_prompt("hotspot", paired, 0.70)
        self.assertEqual(filtered[0]["label"], "crack")

    def test_describe_reflects_filtered_paired_ir_count(self):
        low_filtered = _filter_paired_objects_for_prompt("crack", [self.ir_hotspot_low], 0.70)
        prompt_low = describe(self.eo_crack, self.eo_objs, 1920, 1080, "EO", low_filtered, 640, 512)
        self.assertIn("hotspot 0 個", prompt_low)

        high_filtered = _filter_paired_objects_for_prompt("crack", [self.ir_hotspot_high], 0.70)
        prompt_high = describe(self.eo_crack, self.eo_objs, 1920, 1080, "EO", high_filtered, 640, 512)
        self.assertIn("hotspot 1 個", prompt_high)


if __name__ == "__main__":
    unittest.main()
