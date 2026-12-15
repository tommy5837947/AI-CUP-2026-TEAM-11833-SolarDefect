"""Unit tests for physical 1/3-stripe detection and hotspot root-cause classification."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from solar_workflow.ir_physical_features import (
    REASON_G02,
    REASON_G03,
    REASON_G04,
    classify_hotspot_reason,
    compute_oriented_stripe_features,
    is_bypass_stripe,
)


class TestIrPhysicalFeatures(unittest.TestCase):
    def setUp(self):
        self.points = [[20.0, 20.0], [80.0, 20.0], [80.0, 120.0], [20.0, 120.0]]
        self.hbox = (20.0, 20.0, 80.0, 120.0)

    def test_uniform_third_stripe_classifies_as_g03(self):
        img = np.full((150, 120), 110, dtype=np.uint8)
        # Bright left 1/3 substring inside panel [20..80, 20..120]
        img[20:120, 20:40] = 160
        feats = compute_oriented_stripe_features(img, self.points)
        self.assertGreaterEqual(feats["stripe3_z"], 6.5)
        self.assertGreaterEqual(feats["stripe3_q25d"], 15.0)
        self.assertGreaterEqual(feats["hot_frac"], 0.18)
        self.assertTrue(is_bypass_stripe(feats))
        cat, reason = classify_hotspot_reason(feats, [], self.hbox, (120, 150), (1920, 1080), 1)
        self.assertEqual(cat, "G03_bypass_stripe")
        self.assertEqual(reason, REASON_G03)

    def test_pinpoint_dot_without_crack_classifies_as_g02(self):
        img = np.full((150, 120), 110, dtype=np.uint8)
        img[50:56, 45:51] = 195
        feats = compute_oriented_stripe_features(img, self.points)
        self.assertFalse(is_bypass_stripe(feats))
        cat, reason = classify_hotspot_reason(feats, [], self.hbox, (120, 150), (1920, 1080), 1)
        self.assertEqual(cat, "G02_microcrack_electrical")
        self.assertEqual(reason, REASON_G02)

    def test_pinpoint_dot_with_paired_crack_spatial_gating(self):
        img = np.full((150, 120), 110, dtype=np.uint8)
        img[50:56, 45:51] = 195
        feats = compute_oriented_stripe_features(img, self.points)
        # Single hotspot in frame with crack -> G04
        near_crack = [{"box": (750.0, 450.0, 950.0, 650.0)}]
        cat1, rsn1 = classify_hotspot_reason(feats, near_crack, self.hbox, (120, 150), (1920, 1080), 1)
        self.assertEqual(cat1, "G04_crack_induced")
        self.assertEqual(rsn1, REASON_G04)

        # Multi-hotspot frame: nearby crack -> G04, far-away hotspot -> G02
        near_box_ir = (10.0, 10.0, 30.0, 40.0)   # center ~(0.167, 0.167)
        far_box_ir = (90.0, 110.0, 115.0, 145.0) # center ~(0.854, 0.850)
        eo_top_left_crack = [{"box": (250.0, 150.0, 400.0, 300.0)}]  # center ~(0.169, 0.208)
        cat_near, _ = classify_hotspot_reason(feats, eo_top_left_crack, near_box_ir, (120, 150), (1920, 1080), 2)
        cat_far, _ = classify_hotspot_reason(feats, eo_top_left_crack, far_box_ir, (120, 150), (1920, 1080), 2)
        self.assertEqual(cat_near, "G04_crack_induced")
        self.assertEqual(cat_far, "G02_microcrack_electrical")


if __name__ == "__main__":
    unittest.main()
