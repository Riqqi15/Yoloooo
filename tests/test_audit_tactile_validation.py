from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_tactile_validation import boundary_f1, failure_flags  # noqa: E402


class AuditTactileValidationTest(unittest.TestCase):
    def test_boundary_f1_for_identical_masks(self) -> None:
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:4, 1:4] = 255

        self.assertEqual(boundary_f1(mask, mask, tolerance_px=1), 1.0)

    def test_failure_flags_for_missed_positive(self) -> None:
        self.assertEqual(failure_flags(True, False, None), ["missed_positive"])

    def test_failure_flags_for_low_iou(self) -> None:
        self.assertEqual(failure_flags(True, True, 0.49), ["low_iou"])

    def test_failure_flags_for_false_positive(self) -> None:
        self.assertEqual(failure_flags(False, True, None), ["false_positive"])


if __name__ == "__main__":
    unittest.main()
