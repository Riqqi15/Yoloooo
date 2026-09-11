from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_tactile_validation import (  # noqa: E402
    boundary_f1,
    build_audit_row,
    failure_flags,
    write_report,
)


class AuditTactileValidationTest(unittest.TestCase):
    def test_build_row_records_iou_boundary_and_flags(self) -> None:
        truth = np.zeros((5, 5), dtype=np.uint8)
        truth[1:4, 1:4] = 255
        prediction = truth.copy()

        row = build_audit_row(
            "sample",
            truth,
            prediction,
            score=0.8,
            latency_ms=12.0,
        )

        self.assertEqual(row["sample_id"], "sample")
        self.assertEqual(row["iou"], 1.0)
        self.assertEqual(row["boundary_f1"], 1.0)
        self.assertEqual(row["flags"], [])

    def test_write_report_refuses_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            output = Path(temporary_dir) / "report.json"
            output.write_text("existing", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                write_report(output, {"images": []})

    def test_boundary_f1_for_identical_masks(self) -> None:
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:4, 1:4] = 255

        self.assertEqual(boundary_f1(mask, mask, tolerance_px=1), 1.0)

    def test_boundary_f1_for_two_empty_masks(self) -> None:
        empty = np.zeros((5, 5), dtype=np.uint8)

        self.assertEqual(boundary_f1(empty, empty), 1.0)

    def test_boundary_f1_for_one_empty_mask(self) -> None:
        empty = np.zeros((5, 5), dtype=np.uint8)
        full = np.full((5, 5), 255, dtype=np.uint8)

        for ground_truth, prediction in ((empty, full), (full, empty)):
            with self.subTest(ground_truth_present=bool(ground_truth.any())):
                self.assertEqual(boundary_f1(ground_truth, prediction), 0.0)

    def test_boundary_f1_for_two_full_masks(self) -> None:
        full = np.full((5, 5), 255, dtype=np.uint8)

        self.assertEqual(boundary_f1(full, full), 1.0)

    def test_boundary_f1_rejects_mismatched_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "^mask shapes must match$"):
            boundary_f1(
                np.zeros((5, 5), dtype=np.uint8),
                np.zeros((6, 5), dtype=np.uint8),
            )

    def test_boundary_f1_rejects_negative_tolerance(self) -> None:
        mask = np.zeros((5, 5), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "^tolerance_px must be nonnegative$"):
            boundary_f1(mask, mask, tolerance_px=-1)

    def test_boundary_f1_for_shift_within_tolerance(self) -> None:
        ground_truth = np.zeros((12, 12), dtype=np.uint8)
        prediction = np.zeros((12, 12), dtype=np.uint8)
        ground_truth[3:8, 2:7] = 255
        prediction[3:8, 3:8] = 255

        self.assertEqual(
            boundary_f1(ground_truth, prediction, tolerance_px=1),
            1.0,
        )

    def test_boundary_f1_for_shift_beyond_tolerance(self) -> None:
        ground_truth = np.zeros((12, 12), dtype=np.uint8)
        prediction = np.zeros((12, 12), dtype=np.uint8)
        ground_truth[3:8, 1:6] = 255
        prediction[3:8, 6:11] = 255

        self.assertLess(
            boundary_f1(ground_truth, prediction, tolerance_px=1),
            1.0,
        )

    def test_failure_flags_for_missed_positive(self) -> None:
        self.assertEqual(failure_flags(True, False, 0.0), ["missed_positive"])

    def test_failure_flags_for_low_iou(self) -> None:
        self.assertEqual(failure_flags(True, True, 0.49), ["low_iou"])

    def test_failure_flags_at_iou_threshold(self) -> None:
        self.assertEqual(failure_flags(True, True, 0.50), [])

    def test_failure_flags_for_false_positive(self) -> None:
        self.assertEqual(failure_flags(False, True, None), ["false_positive"])


if __name__ == "__main__":
    unittest.main()
