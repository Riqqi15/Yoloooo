from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_tactile_candidate import (  # noqa: E402
    binary_iou,
    deployment_gate,
    parse_args,
    rasterize_polygons,
    select_best_threshold,
    summarize_presence,
    validate_evaluation_manifest,
    validation_samples,
)


class EvaluateTactileCandidateTest(unittest.TestCase):
    def test_deployment_gate_rejects_false_positive_rate_above_maximum(self) -> None:
        gate = deployment_gate(
            {"recall": 1.0, "mean_iou": 0.80, "false_positive_rate": 0.51},
            minimum_recall=0.90,
            minimum_mean_iou=0.75,
            maximum_false_positive_rate=0.50,
        )

        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "mobile_export_rejected")

    def test_deployment_gate_allows_exact_false_positive_rate_boundary(self) -> None:
        gate = deployment_gate(
            {"recall": 1.0, "mean_iou": 0.80, "false_positive_rate": 0.50},
            minimum_recall=0.90,
            minimum_mean_iou=0.75,
            maximum_false_positive_rate=0.50,
        )

        self.assertEqual(
            gate,
            {
                "minimum_recall": 0.90,
                "minimum_mean_iou": 0.75,
                "maximum_false_positive_rate": 0.50,
                "passed": True,
                "status": "mobile_export_allowed",
            },
        )

    def test_deployment_gate_rejects_each_missing_metric(self) -> None:
        passing_report = {
            "recall": 1.0,
            "mean_iou": 0.80,
            "false_positive_rate": 0.50,
        }

        for missing_metric in ("recall", "mean_iou", "false_positive_rate"):
            with self.subTest(missing_metric=missing_metric):
                report = {
                    name: value
                    for name, value in passing_report.items()
                    if name != missing_metric
                }
                gate = deployment_gate(
                    report,
                    minimum_recall=0.90,
                    minimum_mean_iou=0.75,
                    maximum_false_positive_rate=0.50,
                )

                self.assertFalse(gate["passed"])
                self.assertEqual(gate["status"], "mobile_export_rejected")

    def test_deployment_gate_enforces_each_threshold_independently(self) -> None:
        failing_values = {
            "recall": 0.89,
            "mean_iou": 0.74,
            "false_positive_rate": 0.51,
        }

        for metric, failing_value in failing_values.items():
            with self.subTest(metric=metric):
                report = {
                    "recall": 0.90,
                    "mean_iou": 0.75,
                    "false_positive_rate": 0.50,
                }
                report[metric] = failing_value
                gate = deployment_gate(
                    report,
                    minimum_recall=0.90,
                    minimum_mean_iou=0.75,
                    maximum_false_positive_rate=0.50,
                )

                self.assertFalse(gate["passed"])
                self.assertEqual(gate["status"], "mobile_export_rejected")

    def test_deployment_gate_rejects_invalid_programmatic_maximum_rate(self) -> None:
        invalid_values = (True, False, "0.5", float("nan"), float("inf"), float("-inf"))

        for maximum_rate in invalid_values:
            with self.subTest(maximum_rate=repr(maximum_rate)):
                with self.assertRaisesRegex(
                    ValueError,
                    "maximum_false_positive_rate must be a finite number within",
                ):
                    deployment_gate(
                        {
                            "recall": 1.0,
                            "mean_iou": 0.80,
                            "false_positive_rate": 0.50,
                        },
                        minimum_recall=0.90,
                        minimum_mean_iou=0.75,
                        maximum_false_positive_rate=maximum_rate,
                    )

    def test_parses_maximum_false_positive_rate_cli_option(self) -> None:
        with patch.object(sys, "argv", ["evaluate_tactile_candidate.py"]):
            self.assertEqual(parse_args().maximum_false_positive_rate, 0.50)
        with patch.object(
            sys,
            "argv",
            [
                "evaluate_tactile_candidate.py",
                "--maximum-false-positive-rate",
                "0.25",
            ],
        ):
            self.assertEqual(parse_args().maximum_false_positive_rate, 0.25)

    def test_rejects_invalid_maximum_false_positive_rate_cli_values(self) -> None:
        for maximum_rate in ("-0.01", "1.01", "nan", "inf", "-inf"):
            with self.subTest(maximum_rate=maximum_rate):
                stderr = io.StringIO()
                with patch.object(
                    sys,
                    "argv",
                    [
                        "evaluate_tactile_candidate.py",
                        "--maximum-false-positive-rate",
                        maximum_rate,
                    ],
                ), patch.object(sys, "stderr", stderr):
                    with self.assertRaises(SystemExit) as raised:
                        parse_args()

                self.assertEqual(raised.exception.code, 2)
                self.assertIn("--maximum-false-positive-rate", stderr.getvalue())

    def test_binary_iou_for_partial_overlap(self) -> None:
        ground_truth = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        prediction = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        self.assertAlmostEqual(binary_iou(ground_truth, prediction), 1 / 3)

    def test_binary_iou_for_two_empty_masks(self) -> None:
        empty = np.zeros((2, 2), dtype=np.uint8)
        self.assertEqual(binary_iou(empty, empty), 1.0)

    def test_presence_precision_recall_and_false_positive_rate(self) -> None:
        summary = summarize_presence([(True, True), (True, False), (False, True), (False, False)])
        self.assertEqual(summary["true_positive"], 1)
        self.assertEqual(summary["false_negative"], 1)
        self.assertEqual(summary["false_positive"], 1)
        self.assertEqual(summary["true_negative"], 1)
        self.assertEqual(summary["precision"], 0.5)
        self.assertEqual(summary["recall"], 0.5)
        self.assertEqual(summary["false_positive_rate"], 0.5)

    def test_rasterize_polygons_filters_by_confidence(self) -> None:
        polygons = [
            np.array([[0, 0], [2, 0], [2, 2], [0, 2]]),
            np.array([[3, 3], [5, 3], [5, 5], [3, 5]]),
        ]
        mask = rasterize_polygons(polygons, [0.9, 0.2], 0.5, (6, 6))
        self.assertEqual(mask[1, 1], 255)
        self.assertEqual(mask[4, 4], 0)

    def test_threshold_selection_prioritizes_recall_then_iou(self) -> None:
        reports = [
            {"confidence": 0.25, "recall": 0.8, "mean_iou": 0.7, "false_positive_rate": 0.0},
            {"confidence": 0.10, "recall": 1.0, "mean_iou": 0.5, "false_positive_rate": 0.5},
            {"confidence": 0.05, "recall": 1.0, "mean_iou": 0.6, "false_positive_rate": 0.5},
        ]
        self.assertEqual(select_best_threshold(reports)["confidence"], 0.05)

    def test_v3_candidate_can_use_declared_station_validation_manifest(self) -> None:
        validate_evaluation_manifest(
            {
                "dataset_version": "tactile-v3-public4-station1",
                "validation_manifest_version": "station-tactile-v2",
            },
            {"dataset_version": "station-tactile-v2"},
        )
        with self.assertRaisesRegex(ValueError, "differ"):
            validate_evaluation_manifest(
                {"dataset_version": "tactile-v3-public4-station1"},
                {"dataset_version": "station-tactile-v2"},
            )

    def test_validation_samples_falls_back_to_hash_verified_export(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_id = "sample-1"
            image = np.zeros((4, 4, 3), dtype=np.uint8)
            exported = root / "validation" / f"{sample_id}.jpg"
            exported.parent.mkdir()
            self.assertTrue(cv2.imwrite(str(exported), image))

            import hashlib

            source_sha256 = hashlib.sha256(exported.read_bytes()).hexdigest()
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "samples": [
                            {
                                "sample_id": sample_id,
                                "source_path": str(root / "missing" / "source.jpg"),
                                "source_sha256": source_sha256,
                                "split": "validation",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            annotations = root / "annotations"
            annotations.mkdir()
            (annotations / f"{sample_id}.json").write_text(
                json.dumps({"tactile": []}), encoding="utf-8"
            )

            samples = validation_samples(manifest, annotations, exported.parent)

            self.assertEqual(samples[0]["source"], exported)


if __name__ == "__main__":
    unittest.main()
