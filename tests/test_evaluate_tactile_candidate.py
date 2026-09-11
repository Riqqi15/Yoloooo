from __future__ import annotations

from argparse import Namespace
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_tactile_candidate import (  # noqa: E402
    binary_iou,
    deployment_gate,
    evaluate,
    parse_args,
    rasterize_polygons,
    run,
    select_best_threshold,
    summarize_presence,
    validate_evaluation_manifest,
    validation_samples,
)


class EvaluateTactileCandidateTest(unittest.TestCase):
    def _evaluation_args(
        self, root: Path, *, include_maximum_false_positive_rate: bool = True
    ) -> Namespace:
        candidate_dir = root / "candidate"
        candidate_dir.mkdir()
        (candidate_dir / "training_config.json").write_text(
            json.dumps({"dataset_version": "test-dataset"}), encoding="utf-8"
        )
        training_manifest = root / "training-manifest.json"
        training_manifest.write_text(
            json.dumps({"dataset_version": "test-dataset"}), encoding="utf-8"
        )
        protected_manifest = root / "protected-manifest.csv"
        protected_manifest.write_text("sample_id\n", encoding="utf-8")
        args = Namespace(
            candidate_dir=candidate_dir,
            training_manifest=training_manifest,
            annotations_dir=root / "annotations",
            validation_images_dir=None,
            protected_manifest=protected_manifest,
            output=root / "evaluation-report.json",
            imgsz=640,
            confidences=[0.10],
            minimum_mean_iou=0.75,
            minimum_recall=0.90,
        )
        if include_maximum_false_positive_rate:
            args.maximum_false_positive_rate = 0.50
        return args

    def _threshold_report(self, false_positive_rate: float) -> dict[str, object]:
        false_positive = round(false_positive_rate * 100)
        true_positive = 100
        return {
            "confidence": 0.10,
            "mask_threshold": 0.5,
            "true_positive": true_positive,
            "false_negative": 0,
            "false_positive": false_positive,
            "true_negative": 100 - false_positive,
            "precision": true_positive / (true_positive + false_positive),
            "recall": 1.0,
            "false_positive_rate": false_positive_rate,
            "mean_iou": 0.80,
            "median_latency_ms": 10.0,
            "images": [],
        }

    def _run_mocked_evaluation(
        self,
        root: Path,
        protected_report: dict[str, object],
        *,
        include_maximum_false_positive_rate: bool = True,
    ) -> tuple[int, dict[str, object], dict[str, object]]:
        args = self._evaluation_args(
            root,
            include_maximum_false_positive_rate=include_maximum_false_positive_rate,
        )
        yolo_factory = Mock(return_value=object())
        ultralytics = ModuleType("ultralytics")
        ultralytics.YOLO = yolo_factory
        validate_candidate = Mock(
            return_value={
                "status": "candidate_valid",
                "candidate_dir": str(args.candidate_dir),
                "checkpoint_sha256": "candidate-sha256",
                "dataset_version": "test-dataset",
                "ultralytics_version": "8.4.138",
                "task": "segment",
                "labels": {0: "tactile_paving"},
                "warning": "Candidate integrity only; not approved for deployment.",
            }
        )
        verifier = ModuleType("verify_tactile_candidate")
        verifier.validate_candidate = validate_candidate

        with (
            patch.dict(
                sys.modules,
                {"ultralytics": ultralytics, "verify_tactile_candidate": verifier},
            ),
            patch(
                "evaluate_tactile_candidate.validation_samples",
                return_value=[{"sample_id": "validation"}],
            ),
            patch(
                "evaluate_tactile_candidate.protected_samples",
                return_value=(
                    [{"sample_id": "protected"}],
                    {"official_ready": True},
                ),
            ),
            patch(
                "evaluate_tactile_candidate.infer_samples",
                return_value=[{"sample_id": "prediction"}],
            ),
            patch(
                "evaluate_tactile_candidate.threshold_report",
                side_effect=[self._threshold_report(0.50), protected_report],
            ),
            patch(
                "evaluate_tactile_candidate.deployment_gate",
                wraps=deployment_gate,
            ) as gate_mock,
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            exit_code = run(args)

        payload = json.loads(args.output.read_text(encoding="utf-8"))
        gate_report = gate_mock.call_args.args[0]
        return exit_code, payload, gate_report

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

    def test_deployment_gate_rejects_invalid_configured_thresholds(self) -> None:
        invalid_values = (
            True,
            False,
            "0.5",
            float("nan"),
            float("inf"),
            float("-inf"),
            -0.01,
            1.01,
            10**400,
        )
        passing_thresholds = {
            "minimum_recall": 0.90,
            "minimum_mean_iou": 0.75,
            "maximum_false_positive_rate": 0.50,
        }

        for threshold_name in passing_thresholds:
            for invalid_value in invalid_values:
                with self.subTest(
                    threshold_name=threshold_name,
                    invalid_value=repr(invalid_value),
                ):
                    thresholds = {**passing_thresholds, threshold_name: invalid_value}
                    with self.assertRaisesRegex(ValueError, threshold_name):
                        deployment_gate(
                            {
                                "recall": 1.0,
                                "mean_iou": 0.80,
                                "false_positive_rate": 0.50,
                            },
                            **thresholds,
                        )

    def test_deployment_gate_rejects_each_malformed_report_metric(self) -> None:
        malformed_values = (
            None,
            True,
            False,
            "0.5",
            float("nan"),
            float("inf"),
            float("-inf"),
            -0.01,
            1.01,
            10**400,
        )

        for metric_name in ("recall", "mean_iou", "false_positive_rate"):
            for malformed_value in malformed_values:
                with self.subTest(
                    metric_name=metric_name,
                    malformed_value=repr(malformed_value),
                ):
                    report = {
                        "recall": 1.0,
                        "mean_iou": 0.80,
                        "false_positive_rate": 0.50,
                        metric_name: malformed_value,
                    }
                    gate = deployment_gate(
                        report,
                        minimum_recall=0.90,
                        minimum_mean_iou=0.75,
                        maximum_false_positive_rate=0.50,
                    )

                    self.assertFalse(gate["passed"])
                    self.assertEqual(gate["status"], "mobile_export_rejected")

    def test_rejects_invalid_deployment_threshold_cli_values(self) -> None:
        invalid_values = ("-0.01", "1.01", "nan", "inf", "-inf")

        for option in (
            "--minimum-recall",
            "--minimum-mean-iou",
            "--maximum-false-positive-rate",
        ):
            for invalid_value in invalid_values:
                with self.subTest(option=option, invalid_value=invalid_value):
                    stderr = io.StringIO()
                    with patch.object(
                        sys,
                        "argv",
                        ["evaluate_tactile_candidate.py", option, invalid_value],
                    ), patch.object(sys, "stderr", stderr):
                        with self.assertRaises(SystemExit) as raised:
                            parse_args()

                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn(option, stderr.getvalue())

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

    def test_run_rejects_protected_false_positive_rate_and_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            protected_report = self._threshold_report(0.51)

            exit_code, payload, gate_report = self._run_mocked_evaluation(
                Path(directory), protected_report
            )

        self.assertEqual(gate_report, protected_report)
        self.assertEqual(payload["protected_test"]["false_positive_rate"], 0.51)
        self.assertFalse(payload["deployment_gate"]["passed"])
        self.assertEqual(
            payload["deployment_gate"]["status"], "mobile_export_rejected"
        )
        self.assertEqual(exit_code, 2)

    def test_run_allows_protected_false_positive_rate_at_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            exit_code, payload, gate_report = self._run_mocked_evaluation(
                Path(directory), self._threshold_report(0.50)
            )

        self.assertEqual(gate_report["false_positive_rate"], 0.50)
        self.assertTrue(payload["deployment_gate"]["passed"])
        self.assertEqual(
            payload["deployment_gate"]["status"], "mobile_export_allowed"
        )
        self.assertEqual(exit_code, 0)

    def test_legacy_namespace_defaults_maximum_false_positive_rate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            exit_code, payload, _ = self._run_mocked_evaluation(
                Path(directory),
                self._threshold_report(0.50),
                include_maximum_false_positive_rate=False,
            )

        self.assertEqual(
            payload["deployment_gate"]["maximum_false_positive_rate"], 0.50
        )
        self.assertEqual(exit_code, 0)

    def test_invalid_thresholds_fail_before_loading_or_inference(self) -> None:
        for threshold_name in (
            "minimum_recall",
            "minimum_mean_iou",
            "maximum_false_positive_rate",
        ):
            for invalid_value in (float("nan"), 10**400):
                with self.subTest(
                    threshold_name=threshold_name,
                    invalid_value=repr(invalid_value),
                ):
                    with tempfile.TemporaryDirectory() as directory:
                        args = self._evaluation_args(Path(directory))
                        setattr(args, threshold_name, invalid_value)
                        yolo_factory = Mock(return_value=object())
                        ultralytics = ModuleType("ultralytics")
                        ultralytics.YOLO = yolo_factory
                        verifier = ModuleType("verify_tactile_candidate")
                        verifier.validate_candidate = Mock(
                            return_value={"status": "candidate_valid"}
                        )

                        with (
                            patch.dict(
                                sys.modules,
                                {
                                    "ultralytics": ultralytics,
                                    "verify_tactile_candidate": verifier,
                                },
                            ),
                            patch(
                                "evaluate_tactile_candidate.validation_samples",
                                return_value=[{"sample_id": "validation"}],
                            ),
                            patch(
                                "evaluate_tactile_candidate.protected_samples",
                                return_value=(
                                    [{"sample_id": "protected"}],
                                    {"official_ready": True},
                                ),
                            ) as protected_mock,
                            patch(
                                "evaluate_tactile_candidate.infer_samples",
                                return_value=[{"sample_id": "prediction"}],
                            ) as infer_mock,
                            patch(
                                "evaluate_tactile_candidate.threshold_report",
                                side_effect=[
                                    self._threshold_report(0.50),
                                    self._threshold_report(0.50),
                                ],
                            ),
                        ):
                            with self.assertRaisesRegex(ValueError, threshold_name):
                                evaluate(args)

                        yolo_factory.assert_not_called()
                        protected_mock.assert_not_called()
                        infer_mock.assert_not_called()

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
