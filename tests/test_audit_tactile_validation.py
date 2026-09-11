from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_tactile_validation as audit_module  # noqa: E402
from audit_tactile_validation import (  # noqa: E402
    audit,
    boundary_f1,
    build_audit_row,
    failure_flags,
    write_audit_outputs,
    write_report,
)


class AuditTactileValidationTest(unittest.TestCase):
    def _workflow_fixture(
        self,
        root: Path,
    ) -> tuple[argparse.Namespace, dict[str, object], list[dict[str, object]]]:
        candidate_dir = root / "artifacts" / "candidates" / "candidate"
        manifests_dir = root / "data" / "training" / "manifests"
        annotations_dir = root / "data" / "training" / "annotations" / "fixture"
        datasets_dir = root / "artifacts" / "datasets"
        validation_images_dir = datasets_dir / "fixture" / "images" / "val"
        for directory in (
            candidate_dir,
            manifests_dir,
            annotations_dir,
            validation_images_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        training_manifest = manifests_dir / "fixture.json"
        training_manifest.write_text(
            json.dumps({"dataset_version": "fixture"}),
            encoding="utf-8",
        )
        (candidate_dir / "training_config.json").write_text(
            json.dumps({"validation_manifest_version": "fixture"}),
            encoding="utf-8",
        )

        polygons = {
            "sample-a": np.array(
                [[36, 36], [44, 36], [44, 44], [36, 44]],
                dtype=np.float32,
            ),
            "sample-b": np.array(
                [[2, 36], [10, 36], [10, 44], [2, 44]],
                dtype=np.float32,
            ),
            "sample-c": np.array(
                [[20, 36], [28, 36], [28, 44], [20, 44]],
                dtype=np.float32,
            ),
        }
        scores = {"sample-a": 0.9, "sample-b": 0.4, "sample-c": 0.6}
        samples = []
        for sample_id in ("sample-b", "sample-c", "sample-a"):
            source = validation_images_dir / f"{sample_id}.png"
            self.assertTrue(
                cv2.imwrite(
                    str(source),
                    np.full((48, 48, 3), 40, dtype=np.uint8),
                )
            )
            ground_truth = np.zeros((48, 48), dtype=np.uint8)
            if sample_id != "sample-c":
                cv2.fillPoly(ground_truth, [polygons["sample-a"].astype(np.int32)], 255)
            samples.append(
                {
                    "sample_id": sample_id,
                    "source": source,
                    "ground_truth": ground_truth,
                }
            )

        def fake_inference(
            model: object,
            ordered_samples: list[dict[str, object]],
            imgsz: int,
            min_confidence: float,
        ) -> list[dict[str, object]]:
            self.assertIs(model, fake_model)
            self.assertEqual(imgsz, 640)
            self.assertEqual(min_confidence, 0.2)
            predictions = []
            for sample in reversed(ordered_samples):
                sample_id = str(sample["sample_id"])
                predictions.append(
                    {
                        **sample,
                        "polygons": [polygons[sample_id]],
                        "scores": [scores[sample_id]],
                        "latency_ms": 1.0,
                    }
                )
            return predictions

        fake_model = object()
        args = argparse.Namespace(
            candidate_dir=candidate_dir,
            training_manifest=training_manifest,
            annotations_dir=annotations_dir,
            validation_images_dir=validation_images_dir,
            output_dir=root / "runs" / "audit",
            imgsz=640,
            confidences=[0.2, 0.8],
        )
        dependencies = {
            "candidate_validator": lambda path: {"status": "candidate_valid"},
            "model_loader": lambda path: fake_model,
            "sample_loader": lambda manifest, annotations, images: list(samples),
            "inference": fake_inference,
        }
        return args, dependencies, samples

    def _audit_roots(self, root: Path) -> tuple[object, object, object]:
        return (
            patch.object(
                audit_module,
                "TRAINING_MANIFESTS_DIR",
                root / "data" / "training" / "manifests",
            ),
            patch.object(
                audit_module,
                "TRAINING_ANNOTATIONS_DIR",
                root / "data" / "training" / "annotations",
            ),
            patch.object(
                audit_module,
                "VALIDATION_DATASETS_DIR",
                root / "artifacts" / "datasets",
            ),
        )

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

    def test_write_report_rejects_non_finite_values_without_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            output = Path(temporary_dir) / "report.json"

            with self.assertRaisesRegex(ValueError, "Out of range float"):
                write_report(output, {"mean_iou": float("nan")})

            self.assertFalse(output.exists())

    def test_external_validation_source_is_rejected_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            args, dependencies, samples = self._workflow_fixture(root)
            external_source = root / "external.png"
            self.assertTrue(
                cv2.imwrite(
                    str(external_source),
                    np.zeros((48, 48, 3), dtype=np.uint8),
                )
            )
            samples[0]["source"] = external_source
            inference = Mock(side_effect=AssertionError("inference must not run"))
            dependencies["inference"] = inference

            manifests_patch, annotations_patch, datasets_patch = self._audit_roots(root)
            with manifests_patch, annotations_patch, datasets_patch:
                with self.assertRaisesRegex(
                    ValueError,
                    "validation source must be within validation images directory",
                ):
                    audit(args, **dependencies)

            inference.assert_not_called()

    def test_duplicate_sample_ids_are_rejected_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            args, dependencies, samples = self._workflow_fixture(root)
            samples[1]["sample_id"] = samples[0]["sample_id"]
            inference = Mock(side_effect=AssertionError("inference must not run"))
            dependencies["inference"] = inference

            manifests_patch, annotations_patch, datasets_patch = self._audit_roots(root)
            with manifests_patch, annotations_patch, datasets_patch:
                with self.assertRaisesRegex(ValueError, "duplicate sample ID"):
                    audit(args, **dependencies)

            inference.assert_not_called()

    def test_unsafe_sample_ids_are_rejected_before_inference(self) -> None:
        unsafe_ids = ("../escape", "nested/sample", "sample..name")
        for unsafe_id in unsafe_ids:
            with self.subTest(sample_id=unsafe_id):
                with tempfile.TemporaryDirectory() as temporary_dir:
                    root = Path(temporary_dir)
                    args, dependencies, samples = self._workflow_fixture(root)
                    samples[0]["sample_id"] = unsafe_id
                    inference = Mock(
                        side_effect=AssertionError("inference must not run")
                    )
                    dependencies["inference"] = inference

                    patches = self._audit_roots(root)
                    with patches[0], patches[1], patches[2]:
                        with self.assertRaisesRegex(ValueError, "unsafe sample ID"):
                            audit(args, **dependencies)

                    inference.assert_not_called()

    def test_write_outputs_refuses_existing_final_directory_before_writes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            output_dir = Path(temporary_dir) / "audit"
            output_dir.mkdir()
            marker = output_dir / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            overlay_writer = Mock()

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                write_audit_outputs(
                    output_dir,
                    {},
                    [],
                    overlay_writer=overlay_writer,
                )

            overlay_writer.assert_not_called()
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_write_outputs_cleans_staging_after_write_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            args, dependencies, _ = self._workflow_fixture(root)
            manifests_patch, annotations_patch, datasets_patch = self._audit_roots(root)
            with manifests_patch, annotations_patch, datasets_patch:
                payload, overlay_inputs = audit(args, **dependencies)
            untouched = args.output_dir.parent / "untouched"
            untouched.mkdir(parents=True)
            marker = untouched / "keep.txt"
            marker.write_text("keep", encoding="utf-8")

            def fail_overlay_write(output: Path, overlay: np.ndarray) -> None:
                self.assertIn(".audit.staging-", output.as_posix())
                raise RuntimeError("injected overlay failure")

            with self.assertRaisesRegex(RuntimeError, "injected overlay failure"):
                write_audit_outputs(
                    args.output_dir,
                    payload,
                    overlay_inputs,
                    overlay_writer=fail_overlay_write,
                )

            self.assertFalse(args.output_dir.exists())
            self.assertEqual(list(args.output_dir.parent.glob(".audit.staging-*")), [])
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_validation_workflow_writes_consistent_reports_and_overlays(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            args, dependencies, _ = self._workflow_fixture(root)
            manifests_patch, annotations_patch, datasets_patch = self._audit_roots(root)
            with manifests_patch, annotations_patch, datasets_patch:
                with redirect_stdout(io.StringIO()):
                    status = audit_module.run(args, **dependencies)

            self.assertEqual(status, 0)
            report = json.loads(
                (args.output_dir / "report.json").read_text(encoding="utf-8")
            )
            with (args.output_dir / "report.csv").open(
                encoding="utf-8", newline=""
            ) as csv_file:
                csv_rows = list(csv.DictReader(csv_file))

            expected_ids = ["sample-a", "sample-b", "sample-c"]
            self.assertEqual(report["selected_threshold"]["confidence"], 0.2)
            self.assertEqual(
                [row["sample_id"] for row in report["images"]],
                expected_ids,
            )
            self.assertEqual([row["sample_id"] for row in csv_rows], expected_ids)
            for json_row, csv_row in zip(report["images"], csv_rows):
                self.assertEqual(csv_row["flags"], ";".join(json_row["flags"]))
                self.assertEqual(csv_row["overlay"], json_row["overlay"])
                self.assertEqual(
                    float(csv_row["boundary_f1"]),
                    json_row["boundary_f1"],
                )
                self.assertEqual(
                    float(csv_row["confidence"]),
                    json_row["confidence"],
                )
                self.assertEqual(
                    float(csv_row["selected_confidence"]),
                    json_row["selected_confidence"],
                )
                if json_row["iou"] is None:
                    self.assertEqual(csv_row["iou"], "")
                else:
                    self.assertEqual(float(csv_row["iou"]), json_row["iou"])
            rows = {row["sample_id"]: row for row in report["images"]}
            self.assertEqual(rows["sample-a"]["iou"], 1.0)
            self.assertEqual(rows["sample-a"]["flags"], [])
            self.assertEqual(rows["sample-b"]["iou"], 0.0)
            self.assertEqual(rows["sample-b"]["flags"], ["low_iou"])
            self.assertEqual(rows["sample-c"]["flags"], ["false_positive"])

            overlay_paths = sorted((args.output_dir / "overlays").glob("*.png"))
            self.assertEqual(len(overlay_paths), 3)
            overlay = cv2.imread(str(args.output_dir / rows["sample-a"]["overlay"]))
            self.assertIsNotNone(overlay)
            assert overlay is not None
            self.assertEqual(overlay.shape, (160, 144, 3))
            ground_truth_pixel = overlay[152, 48 + 40]
            prediction_pixel = overlay[152, 96 + 40]
            self.assertGreater(
                int(ground_truth_pixel[1]),
                int(ground_truth_pixel[0]) + int(ground_truth_pixel[2]),
            )
            self.assertGreater(
                int(prediction_pixel[0]) + int(prediction_pixel[2]),
                int(prediction_pixel[1]) * 2,
            )
            self.assertEqual(list(args.output_dir.parent.glob(".audit.staging-*")), [])

    def test_main_returns_failure_for_run_error(self) -> None:
        error_output = io.StringIO()
        with (
            patch.object(audit_module, "parse_args", return_value=object()),
            patch.object(
                audit_module,
                "run",
                side_effect=RuntimeError("injected write failure"),
            ),
            redirect_stderr(error_output),
        ):
            status = audit_module.main()

        self.assertEqual(status, 1)
        self.assertIn("STOP_FAILURE: injected write failure", error_output.getvalue())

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
