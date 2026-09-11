from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_tactile_v3 import (  # noqa: E402
    ULTRALYTICS_VERSION,
    build_training_config,
    parse_args,
    train,
)


class TrainTactileV3Test(unittest.TestCase):
    def test_builds_pinned_non_overwriting_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.yaml"
            checkpoint = root / "models" / "guidetwsi" / "yolo11n_tactile.pt"
            dataset.write_text("names:\n  0: tactile_paving\n", encoding="utf-8")
            (root / "export_manifest.json").write_text(
                json.dumps({"dataset_version": "tactile-v3-public4-station1"}),
                encoding="utf-8",
            )
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            config = build_training_config(
                dataset, checkpoint, root / "runs", "tactile-v3-public4-station1"
            )
            self.assertEqual(config["seed"], 42)
            self.assertEqual(config["imgsz"], 640)
            self.assertEqual(config["patience"], 15)
            self.assertEqual(config["init_checkpoint"], str(checkpoint.resolve()))
            self.assertEqual(config["dataset_version"], "tactile-v3-public4-station1")

    def test_records_explicit_training_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.yaml"
            checkpoint = root / "models" / "guidetwsi" / "yolo11n_tactile.pt"
            runs = root / "runs"
            dataset.write_text("names:\n  0: tactile_paving\n", encoding="utf-8")
            (root / "export_manifest.json").write_text(
                json.dumps({"dataset_version": "tactile-v3-public4-station1"}),
                encoding="utf-8",
            )
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")

            config = build_training_config(
                dataset, checkpoint, runs, "candidate", imgsz=960
            )

            self.assertEqual(config["imgsz"], 960)

    def test_rejects_invalid_training_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.yaml"
            checkpoint = root / "models" / "guidetwsi" / "yolo11n_tactile.pt"
            dataset.write_text("names:\n  0: tactile_paving\n", encoding="utf-8")
            (root / "export_manifest.json").write_text(
                json.dumps({"dataset_version": "tactile-v3-public4-station1"}),
                encoding="utf-8",
            )
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")

            for imgsz in (True, 640.5, float("nan"), float("inf"), 0, -1):
                with self.subTest(imgsz=repr(imgsz)):
                    with self.assertRaisesRegex(
                        ValueError, "^imgsz must be a positive integer$"
                    ):
                        build_training_config(
                            dataset,
                            checkpoint,
                            root / "runs",
                            "candidate",
                            imgsz=imgsz,
                        )

    def test_parses_training_resolution_cli_option(self) -> None:
        required_args = [
            "train_tactile_v3.py",
            "--dataset",
            "dataset.yaml",
            "--run-name",
            "candidate",
        ]
        with patch.object(sys, "argv", required_args):
            self.assertEqual(parse_args().imgsz, 640)
        with patch.object(sys, "argv", [*required_args, "--imgsz", "960"]):
            self.assertEqual(parse_args().imgsz, 960)

    def test_rejects_invalid_training_resolution_cli_values(self) -> None:
        required_args = [
            "train_tactile_v3.py",
            "--dataset",
            "dataset.yaml",
            "--run-name",
            "candidate",
        ]
        for imgsz in ("0", "640.5"):
            with self.subTest(imgsz=imgsz):
                stderr = io.StringIO()
                with patch.object(
                    sys, "argv", [*required_args, "--imgsz", imgsz]
                ), patch.object(sys, "stderr", stderr):
                    with self.assertRaises(SystemExit) as raised:
                        parse_args()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("--imgsz", stderr.getvalue())

    def test_trains_and_records_explicit_training_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.yaml"
            checkpoint = root / "models" / "guidetwsi" / "yolo11n_tactile.pt"
            dataset.write_text("names:\n  0: tactile_paving\n", encoding="utf-8")
            (root / "export_manifest.json").write_text(
                json.dumps({"dataset_version": "tactile-v3-public4-station1"}),
                encoding="utf-8",
            )
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            config = build_training_config(
                dataset, checkpoint, root / "runs", "candidate", imgsz=960
            )

            best = root / "training" / "best.pt"
            best.parent.mkdir()
            best.write_bytes(b"trained checkpoint")
            model = Mock()
            model.trainer = SimpleNamespace(best=best)
            model.train.return_value = SimpleNamespace(
                results_dict={"metrics/mAP50(B)": 0.5}
            )
            ultralytics = ModuleType("ultralytics")
            ultralytics.__version__ = ULTRALYTICS_VERSION
            ultralytics.YOLO = Mock(return_value=model)

            with patch.dict(sys.modules, {"ultralytics": ultralytics}), patch(
                "train_tactile_v3.subprocess.run",
                return_value=SimpleNamespace(stdout="ultralytics==8.4.138\n"),
            ):
                candidate_dir = train(config, root / "candidates")

            training_imgsz = model.train.call_args.kwargs["imgsz"]
            self.assertEqual(training_imgsz, 960)
            self.assertIs(type(training_imgsz), int)
            recorded_config = json.loads(
                (candidate_dir / "training_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(recorded_config["imgsz"], 960)
            self.assertIs(type(recorded_config["imgsz"]), int)

    def test_rejects_v2_checkpoint_and_existing_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.yaml"
            checkpoint = root / "artifacts" / "candidates" / "tactile-one-class-v2" / "best.pt"
            dataset.write_text("x", encoding="utf-8")
            (root / "export_manifest.json").write_text(
                json.dumps({"dataset_version": "tactile-v3-public4-station1"}),
                encoding="utf-8",
            )
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"v2")
            with self.assertRaisesRegex(ValueError, "GuideTWSI"):
                build_training_config(dataset, checkpoint, root / "runs", "run")

            guide = root / "models" / "guidetwsi" / "yolo11n_tactile.pt"
            guide.parent.mkdir(parents=True)
            guide.write_bytes(b"guide")
            (root / "runs" / "run").mkdir(parents=True)
            with self.assertRaisesRegex(FileExistsError, "run output"):
                build_training_config(dataset, guide, root / "runs", "run")


if __name__ == "__main__":
    unittest.main()
