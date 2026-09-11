from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_tactile_v3_dataset as builder  # noqa: E402
from model_manifest import sha256_file  # noqa: E402

build_dataset = builder.build_dataset


class BuildTactileV3DatasetTest(unittest.TestCase):
    EXCLUDED_TROLLEY_SOURCE = "commons_19822898_Paris_Est_caddie_sur_un_quai"

    def write_pair(self, image: Path, label: Path, content: bytes) -> None:
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(content)
        label.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9\n", encoding="utf-8")

    def make_fixture(self, root: Path) -> tuple[Path, Path, Path]:
        cache = root / "cache"
        public_samples = []
        for index in range(10):
            image = cache / "images" / f"p{index}.jpg"
            label = cache / "labels" / f"p{index}.txt"
            self.write_pair(image, label, f"public-{index}".encode())
            public_samples.append(
                {
                    "sample_id": sha256_file(image),
                    "image_cache_key": f"images/p{index}.jpg",
                    "image_sha256": sha256_file(image),
                    "label_cache_key": f"labels/p{index}.txt",
                    "label_sha256": sha256_file(label),
                }
            )
        public_manifest = root / "public.json"
        public_manifest.write_text(
            json.dumps({"dataset_version": "public-v1", "samples": public_samples}),
            encoding="utf-8",
        )
        station = root / "station"
        for index in range(2):
            self.write_pair(
                station / "images" / "train" / f"s{index}.jpg",
                station / "labels" / "train" / f"s{index}.txt",
                f"station-{index}".encode(),
            )
        self.write_pair(
            station / "images" / "val" / "v.jpg",
            station / "labels" / "val" / "v.txt",
            b"validation",
        )
        return public_manifest, cache, station

    def test_builds_exact_ratio_and_keeps_validation_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)

            report = build_dataset(
                public_manifest,
                cache,
                station,
                root / "output",
                public_to_station=4,
                public_validation_count=2,
            )
            self.assertEqual(report["summary"]["train_public"], 8)
            self.assertEqual(report["summary"]["train_station"], 2)
            self.assertEqual(report["summary"]["validation_public"], 2)
            self.assertEqual(report["summary"]["validation_station"], 1)
            self.assertEqual(report["dataset_version"], "tactile-v3-public4-station1")
            self.assertEqual(
                report["excluded_source_policy"],
                "source registry exclusions preserved",
            )
            self.assertFalse(
                any(
                    self.EXCLUDED_TROLLEY_SOURCE in json.dumps(record)
                    for record in report["samples"]
                )
            )
            self.assertFalse((root / "output" / "images" / "test").exists())
            self.assertTrue((root / "output" / "dataset.yaml").is_file())
            self.assertFalse(
                any(
                    self.EXCLUDED_TROLLEY_SOURCE in path.name
                    for path in (root / "output" / "images").rglob("*")
                )
            )
            exported_station = next(
                (root / "output" / "images" / "train").glob("station-*.jpg")
            )
            source_station = (
                station
                / "images"
                / "train"
                / f"{exported_station.stem.split('-')[-1]}.jpg"
            )
            self.assertFalse(exported_station.samefile(source_station))

    def test_preserves_public_two_to_station_one_mix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            report = build_dataset(
                public_manifest,
                cache,
                station,
                root / "output",
                public_to_station=2,
                public_validation_count=2,
            )

            self.assertEqual(report["dataset_version"], "tactile-v3-public2-station1")
            self.assertEqual(report["summary"]["train_public"], 8)
            self.assertEqual(report["summary"]["train_station"], 4)

    def test_builds_public_one_to_station_one_mix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            report = build_dataset(
                public_manifest,
                cache,
                station,
                root / "output",
                public_to_station=1,
                public_validation_count=2,
                dataset_version="tactile-v4-public1-station1-datafirst",
            )
            self.assertEqual(
                report["dataset_version"],
                "tactile-v4-public1-station1-datafirst",
            )
            self.assertEqual(report["summary"]["train_public"], 8)
            self.assertEqual(report["summary"]["train_station"], 8)

    def test_uses_provided_dataset_version_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            report = build_dataset(
                public_manifest,
                cache,
                station,
                root / "output",
                public_to_station=4,
                public_validation_count=2,
                dataset_version="",
            )

            self.assertEqual(report["dataset_version"], "")

    def test_rejects_image_hash_present_in_protected_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            baseline = build_dataset(
                public_manifest,
                cache,
                station,
                root / "baseline",
                public_to_station=1,
                public_validation_count=2,
            )
            public_train = next(
                record["sample_id"]
                for record in baseline["samples"]
                if record["source"] == "public" and record["split"] == "train"
            )
            public_validation = next(
                record["sample_id"]
                for record in baseline["samples"]
                if record["source"] == "public" and record["split"] == "val"
            )
            station_train = next(
                record["sample_id"]
                for record in baseline["samples"]
                if record["source"] == "station" and record["split"] == "train"
            )
            protected_by_location = {
                "public train": public_train,
                "public validation": public_validation,
                "station train": sha256_file(
                    station / "images" / "train" / f"{station_train}.jpg"
                ),
                "station validation": sha256_file(
                    station / "images" / "val" / "v.jpg"
                ),
            }

            for location, protected_hash in protected_by_location.items():
                with self.subTest(location=location):
                    output = root / f"output-{location.replace(' ', '-')}"
                    with self.assertRaisesRegex(ValueError, "protected sample"):
                        build_dataset(
                            public_manifest,
                            cache,
                            station,
                            output,
                            public_to_station=1,
                            public_validation_count=2,
                            protected_hashes={protected_hash},
                        )
                    self.assertFalse(output.exists())

    def test_loads_protected_hashes_without_reading_protected_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protected_hash = "a" * 64
            manifest = root / "protected.csv"
            manifest.write_text(
                "source_sha256,source_path\n"
                f"{protected_hash},{root / 'must-not-be-read.jpg'}\n",
                encoding="utf-8",
            )

            self.assertEqual(
                builder._load_protected_hashes(manifest),
                {protected_hash},
            )

    def test_rejects_malformed_protected_manifests(self) -> None:
        malformed_manifests = {
            "missing hash header": "sample_id\nexample\n",
            "empty manifest": "source_sha256\n",
            "empty hash": "source_sha256,source_path\n,ignored.jpg\n",
            "invalid hash": "source_sha256\nnot-a-sha256\n",
            "whitespace hash": f"source_sha256\n {'a' * 64}\n",
            "duplicate header": f"source_sha256,source_sha256\n{'a' * 64},{'b' * 64}\n",
            "extra cell": f"source_sha256\n{'a' * 64},unexpected\n",
        }
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "protected.csv"
            for description, content in malformed_manifests.items():
                with self.subTest(description=description):
                    manifest.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        builder._load_protected_hashes(manifest)

    def test_cli_loads_protected_manifest_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            protected_manifest = root / "protected.csv"
            protected_manifest.write_text(
                "source_sha256,source_path\n"
                f"{sha256_file(station / 'images' / 'train' / 's0.jpg')},"
                f"{root / 'must-not-be-read.jpg'}\n",
                encoding="utf-8",
            )
            output = root / "output"
            stderr = io.StringIO()
            argv = [
                "build_tactile_v3_dataset.py",
                "--public-manifest",
                str(public_manifest),
                "--public-cache",
                str(cache),
                "--station-root",
                str(station),
                "--output-root",
                str(output),
                "--manifest-output",
                str(root / "export.json"),
                "--public-to-station",
                "1",
                "--public-validation-count",
                "2",
                "--dataset-version",
                "tactile-v4-public1-station1-datafirst",
                "--protected-manifest",
                str(protected_manifest),
            ]

            with patch.object(sys, "argv", argv), redirect_stderr(stderr):
                result = builder.main()

            self.assertEqual(result, 1)
            self.assertIn("protected sample", stderr.getvalue())
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
