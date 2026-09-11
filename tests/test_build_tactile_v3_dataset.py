from __future__ import annotations

import io
import json
import os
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
        station = root / "station-artifact" / "tactile"
        station.parent.mkdir(parents=True, exist_ok=True)
        (station.parent / "export_manifest.json").write_text(
            json.dumps({"dataset_version": "station-tactile-v2"}),
            encoding="utf-8",
        )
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

    def cli_argv(
        self,
        public_manifest: Path,
        cache: Path,
        station: Path,
        output: Path,
        manifest_output: Path,
    ) -> list[str]:
        return [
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
            str(manifest_output),
            "--public-to-station",
            "1",
            "--public-validation-count",
            "2",
            "--dataset-version",
            "tactile-v4-public1-station1-datafirst",
        ]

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
            self.assertFalse((root / "output" / "images" / "test").exists())
            self.assertTrue((root / "output" / "dataset.yaml").is_file())
            self.assertEqual(report["summary"]["train_station_unique"], 2)
            self.assertEqual(report["summary"]["train_station_oversampled"], 0)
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
            self.assertEqual(report["summary"]["train_station_unique"], 2)
            self.assertEqual(report["summary"]["train_station_oversampled"], 2)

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
            self.assertEqual(report["summary"]["train_station_unique"], 2)
            self.assertEqual(report["summary"]["train_station_oversampled"], 6)
            station_records = [
                record
                for record in report["samples"]
                if record["source"] == "station" and record["split"] == "train"
            ]
            self.assertTrue(
                all(
                    builder.SHA256_PATTERN.fullmatch(record["source_sha256"])
                    for record in report["samples"]
                )
            )
            self.assertEqual(
                len({record["source_sha256"] for record in station_records}),
                2,
            )

    def test_rejects_excluded_trolley_candidates_before_copy(self) -> None:
        for source in ("public", "station"):
            with self.subTest(source=source):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    public_manifest, cache, station = self.make_fixture(root)
                    if source == "public":
                        image = (
                            cache
                            / "images"
                            / f"{self.EXCLUDED_TROLLEY_SOURCE}.jpg"
                        )
                        label = (
                            cache
                            / "labels"
                            / f"{self.EXCLUDED_TROLLEY_SOURCE}.txt"
                        )
                        self.write_pair(image, label, b"synthetic-excluded-public")
                        manifest = json.loads(
                            public_manifest.read_text(encoding="utf-8")
                        )
                        manifest["samples"].append(
                            {
                                "sample_id": sha256_file(image),
                                "image_cache_key": f"images/{image.name}",
                                "image_sha256": sha256_file(image),
                                "label_cache_key": f"labels/{label.name}",
                                "label_sha256": sha256_file(label),
                                "source_path": self.EXCLUDED_TROLLEY_SOURCE,
                            }
                        )
                        public_manifest.write_text(
                            json.dumps(manifest), encoding="utf-8"
                        )
                    else:
                        self.write_pair(
                            station
                            / "images"
                            / "train"
                            / f"{self.EXCLUDED_TROLLEY_SOURCE}.jpg",
                            station
                            / "labels"
                            / "train"
                            / f"{self.EXCLUDED_TROLLEY_SOURCE}.txt",
                            b"synthetic-excluded-station",
                        )
                    output = root / "output"

                    with patch.object(builder, "_copy") as copy:
                        with self.assertRaisesRegex(ValueError, "excluded source"):
                            build_dataset(
                                public_manifest,
                                cache,
                                station,
                                output,
                                public_to_station=4,
                                public_validation_count=2,
                            )

                    copy.assert_not_called()
                    self.assertFalse(output.exists())

    def test_rejects_duplicate_source_hashes_before_copy(self) -> None:
        for source in ("public", "station"):
            with self.subTest(source=source):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    public_manifest, cache, station = self.make_fixture(root)
                    if source == "public":
                        manifest = json.loads(
                            public_manifest.read_text(encoding="utf-8")
                        )
                        duplicate = dict(manifest["samples"][0])
                        duplicate["sample_id"] = "duplicate-public-sample"
                        manifest["samples"].append(duplicate)
                        public_manifest.write_text(
                            json.dumps(manifest), encoding="utf-8"
                        )
                    else:
                        self.write_pair(
                            station / "images" / "train" / "s2.jpg",
                            station / "labels" / "train" / "s2.txt",
                            b"station-0",
                        )
                    output = root / "output"

                    with patch.object(builder, "_copy") as copy:
                        with self.assertRaisesRegex(ValueError, "duplicate"):
                            build_dataset(
                                public_manifest,
                                cache,
                                station,
                                output,
                                public_to_station=4,
                                public_validation_count=2,
                            )

                    copy.assert_not_called()
                    self.assertFalse(output.exists())

    def test_rejects_public_station_content_shared_across_splits(self) -> None:
        split_pairs = (
            ("train", "val", "v.jpg"),
            ("val", "train", "s0.jpg"),
        )
        for public_split, station_split, station_name in split_pairs:
            with self.subTest(
                public_split=public_split,
                station_split=station_split,
            ):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    public_manifest, cache, station = self.make_fixture(root)
                    baseline = build_dataset(
                        public_manifest,
                        cache,
                        station,
                        root / "baseline",
                        public_to_station=4,
                        public_validation_count=2,
                    )
                    sample_id = next(
                        record["sample_id"]
                        for record in baseline["samples"]
                        if record["source"] == "public"
                        and record["split"] == public_split
                    )
                    manifest = json.loads(
                        public_manifest.read_text(encoding="utf-8")
                    )
                    sample = next(
                        row for row in manifest["samples"] if row["sample_id"] == sample_id
                    )
                    public_image = cache / sample["image_cache_key"]
                    station_image = station / "images" / station_split / station_name
                    station_image.write_bytes(public_image.read_bytes())
                    output = root / "output"

                    with patch.object(builder, "_copy") as copy:
                        with self.assertRaisesRegex(ValueError, "train and validation"):
                            build_dataset(
                                public_manifest,
                                cache,
                                station,
                                output,
                                public_to_station=4,
                                public_validation_count=2,
                            )

                    copy.assert_not_called()
                    self.assertFalse(output.exists())

    def assert_same_split_cross_source_duplicate_rejected(
        self, public_split: str, station_name: str
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            baseline = build_dataset(
                public_manifest,
                cache,
                station,
                root / "baseline",
                public_to_station=4,
                public_validation_count=2,
            )
            sample_id = next(
                record["sample_id"]
                for record in baseline["samples"]
                if record["source"] == "public" and record["split"] == public_split
            )
            manifest = json.loads(public_manifest.read_text(encoding="utf-8"))
            sample = next(
                row for row in manifest["samples"] if row["sample_id"] == sample_id
            )
            public_image = cache / sample["image_cache_key"]
            station_image = station / "images" / public_split / station_name
            station_image.write_bytes(public_image.read_bytes())
            output = root / "output"

            with patch.object(builder, "_copy") as copy:
                with self.assertRaisesRegex(ValueError, "public and station"):
                    build_dataset(
                        public_manifest,
                        cache,
                        station,
                        output,
                        public_to_station=4,
                        public_validation_count=2,
                    )

            copy.assert_not_called()
            self.assertFalse(output.exists())

    def test_rejects_public_station_train_duplicate_before_copy(self) -> None:
        self.assert_same_split_cross_source_duplicate_rejected("train", "s0.jpg")

    def test_rejects_public_station_validation_duplicate_before_copy(self) -> None:
        self.assert_same_split_cross_source_duplicate_rejected("val", "v.jpg")

    def test_rejects_station_content_shared_across_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            station_train = station / "images" / "train" / "s0.jpg"
            station_validation = station / "images" / "val" / "v.jpg"
            station_validation.write_bytes(station_train.read_bytes())
            output = root / "output"

            with patch.object(builder, "_copy") as copy:
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    build_dataset(
                        public_manifest,
                        cache,
                        station,
                        output,
                        public_to_station=4,
                        public_validation_count=2,
                    )

            copy.assert_not_called()
            self.assertFalse(output.exists())

    def test_verifies_all_labels_before_copy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            baseline = build_dataset(
                public_manifest,
                cache,
                station,
                root / "baseline",
                public_to_station=4,
                public_validation_count=2,
            )
            sample_id = next(
                record["sample_id"]
                for record in reversed(baseline["samples"])
                if record["source"] == "public"
            )
            manifest = json.loads(public_manifest.read_text(encoding="utf-8"))
            sample = next(
                row for row in manifest["samples"] if row["sample_id"] == sample_id
            )
            (cache / sample["label_cache_key"]).write_text(
                "corrupted label\n", encoding="utf-8"
            )
            output = root / "output"

            with patch.object(builder, "_copy") as copy:
                with self.assertRaisesRegex(ValueError, "public label hash mismatch"):
                    build_dataset(
                        public_manifest,
                        cache,
                        station,
                        output,
                        public_to_station=4,
                        public_validation_count=2,
                    )

            copy.assert_not_called()
            self.assertFalse(output.exists())

    def test_publishes_dataset_from_owned_sibling_staging_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            output = root / "output"
            original_copy = builder._copy
            copy_targets: list[Path] = []

            def record_copy(source: Path, target: Path) -> None:
                copy_targets.append(target)
                original_copy(source, target)

            with patch.object(builder, "_copy", side_effect=record_copy):
                build_dataset(
                    public_manifest,
                    cache,
                    station,
                    output,
                    public_to_station=4,
                    public_validation_count=2,
                )

            staging_roots = {
                parent
                for target in copy_targets
                for parent in target.parents
                if parent.parent == output.parent
                and parent.name.startswith(f".{output.name}.staging-")
            }
            self.assertEqual(len(staging_roots), 1)
            self.assertTrue(output.is_dir())
            self.assertFalse(next(iter(staging_roots)).exists())

    def test_interrupt_during_publish_cleans_owned_staging(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            output = root / "output"

            with patch.object(builder, "_copy", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    build_dataset(
                        public_manifest,
                        cache,
                        station,
                        output,
                        public_to_station=4,
                        public_validation_count=2,
                    )

            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob(f".{output.name}.staging-*")), [])

    def test_write_failure_cleans_owned_staging(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            output = root / "output"
            original_copy = builder._copy
            original_write_text = Path.write_text
            copy_targets: list[Path] = []

            def record_copy(source: Path, target: Path) -> None:
                copy_targets.append(target)
                original_copy(source, target)

            def fail_export_manifest(
                path: Path, data: str, *args: object, **kwargs: object
            ) -> int:
                if path.name == "export_manifest.json":
                    raise OSError("synthetic export failure")
                return original_write_text(path, data, *args, **kwargs)

            with (
                patch.object(builder, "_copy", side_effect=record_copy),
                patch.object(Path, "write_text", new=fail_export_manifest),
            ):
                with self.assertRaisesRegex(OSError, "synthetic export failure"):
                    build_dataset(
                        public_manifest,
                        cache,
                        station,
                        output,
                        public_to_station=4,
                        public_validation_count=2,
                    )

            self.assertTrue(copy_targets)
            self.assertTrue(all(output not in target.parents for target in copy_targets))
            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob(f".{output.name}.staging-*")), [])

    def test_preexisting_output_is_never_deleted_or_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            output = root / "output"
            output.mkdir()
            sentinel = output / "sentinel.txt"
            sentinel.write_text("keep", encoding="utf-8")

            with patch.object(builder, "_copy") as copy:
                with self.assertRaises(FileExistsError):
                    build_dataset(
                        public_manifest,
                        cache,
                        station,
                        output,
                        public_to_station=4,
                        public_validation_count=2,
                    )

            copy.assert_not_called()
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_selection_and_output_order_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            first_output = root / "first"
            second_output = root / "second"

            first = build_dataset(
                public_manifest,
                cache,
                station,
                first_output,
                public_to_station=1,
                public_validation_count=2,
                seed=17,
            )
            second = build_dataset(
                public_manifest,
                cache,
                station,
                second_output,
                public_to_station=1,
                public_validation_count=2,
                seed=17,
            )

            self.assertEqual(first["samples"], second["samples"])
            first_images = sorted(
                path.relative_to(first_output).as_posix()
                for path in (first_output / "images").rglob("*")
                if path.is_file()
            )
            second_images = sorted(
                path.relative_to(second_output).as_posix()
                for path in (second_output / "images").rglob("*")
                if path.is_file()
            )
            self.assertEqual(first_images, second_images)

    def test_uses_provided_dataset_version_exactly(self) -> None:
        for dataset_version in ("", " \t", "tactile-v4-explicit"):
            with self.subTest(dataset_version=dataset_version):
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
                        dataset_version=dataset_version,
                    )

                    self.assertEqual(report["dataset_version"], dataset_version)

    def test_uses_authoritative_station_dataset_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            (station.parent / "export_manifest.json").write_text(
                json.dumps({"dataset_version": "station-tactile-reviewed-v3"}),
                encoding="utf-8",
            )

            report = build_dataset(
                public_manifest,
                cache,
                station,
                root / "output",
                public_to_station=4,
                public_validation_count=2,
            )

            self.assertEqual(
                report["station_dataset_version"],
                "station-tactile-reviewed-v3",
            )

    def test_missing_station_metadata_uses_v3_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            (station.parent / "export_manifest.json").unlink()

            report = build_dataset(
                public_manifest,
                cache,
                station,
                root / "output",
                public_to_station=4,
                public_validation_count=2,
            )

            self.assertEqual(
                report["station_dataset_version"],
                "station-tactile-v2",
            )

    def test_rejects_invalid_station_metadata_before_copy(self) -> None:
        invalid_metadata = {
            "malformed JSON": "{",
            "missing dataset_version": "{}",
            "blank dataset_version": '{"dataset_version": "  "}',
        }
        for description, content in invalid_metadata.items():
            with self.subTest(description=description):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    public_manifest, cache, station = self.make_fixture(root)
                    manifest = station.parent / "export_manifest.json"
                    manifest.write_text(content, encoding="utf-8")
                    output = root / "output"

                    with patch.object(builder, "_copy") as copy:
                        with self.assertRaises((FileNotFoundError, ValueError)):
                            build_dataset(
                                public_manifest,
                                cache,
                                station,
                                output,
                                public_to_station=4,
                                public_validation_count=2,
                            )

                    copy.assert_not_called()
                    self.assertFalse(output.exists())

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
                "public train uppercase": public_train.upper(),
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
                    with patch.object(builder, "_copy") as copy:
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
                    copy.assert_not_called()
                    self.assertFalse(output.exists())

    def test_normalizes_uppercase_protected_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            protected_hash = sha256_file(
                station / "images" / "val" / "v.jpg"
            ).upper()
            output = root / "output"

            with patch.object(builder, "_copy") as copy:
                with self.assertRaisesRegex(ValueError, "protected sample"):
                    build_dataset(
                        public_manifest,
                        cache,
                        station,
                        output,
                        public_to_station=4,
                        public_validation_count=2,
                        protected_hashes={protected_hash},
                    )

            copy.assert_not_called()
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

    def test_cli_refuses_manifest_and_temporary_collisions_before_build(self) -> None:
        for collision in ("manifest", "temporary"):
            with self.subTest(collision=collision):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    public_manifest, cache, station = self.make_fixture(root)
                    output = root / "output"
                    manifest_output = root / "reports" / "export.json"
                    temporary = manifest_output.with_suffix(".json.tmp")
                    collision_path = (
                        manifest_output if collision == "manifest" else temporary
                    )
                    collision_path.parent.mkdir(parents=True, exist_ok=True)
                    collision_path.write_text("keep", encoding="utf-8")
                    stderr = io.StringIO()

                    with (
                        patch.object(
                            sys,
                            "argv",
                            self.cli_argv(
                                public_manifest,
                                cache,
                                station,
                                output,
                                manifest_output,
                            ),
                        ),
                        patch.object(builder, "_copy") as copy,
                        redirect_stderr(stderr),
                    ):
                        result = builder.main()

                    self.assertEqual(result, 1)
                    copy.assert_not_called()
                    self.assertFalse(output.exists())
                    self.assertEqual(
                        collision_path.read_text(encoding="utf-8"),
                        "keep",
                    )

    def test_cli_rolls_back_owned_output_when_manifest_publication_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public_manifest, cache, station = self.make_fixture(root)
            output = root / "output"
            manifest_output = root / "reports" / "export.json"
            temporary = manifest_output.with_suffix(".json.tmp")
            stderr = io.StringIO()

            with (
                patch.object(
                    sys,
                    "argv",
                    self.cli_argv(
                        public_manifest,
                        cache,
                        station,
                        output,
                        manifest_output,
                    ),
                ),
                patch.object(
                    os,
                    "link",
                    side_effect=OSError("synthetic manifest publication failure"),
                ),
                redirect_stderr(stderr),
            ):
                result = builder.main()

            self.assertEqual(result, 1)
            self.assertIn("synthetic manifest publication failure", stderr.getvalue())
            self.assertFalse(output.exists())
            self.assertFalse(manifest_output.exists())
            self.assertFalse(temporary.exists())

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
