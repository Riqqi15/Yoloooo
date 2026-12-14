from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from acquire_guidetwsi_subset import IMAGE_SUFFIXES
from cli_paths import resolve_cli_path, resolve_optional_cli_path
from model_manifest import sha256_file

SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
EXCLUDED_TROLLEY_SOURCE = "commons_19822898_Paris_Est_caddie_sur_un_quai"


def _copy(source: Path, target: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _cache_path(cache_root: Path, key: str) -> Path:
    relative = PurePosixPath(key)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe cache key: {key}")
    return cache_root.joinpath(*relative.parts)


def _station_pairs(station_root: Path, split: str) -> list[tuple[Path, Path]]:
    image_dir = station_root / "images" / split
    label_dir = station_root / "labels" / split
    pairs = []
    for image in sorted(image_dir.glob("*")):
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = label_dir / f"{image.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"missing station label: {label}")
        pairs.append((image, label))
    if not pairs:
        raise ValueError(f"station {split} split is empty")
    return pairs


def _load_protected_hashes(manifest_path: Path) -> set[str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"protected manifest not found: {manifest_path}")
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            fieldnames = reader.fieldnames or []
            if "source_sha256" not in fieldnames:
                raise ValueError("protected manifest missing source_sha256 header")
            if len(fieldnames) != len(set(fieldnames)):
                raise ValueError("protected manifest contains duplicate headers")
            hashes = set()
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ValueError(
                        f"protected manifest row {row_number} has unexpected fields"
                    )
                source_hash = row.get("source_sha256") or ""
                if SHA256_PATTERN.fullmatch(source_hash) is None:
                    raise ValueError(
                        f"protected manifest row {row_number} has malformed source_sha256"
                    )
                hashes.add(source_hash.lower())
    except csv.Error as error:
        raise ValueError(f"malformed protected manifest: {error}") from error
    if not hashes:
        raise ValueError("protected manifest contains no source_sha256 values")
    return hashes


def _load_station_dataset_version(station_root: Path) -> str:
    manifest_path = station_root.parent / "export_manifest.json"
    if not manifest_path.is_file():
        return "station-tactile-v2"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"malformed station export manifest: {manifest_path}") from error
    station_version = manifest.get("dataset_version") if isinstance(manifest, dict) else None
    if not isinstance(station_version, str) or not station_version.strip():
        raise ValueError("station export manifest requires a nonblank dataset_version")
    return station_version


def _normalize_protected_hashes(protected_hashes: set[str] | None) -> set[str]:
    normalized = set()
    for source_hash in protected_hashes or set():
        if SHA256_PATTERN.fullmatch(source_hash) is None:
            raise ValueError("protected_hashes contains a malformed SHA-256")
        normalized.add(source_hash.lower())
    return normalized


def _reject_excluded_source(description: str, *markers: object) -> None:
    if any(EXCLUDED_TROLLEY_SOURCE in str(marker) for marker in markers):
        raise ValueError(f"excluded source: {description}")


def _verified_public_source(
    sample: dict[str, Any],
    split: str,
    public_cache: Path,
    protected_hashes: set[str],
) -> dict[str, Any]:
    image = _cache_path(public_cache, sample["image_cache_key"])
    label = _cache_path(public_cache, sample["label_cache_key"])
    _reject_excluded_source(
        str(sample["sample_id"]),
        json.dumps(sample, sort_keys=True),
        image,
        label,
    )
    image_hash = sha256_file(image)
    label_hash = sha256_file(label)
    if image_hash in protected_hashes:
        raise ValueError(f"protected sample: {sample['sample_id']}")
    if image_hash != sample["image_sha256"]:
        raise ValueError(f"public image hash mismatch: {sample['sample_id']}")
    if label_hash != sample["label_sha256"]:
        raise ValueError(f"public label hash mismatch: {sample['sample_id']}")
    return {
        "split": split,
        "source": "public",
        "sample_id": sample["sample_id"],
        "image": image,
        "label": label,
        "image_sha256": image_hash,
        "label_sha256": label_hash,
    }


def _verified_station_source(
    image: Path,
    label: Path,
    split: str,
    protected_hashes: set[str],
) -> dict[str, Any]:
    _reject_excluded_source(image.stem, image, label)
    image_hash = sha256_file(image)
    label_hash = sha256_file(label)
    if image_hash in protected_hashes:
        raise ValueError(f"protected sample: {image.stem}")
    return {
        "split": split,
        "source": "station",
        "sample_id": image.stem,
        "image": image,
        "label": label,
        "image_sha256": image_hash,
        "label_sha256": label_hash,
    }


def _reject_duplicate_hashes(
    entries: list[dict[str, Any]], source_name: str
) -> None:
    seen: dict[str, str] = {}
    for entry in entries:
        source_hash = entry["image_sha256"]
        if source_hash in seen:
            raise ValueError(
                f"duplicate {source_name} image hash: "
                f"{seen[source_hash]} and {entry['sample_id']}"
            )
        seen[source_hash] = entry["sample_id"]


def _reject_cross_split_hashes(entries: list[dict[str, Any]]) -> None:
    hash_splits: dict[str, str] = {}
    for entry in entries:
        source_hash = entry["image_sha256"]
        previous_split = hash_splits.get(source_hash)
        if previous_split is not None and previous_split != entry["split"]:
            raise ValueError("image hash appears in both train and validation")
        hash_splits[source_hash] = entry["split"]


def _reject_cross_source_hashes(
    public_entries: list[dict[str, Any]],
    station_entries: list[dict[str, Any]],
) -> None:
    public_hashes = {entry["image_sha256"] for entry in public_entries}
    for entry in station_entries:
        if entry["image_sha256"] in public_hashes:
            raise ValueError("duplicate image hash across public and station sources")


def _build_source_plan(
    public_manifest_path: Path,
    public_cache: Path,
    station_root: Path,
    public_to_station: int,
    public_validation_count: int | None,
    seed: int,
    protected_hashes: set[str],
) -> dict[str, Any]:
    public_manifest = json.loads(public_manifest_path.read_text(encoding="utf-8"))
    public = sorted(
        public_manifest["samples"],
        key=lambda sample: hashlib.sha256(
            f"{seed}:{sample['sample_id']}".encode()
        ).digest(),
    )
    if len(public) < 2:
        raise ValueError("at least two public samples are required")
    validation_count = public_validation_count
    if validation_count is None:
        validation_count = max(1, round(len(public) * 0.1))
    if not 0 < validation_count < len(public):
        raise ValueError("public validation count must leave nonempty train data")

    public_validation = public[:validation_count]
    public_train = public[validation_count:]
    public_entries = [
        _verified_public_source(sample, split, public_cache, protected_hashes)
        for split, samples in (("train", public_train), ("val", public_validation))
        for sample in samples
    ]
    _reject_duplicate_hashes(public_entries, "public manifest")

    station_entries = [
        _verified_station_source(image, label, split, protected_hashes)
        for split in ("train", "val")
        for image, label in _station_pairs(station_root, split)
    ]
    _reject_duplicate_hashes(station_entries, "station source")
    _reject_cross_split_hashes(public_entries + station_entries)
    _reject_cross_source_hashes(public_entries, station_entries)

    station_train = [entry for entry in station_entries if entry["split"] == "train"]
    station_validation = [
        entry for entry in station_entries if entry["split"] == "val"
    ]
    ranked_station = sorted(
        station_train,
        key=lambda entry: hashlib.sha256(
            f"{seed}:{entry['sample_id']}".encode()
        ).digest(),
    )
    station_needed = max(1, round(len(public_train) / public_to_station))
    selected_station = [
        ranked_station[index % len(ranked_station)] for index in range(station_needed)
    ]

    copies: list[tuple[Path, Path]] = []
    records: list[dict[str, Any]] = []
    targets: set[Path] = set()

    def add_entry(entry: dict[str, Any], name: str) -> None:
        image_target = (
            Path("images")
            / entry["split"]
            / f"{name}{entry['image'].suffix.lower()}"
        )
        label_target = Path("labels") / entry["split"] / f"{name}.txt"
        for source, target in (
            (entry["image"], image_target),
            (entry["label"], label_target),
        ):
            if target in targets:
                raise ValueError(f"duplicate output path: {target.as_posix()}")
            targets.add(target)
            copies.append((source, target))
        records.append(
            {
                "split": entry["split"],
                "source": entry["source"],
                "sample_id": entry["sample_id"],
                "source_sha256": entry["image_sha256"],
            }
        )

    for entry in public_entries:
        add_entry(entry, f"public-{entry['sample_id']}")
    for index, entry in enumerate(selected_station):
        add_entry(entry, f"station-{index:04d}-{entry['sample_id']}")
    for entry in station_validation:
        add_entry(entry, f"station-{entry['sample_id']}")

    unique_selected_station = len(
        {entry["image_sha256"] for entry in selected_station}
    )
    return {
        "public_manifest": public_manifest,
        "copies": copies,
        "records": records,
        "summary": {
            "train_public": len(public_train),
            "train_station": station_needed,
            "train_station_unique": unique_selected_station,
            "train_station_oversampled": station_needed - unique_selected_station,
            "validation_public": len(public_validation),
            "validation_station": len(station_validation),
        },
    }


def _publish_dataset(
    output_root: Path,
    copies: list[tuple[Path, Path]],
    report: dict[str, Any],
) -> None:
    if output_root.exists():
        raise FileExistsError(f"output already exists: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.staging-",
            dir=output_root.parent,
        )
    )
    try:
        for source, relative_target in copies:
            _copy(source, staging_root / relative_target)
        yaml_path = output_root.resolve().as_posix().replace("'", "''")
        (staging_root / "dataset.yaml").write_text(
            f"path: '{yaml_path}'\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            "  0: tactile_paving\n",
            encoding="utf-8",
        )
        (staging_root / "export_manifest.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        if output_root.exists():
            raise FileExistsError(f"output already exists: {output_root}")
        staging_root.rename(output_root)
    except BaseException:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise


def build_dataset(
    public_manifest_path: Path,
    public_cache: Path,
    station_root: Path,
    output_root: Path,
    public_to_station: int,
    public_validation_count: int | None = None,
    seed: int = 42,
    *,
    dataset_version: str | None = None,
    protected_hashes: set[str] | None = None,
) -> dict[str, Any]:
    if public_to_station not in {1, 2, 4}:
        raise ValueError("public_to_station must be 1, 2, or 4")
    if output_root.exists():
        raise FileExistsError(f"output already exists: {output_root}")
    normalized_protected_hashes = _normalize_protected_hashes(protected_hashes)
    station_dataset_version = _load_station_dataset_version(station_root)
    plan = _build_source_plan(
        public_manifest_path,
        public_cache,
        station_root,
        public_to_station,
        public_validation_count,
        seed,
        normalized_protected_hashes,
    )

    report = {
        "manifest_version": 1,
        "dataset_version": dataset_version
        if dataset_version is not None
        else f"tactile-v3-public{public_to_station}-station1",
        "public_dataset_version": plan["public_manifest"]["dataset_version"],
        "station_dataset_version": station_dataset_version,
        "excluded_source_policy": "source registry exclusions preserved",
        "selection_seed": seed,
        "public_to_station": public_to_station,
        "summary": plan["summary"],
        "samples": plan["records"],
    }
    _publish_dataset(output_root, plan["copies"], report)
    return report


def _manifest_temporary_path(manifest_output: Path) -> Path:
    return manifest_output.with_suffix(f"{manifest_output.suffix}.tmp")


def _validate_manifest_destinations(manifest_output: Path) -> None:
    if manifest_output.exists():
        raise FileExistsError(f"manifest output already exists: {manifest_output}")
    temporary = _manifest_temporary_path(manifest_output)
    if temporary.exists():
        raise FileExistsError(f"manifest temporary already exists: {temporary}")


def _publish_manifest(report: dict[str, Any], manifest_output: Path) -> None:
    temporary = _manifest_temporary_path(manifest_output)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    published = False
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2))
        if manifest_output.exists():
            raise FileExistsError(f"manifest output already exists: {manifest_output}")
        os.link(temporary, manifest_output)
        published = True
        temporary.unlink()
    except BaseException:
        if published:
            manifest_output.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build tactile V3/V4 YOLO dataset mixtures."
    )
    parser.add_argument(
        "--public-manifest",
        type=Path,
        default=Path("data/training/manifests/guidetwsi-rbar-2k-v1.json"),
    )
    parser.add_argument(
        "--public-cache",
        type=Path,
        default=Path("runs/public-data-cache/guidetwsi-rbar-v1"),
    )
    parser.add_argument(
        "--station-root",
        type=Path,
        default=Path("artifacts/datasets/station-tactile-v2/tactile"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--public-to-station", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--public-validation-count", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-version")
    parser.add_argument("--protected-manifest", type=Path)
    args = parser.parse_args()
    args.public_manifest = resolve_cli_path(args.public_manifest)
    args.public_cache = resolve_cli_path(args.public_cache)
    args.station_root = resolve_cli_path(args.station_root)
    args.output_root = resolve_cli_path(args.output_root)
    args.manifest_output = resolve_cli_path(args.manifest_output)
    args.protected_manifest = resolve_optional_cli_path(args.protected_manifest)
    return args


def main() -> int:
    args = parse_args()
    try:
        _validate_manifest_destinations(args.manifest_output)
        protected_hashes = (
            _load_protected_hashes(args.protected_manifest)
            if args.protected_manifest
            else None
        )
        report = build_dataset(
            args.public_manifest,
            args.public_cache,
            args.station_root,
            args.output_root,
            args.public_to_station,
            args.public_validation_count,
            args.seed,
            dataset_version=args.dataset_version,
            protected_hashes=protected_hashes,
        )
        try:
            _publish_manifest(report, args.manifest_output)
        except BaseException:
            shutil.rmtree(args.output_root, ignore_errors=True)
            raise
        print(json.dumps(report["summary"], indent=2))
        return 0
    except Exception as error:
        print(f"FAIL_CLOSED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
