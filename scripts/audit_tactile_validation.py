from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import statistics
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from baseline_object_inference import STOP_FAILURE
from cli_paths import resolve_cli_path
from evaluate_tactile_candidate import (
    binary_iou,
    infer_samples,
    rasterize_polygons,
    select_best_threshold,
    threshold_report,
    validate_evaluation_manifest,
    validation_samples,
)
from model_manifest import sha256_file


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TRAINING_MANIFESTS_DIR = REPOSITORY_ROOT / "data" / "training" / "manifests"
TRAINING_ANNOTATIONS_DIR = REPOSITORY_ROOT / "data" / "training" / "annotations"
VALIDATION_DATASETS_DIR = REPOSITORY_ROOT / "artifacts" / "datasets"
SAMPLE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
SOURCE_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
CSV_FIELDS = (
    "sample_id",
    "source",
    "ground_truth_present",
    "prediction_present",
    "ground_truth_coverage",
    "prediction_coverage",
    "iou",
    "boundary_f1",
    "confidence",
    "selected_confidence",
    "latency_ms",
    "flags",
    "overlay",
)


def boundary_f1(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    tolerance_px: int = 3,
) -> float:
    if ground_truth.shape != prediction.shape:
        raise ValueError("mask shapes must match")
    if tolerance_px < 0:
        raise ValueError("tolerance_px must be nonnegative")
    gt = ground_truth.astype(bool).astype(np.uint8)
    pred = prediction.astype(bool).astype(np.uint8)
    if not gt.any() and not pred.any():
        return 1.0
    if not gt.any() or not pred.any():
        return 0.0
    kernel = np.ones((3, 3), np.uint8)
    gt_edge = cv2.morphologyEx(gt, cv2.MORPH_GRADIENT, kernel)
    pred_edge = cv2.morphologyEx(pred, cv2.MORPH_GRADIENT, kernel)
    if not gt_edge.any() and not pred_edge.any():
        return 1.0
    radius = 2 * tolerance_px + 1
    tolerance = np.ones((radius, radius), np.uint8)
    gt_near = cv2.dilate(gt_edge, tolerance)
    pred_near = cv2.dilate(pred_edge, tolerance)
    precision = (
        float((pred_edge & gt_near).sum() / pred_edge.sum())
        if pred_edge.any()
        else 0.0
    )
    recall = (
        float((gt_edge & pred_near).sum() / gt_edge.sum())
        if gt_edge.any()
        else 0.0
    )
    return (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )


def failure_flags(
    truth_present: bool,
    prediction_present: bool,
    iou: float | None,
) -> list[str]:
    if truth_present and not prediction_present:
        return ["missed_positive"]
    if not truth_present and prediction_present:
        return ["false_positive"]
    if truth_present and prediction_present and iou is not None and iou < 0.50:
        return ["low_iou"]
    return []


def build_audit_row(
    sample_id: str,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    score: float | None,
    latency_ms: float,
) -> dict[str, Any]:
    if ground_truth.shape != prediction.shape:
        raise ValueError("mask shapes must match")
    truth_present = bool(np.any(ground_truth))
    prediction_present = bool(np.any(prediction))
    iou = binary_iou(ground_truth, prediction) if truth_present else None
    return {
        "sample_id": sample_id,
        "ground_truth_present": truth_present,
        "prediction_present": prediction_present,
        "ground_truth_coverage": float(np.count_nonzero(ground_truth) / ground_truth.size),
        "prediction_coverage": float(np.count_nonzero(prediction) / prediction.size),
        "iou": iou,
        "boundary_f1": boundary_f1(ground_truth, prediction),
        "confidence": float(score) if score is not None else None,
        "latency_ms": float(latency_ms),
        "flags": failure_flags(truth_present, prediction_present, iou),
    }


def write_report(output: Path, payload: dict[str, Any]) -> None:
    contents = json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
    try:
        with output.open("x", encoding="utf-8") as report_file:
            report_file.write(f"{contents}\n")
    except FileExistsError as error:
        raise FileExistsError(f"output already exists: {output}") from error


def _require_within(path: Path, directory: Path, label: str) -> None:
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError as error:
        raise ValueError(f"{label} must be within {directory}") from error


def _validate_validation_paths(args: argparse.Namespace) -> None:
    _require_within(args.training_manifest, TRAINING_MANIFESTS_DIR, "training manifest")
    _require_within(args.annotations_dir, TRAINING_ANNOTATIONS_DIR, "annotations")
    _require_within(
        args.validation_images_dir,
        VALIDATION_DATASETS_DIR,
        "validation images",
    )


def _validated_samples(
    samples: Sequence[dict[str, Any]],
    validation_images_dir: Path,
) -> list[dict[str, Any]]:
    validation_root = validation_images_dir.resolve()
    sample_ids: set[str] = set()
    validated = []
    for sample in samples:
        sample_id = _register_sample_id(sample.get("sample_id"), sample_ids)

        source = Path(sample["source"]).resolve()
        try:
            source.relative_to(validation_root)
        except ValueError as error:
            raise ValueError(
                "validation source must be within validation images directory: "
                f"{source}"
            ) from error
        validated.append({**sample, "source": source})
    return sorted(validated, key=lambda sample: sample["sample_id"])


def _register_sample_id(value: object, sample_ids: set[str]) -> str:
    if (
        not isinstance(value, str)
        or not SAMPLE_ID_PATTERN.fullmatch(value)
        or ".." in value
    ):
        raise ValueError(f"unsafe sample ID: {value!r}")
    if value in sample_ids:
        raise ValueError(f"duplicate sample ID: {value}")
    sample_ids.add(value)
    return value


def _sanitized_validation_manifest(
    manifest: dict[str, Any],
    validation_images_dir: Path,
) -> dict[str, Any]:
    validation_root = validation_images_dir.resolve()
    sample_ids: set[str] = set()
    validation_rows = []
    rows = manifest.get("samples", [])
    if not isinstance(rows, list):
        raise ValueError("training manifest samples must be a list")

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("training manifest sample must be an object")
        if row.get("split") != "validation":
            continue
        sample_id = _register_sample_id(row.get("sample_id"), sample_ids)
        expected_sha256 = row.get("source_sha256")
        if not isinstance(expected_sha256, str) or not SOURCE_SHA256_PATTERN.fullmatch(
            expected_sha256
        ):
            raise ValueError(f"invalid validation source SHA-256: {sample_id}")
        validation_rows.append((row, sample_id, expected_sha256))

    if not validation_rows:
        raise ValueError("training manifest has no validation samples")

    sanitized_rows = []
    for row, sample_id, expected_sha256 in validation_rows:
        matches = []
        for candidate in sorted(
            validation_root.glob(f"{sample_id}.*"),
            key=lambda path: path.name,
        ):
            if candidate.is_symlink():
                continue
            source = candidate.resolve()
            try:
                source.relative_to(validation_root)
            except ValueError:
                continue
            if source.is_file() and sha256_file(source) == expected_sha256:
                matches.append(source)
        if len(matches) != 1:
            raise ValueError(
                "validation source missing or hash mismatch in approved directory: "
                f"{sample_id}"
            )

        sanitized_row = {
            key: value for key, value in row.items() if key != "source_path"
        }
        sanitized_row["source_path"] = str(matches[0])
        sanitized_rows.append(sanitized_row)

    sanitized = {key: value for key, value in manifest.items() if key != "samples"}
    sanitized["samples"] = sanitized_rows
    return sanitized


def _load_validation_samples(
    manifest: dict[str, Any],
    annotations_dir: Path,
    validation_images_dir: Path,
    sample_loader: Callable[[Path, Path, Path], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    sanitized = _sanitized_validation_manifest(manifest, validation_images_dir)
    temporary_manifest: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="tactile-validation-audit-",
            suffix=".json",
            delete=False,
        ) as manifest_file:
            temporary_manifest = Path(manifest_file.name)
            json.dump(
                sanitized,
                manifest_file,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        return sample_loader(
            temporary_manifest,
            annotations_dir,
            validation_images_dir,
        )
    finally:
        if temporary_manifest is not None:
            temporary_manifest.unlink(missing_ok=True)


def _blend_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
) -> np.ndarray:
    output = image.copy()
    selected = mask.astype(bool)
    if selected.any():
        output[selected] = np.rint(
            output[selected].astype(np.float32) * 0.50
            + np.asarray(color, dtype=np.float32) * 0.50
        ).astype(np.uint8)
    return output


def _text_scale(text: str, maximum_width: int, preferred: float = 0.65) -> float:
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, preferred, 1)[0][0]
    if width <= maximum_width or width == 0:
        return preferred
    return max(0.35, preferred * maximum_width / width)


def render_overlay(
    source: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    row: dict[str, Any],
    selected_confidence: float,
) -> np.ndarray:
    if source.shape[:2] != ground_truth.shape or ground_truth.shape != prediction.shape:
        raise ValueError("source and mask shapes must match")

    ground_truth_panel = _blend_mask(source, ground_truth, (0, 255, 0))
    prediction_panel = _blend_mask(source, prediction, (255, 0, 255))
    panels = np.concatenate((source, ground_truth_panel, prediction_panel), axis=1)
    header_height = 112
    canvas = cv2.copyMakeBorder(
        panels,
        header_height,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    width = canvas.shape[1]
    text_lines = (
        f"sample ID: {row['sample_id']}",
        (
            f"IoU: {_format_metric(row['iou'])} | "
            f"boundary F1: {_format_metric(row['boundary_f1'])} | "
            f"confidence: {_format_metric(row['confidence'])} | "
            f"selected threshold: {selected_confidence:.3f}"
        ),
        f"flags: {', '.join(row['flags']) if row['flags'] else 'none'}",
    )
    for index, line in enumerate(text_lines):
        cv2.putText(
            canvas,
            line,
            (12, 26 + index * 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            _text_scale(line, width - 24),
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    panel_width = source.shape[1]
    panel_labels = (
        ("SOURCE", (245, 245, 245)),
        ("GROUND TRUTH (GREEN)", (0, 255, 0)),
        ("PREDICTION (MAGENTA)", (255, 0, 255)),
    )
    for index, (label, color) in enumerate(panel_labels):
        x = index * panel_width
        cv2.rectangle(canvas, (x, header_height), (x + panel_width, header_height + 34), (0, 0, 0), -1)
        cv2.putText(
            canvas,
            label,
            (x + 10, header_height + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            _text_scale(label, panel_width - 20, preferred=0.60),
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def _format_metric(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


def _write_csv(output: Path, rows: Sequence[dict[str, Any]]) -> None:
    try:
        with output.open("x", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for row in rows:
                csv_row = {field: row.get(field) for field in CSV_FIELDS}
                csv_row["flags"] = ";".join(row["flags"])
                writer.writerow(csv_row)
    except FileExistsError as error:
        raise FileExistsError(f"output already exists: {output}") from error


def _write_overlay(output: Path, overlay: np.ndarray) -> None:
    encoded, contents = cv2.imencode(".png", overlay)
    if not encoded:
        raise ValueError(f"unable to encode overlay: {output}")
    try:
        with output.open("xb") as overlay_file:
            overlay_file.write(contents.tobytes())
    except FileExistsError as error:
        raise FileExistsError(f"output already exists: {output}") from error


def _report_summary(rows: Sequence[dict[str, Any]], selected: dict[str, Any]) -> dict[str, Any]:
    known_flags = ("missed_positive", "low_iou", "false_positive")
    positive_boundary_scores = [
        float(row["boundary_f1"])
        for row in rows
        if row["ground_truth_present"]
    ]
    return {
        "validation_rows": len(rows),
        "flagged_rows": sum(bool(row["flags"]) for row in rows),
        "flag_counts": {
            flag: sum(flag in row["flags"] for row in rows) for flag in known_flags
        },
        "mean_iou": selected["mean_iou"],
        "mean_boundary_f1": statistics.fmean(positive_boundary_scores)
        if positive_boundary_scores
        else None,
    }


def audit(
    args: argparse.Namespace,
    *,
    candidate_validator: Callable[[Path], dict[str, Any]] | None = None,
    model_loader: Callable[[str], Any] | None = None,
    sample_loader: Callable[[Path, Path, Path], list[dict[str, Any]]] | None = None,
    inference: Callable[
        [Any, Sequence[dict[str, Any]], int, float], list[dict[str, Any]]
    ]
    | None = None,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], np.ndarray, np.ndarray]]]:
    _validate_validation_paths(args)
    if args.output_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.output_dir}")

    if sample_loader is None:
        sample_loader = validation_samples
    if inference is None:
        inference = infer_samples

    manifest = json.loads(args.training_manifest.read_text(encoding="utf-8"))
    samples = _load_validation_samples(
        manifest,
        args.annotations_dir,
        args.validation_images_dir,
        sample_loader,
    )
    samples = _validated_samples(samples, args.validation_images_dir)

    if candidate_validator is None:
        from verify_tactile_candidate import validate_candidate

        candidate_validator = validate_candidate
    if model_loader is None:
        from ultralytics import YOLO

        model_loader = YOLO

    candidate = candidate_validator(args.candidate_dir)
    config = json.loads(
        (args.candidate_dir / "training_config.json").read_text(encoding="utf-8")
    )
    validate_evaluation_manifest(config, manifest)
    model = model_loader(str(args.candidate_dir / "best.pt"))
    predictions = inference(model, samples, args.imgsz, min(args.confidences))
    predictions = sorted(predictions, key=lambda item: str(item["sample_id"]))
    reports = [threshold_report(predictions, value) for value in args.confidences]
    selected = select_best_threshold(reports)
    selected_confidence = float(selected["confidence"])

    rows = []
    overlay_inputs = []
    for item in predictions:
        ground_truth = item["ground_truth"]
        prediction = rasterize_polygons(
            item["polygons"],
            item["scores"],
            selected_confidence,
            ground_truth.shape,
        )
        score = max((float(value) for value in item["scores"]), default=None)
        row = build_audit_row(
            str(item["sample_id"]),
            ground_truth,
            prediction,
            score,
            float(item["latency_ms"]),
        )
        row["source"] = str(item["source"])
        row["selected_confidence"] = selected_confidence
        row["overlay"] = f"overlays/{row['sample_id']}.png"
        rows.append(row)
        overlay_inputs.append((item, ground_truth, prediction))

    payload = {
        "warning": "Validation-only segmentation audit; not approved for deployment.",
        "candidate": candidate,
        "training_manifest": str(args.training_manifest),
        "training_manifest_sha256": sha256_file(args.training_manifest),
        "selection_policy": (
            "highest validation recall, then mean IoU, then lowest false-positive "
            "rate, then lowest confidence"
        ),
        "imgsz": args.imgsz,
        "validation_thresholds": reports,
        "selected_threshold": {
            "confidence": selected_confidence,
            "mask_threshold": selected["mask_threshold"],
        },
        "summary": _report_summary(rows, selected),
        "images": rows,
    }
    return payload, overlay_inputs


def write_audit_outputs(
    output_dir: Path,
    payload: dict[str, Any],
    overlay_inputs: Sequence[tuple[dict[str, Any], np.ndarray, np.ndarray]],
    *,
    overlay_writer: Callable[[Path, np.ndarray], None] | None = None,
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.staging-",
            dir=output_dir.parent,
        )
    )
    write_overlay = overlay_writer if overlay_writer is not None else _write_overlay
    try:
        overlays_dir = staging_dir / "overlays"
        overlays_dir.mkdir()

        rows_by_id = {row["sample_id"]: row for row in payload["images"]}
        for item, ground_truth, prediction in overlay_inputs:
            sample_id = str(item["sample_id"])
            row = rows_by_id[sample_id]
            source = cv2.imread(str(item["source"]))
            if source is None:
                raise ValueError(f"unable to decode validation source: {item['source']}")
            overlay = render_overlay(
                source,
                ground_truth,
                prediction,
                row,
                float(payload["selected_threshold"]["confidence"]),
            )
            write_overlay(overlays_dir / f"{sample_id}.png", overlay)

        write_report(staging_dir / "report.json", payload)
        _write_csv(staging_dir / "report.csv", payload["images"])

        if output_dir.exists():
            raise FileExistsError(f"output directory already exists: {output_dir}")
        try:
            staging_dir.rename(output_dir)
        except FileExistsError as error:
            raise FileExistsError(
                f"output directory already exists: {output_dir}"
            ) from error
    except BaseException:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit a tactile segmentation candidate on validation data only."
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=Path(
            "artifacts/candidates/tactile-one-class-v3-public2-station1"
        ),
    )
    parser.add_argument(
        "--training-manifest",
        type=Path,
        default=Path("data/training/manifests/station-tactile-v2.json"),
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=Path("data/training/annotations/station-tactile-v2"),
    )
    parser.add_argument(
        "--validation-images-dir",
        type=Path,
        default=Path(
            "artifacts/datasets/station-tactile-v2/tactile/images/val"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/tactile-v4-validation-audit"),
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--confidences",
        type=float,
        nargs="+",
        default=[0.05, 0.10, 0.15, 0.20, 0.25],
    )
    args = parser.parse_args()
    if (
        args.imgsz <= 0
        or not args.confidences
        or any(not 0.0 <= value <= 1.0 for value in args.confidences)
    ):
        parser.error("imgsz must be positive and confidences must be within [0, 1]")
    args.candidate_dir = resolve_cli_path(args.candidate_dir)
    args.training_manifest = resolve_cli_path(args.training_manifest)
    args.annotations_dir = resolve_cli_path(args.annotations_dir)
    args.validation_images_dir = resolve_cli_path(args.validation_images_dir)
    args.output_dir = resolve_cli_path(args.output_dir)
    return args


def run(
    args: argparse.Namespace,
    *,
    candidate_validator: Callable[[Path], dict[str, Any]] | None = None,
    model_loader: Callable[[str], Any] | None = None,
    sample_loader: Callable[[Path, Path, Path], list[dict[str, Any]]] | None = None,
    inference: Callable[
        [Any, Sequence[dict[str, Any]], int, float], list[dict[str, Any]]
    ]
    | None = None,
) -> int:
    payload, overlay_inputs = audit(
        args,
        candidate_validator=candidate_validator,
        model_loader=model_loader,
        sample_loader=sample_loader,
        inference=inference,
    )
    write_audit_outputs(args.output_dir, payload, overlay_inputs)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "selected_confidence": payload["selected_threshold"]["confidence"],
                **payload["summary"],
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


def main() -> int:
    try:
        return run(parse_args())
    except KeyboardInterrupt:
        print(f"{STOP_FAILURE}: interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"{STOP_FAILURE}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
