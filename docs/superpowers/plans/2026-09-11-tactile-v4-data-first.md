# Tactile V4 Data-First Fine-Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce and evaluate a leakage-safe YOLO11n tactile segmentation candidate whose primary output is the visible `tactile_paving` corridor, while preserving honest separation from COCO object detection and unsupported station hazards.

**Architecture:** Add a validation-only error-audit command, extend the existing deterministic dataset builder for a 1:1 public-to-station mix with protected-hash guards, and make the pinned training command accept an explicitly recorded image size. A clean Colab notebook builds and trains Candidate A at 640 px, selects its confidence from ordinary validation data, and runs the protected evaluator exactly once only after the candidate is locked.

**Tech Stack:** Python 3.11, Ultralytics 8.4.138, OpenCV, NumPy, `unittest`, Google Colab CUDA/T4, Git LFS.

---

### Task 1: Add Boundary And Failure Diagnostics

**Files:**
- Create: `scripts/audit_tactile_validation.py`
- Create: `tests/test_audit_tactile_validation.py`
- Reuse: `scripts/evaluate_tactile_candidate.py`

- [ ] **Step 1: Write failing unit tests for boundary F1 and failure flags**

```python
from audit_tactile_validation import boundary_f1, failure_flags


def test_boundary_f1_is_one_for_identical_masks(self):
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:12, 5:11] = 255
    self.assertEqual(boundary_f1(mask, mask, tolerance_px=1), 1.0)


def test_failure_flags_identify_missed_and_low_overlap_masks(self):
    self.assertEqual(failure_flags(True, False, 0.0), ["missed_positive"])
    self.assertEqual(failure_flags(True, True, 0.49), ["low_iou"])
    self.assertEqual(failure_flags(False, True, None), ["false_positive"])
```

- [ ] **Step 2: Run the tests and confirm the expected import failure**

Run:

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_audit_tactile_validation -v
```

Expected: `ModuleNotFoundError: No module named 'audit_tactile_validation'`.

- [ ] **Step 3: Implement deterministic diagnostics**

Implement these public functions in `scripts/audit_tactile_validation.py`:

```python
def boundary_f1(ground_truth: np.ndarray, prediction: np.ndarray, tolerance_px: int = 3) -> float:
    if ground_truth.shape != prediction.shape:
        raise ValueError("mask shapes must match")
    if tolerance_px < 0:
        raise ValueError("tolerance_px must be nonnegative")
    gt = ground_truth.astype(bool).astype(np.uint8)
    pred = prediction.astype(bool).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    gt_edge = cv2.morphologyEx(gt, cv2.MORPH_GRADIENT, kernel)
    pred_edge = cv2.morphologyEx(pred, cv2.MORPH_GRADIENT, kernel)
    if not gt_edge.any() and not pred_edge.any():
        return 1.0
    radius = 2 * tolerance_px + 1
    tolerance = np.ones((radius, radius), np.uint8)
    gt_near = cv2.dilate(gt_edge, tolerance)
    pred_near = cv2.dilate(pred_edge, tolerance)
    precision = float((pred_edge & gt_near).sum() / pred_edge.sum()) if pred_edge.any() else 0.0
    recall = float((gt_edge & pred_near).sum() / gt_edge.sum()) if gt_edge.any() else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def failure_flags(truth_present: bool, prediction_present: bool, iou: float | None) -> list[str]:
    if truth_present and not prediction_present:
        return ["missed_positive"]
    if not truth_present and prediction_present:
        return ["false_positive"]
    if truth_present and prediction_present and iou is not None and iou < 0.50:
        return ["low_iou"]
    return []
```

- [ ] **Step 4: Run the focused tests**

Run:

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_audit_tactile_validation -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit the diagnostics primitives**

```powershell
rtk git add scripts/audit_tactile_validation.py tests/test_audit_tactile_validation.py
rtk git commit -m "feat: add tactile validation diagnostics"
```

### Task 2: Build The Validation Audit Report And Overlays

**Files:**
- Modify: `scripts/audit_tactile_validation.py`
- Modify: `tests/test_audit_tactile_validation.py`
- Read: `data/training/manifests/station-tactile-v2.json`
- Read: `data/training/annotations/station-tactile-v2/`

- [ ] **Step 1: Write failing tests for report rows and non-overwriting output**

```python
def test_build_row_records_iou_boundary_and_flags(self):
    row = build_audit_row("sample", truth, prediction, score=0.8, latency_ms=12.0)
    self.assertEqual(row["sample_id"], "sample")
    self.assertIn("iou", row)
    self.assertIn("boundary_f1", row)
    self.assertEqual(row["flags"], [])


def test_write_report_refuses_existing_output(self):
    output.write_text("existing", encoding="utf-8")
    with self.assertRaisesRegex(FileExistsError, "already exists"):
        write_report(output, {"images": []})
```

- [ ] **Step 2: Run the focused test and verify it fails because the APIs are missing**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_audit_tactile_validation -v
```

Expected: import failure for `build_audit_row` or `write_report`.

- [ ] **Step 3: Implement the validation-only CLI**

The CLI must:

```python
samples = validation_samples(args.training_manifest, args.annotations_dir, args.validation_images_dir)
predictions = infer_samples(model, samples, args.imgsz, min(args.confidences))
reports = [threshold_report(predictions, value) for value in args.confidences]
selected = select_best_threshold(reports)
```

For the selected threshold, write `report.json`, `report.csv`, and one overlay per image under `runs/tactile-v4-validation-audit/overlays/`. Each overlay shows source, green ground truth, magenta prediction, sample ID, IoU, boundary F1, confidence, and flags. Do not import or read `data/ground_truth/` anywhere in this script.

- [ ] **Step 4: Run the validation audit on the V3 candidate**

```powershell
rtk .\.venv\Scripts\python.exe scripts\audit_tactile_validation.py `
  --candidate-dir artifacts\candidates\tactile-one-class-v3-public2-station1 `
  --training-manifest data\training\manifests\station-tactile-v2.json `
  --annotations-dir data\training\annotations\station-tactile-v2 `
  --validation-images-dir artifacts\datasets\station-tactile-v2\tactile\images\val `
  --output-dir runs\tactile-v4-validation-audit
```

Expected: 13 validation rows, zero command errors, and explicit flags for the known low-overlap samples.

- [ ] **Step 5: Review flagged overlays without editing protected data**

Open the overlay directory in VS Code. Correct only source annotations from the ordinary station training/validation set. Re-run the existing review/hash pipeline after every correction. If review cannot establish the visible tactile boundary, exclude the sample from V4 instead of guessing.

- [ ] **Step 6: Commit the completed audit command and tests**

```powershell
rtk git add scripts/audit_tactile_validation.py tests/test_audit_tactile_validation.py
rtk git commit -m "feat: report tactile validation failures"
```

### Task 3: Add A Protected-Hash Guard And 1:1 Dataset Mix

**Files:**
- Modify: `scripts/build_tactile_v3_dataset.py`
- Modify: `tests/test_build_tactile_v3_dataset.py`

- [ ] **Step 1: Write failing tests for ratio 1 and protected-image rejection**

```python
def test_builds_public_one_to_station_one_mix(self):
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
        self.assertEqual(report["summary"]["train_public"], 8)
        self.assertEqual(report["summary"]["train_station"], 8)


def test_rejects_image_hash_present_in_protected_manifest(self):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        public_manifest, cache, station = self.make_fixture(root)
        station_image = station / "images" / "train" / "s0.jpg"
        with self.assertRaisesRegex(ValueError, "protected sample"):
            build_dataset(
                public_manifest,
                cache,
                station,
                root / "output",
                public_to_station=1,
                public_validation_count=2,
                protected_hashes={sha256_file(station_image)},
            )
```

Extract the existing fixture setup from `test_builds_exact_ratio_and_keeps_validation_isolated` into `make_fixture(self, root)`. It must create ten public pairs, two station-train pairs, and one station-validation pair, then return `(public_manifest, cache, station)` so all three tests exercise the same real file layout.

- [ ] **Step 2: Run the builder tests and verify the ratio-1 test fails**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_build_tactile_v3_dataset -v
```

Expected: failure with `public_to_station must be 2 or 4`.

- [ ] **Step 3: Extend the builder without changing V3 defaults**

Change the function contract to:

```python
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
```

Allow ratios `{1, 2, 4}`. Before copying any public or station image, reject its SHA-256 when it appears in `protected_hashes`. Use the explicit version when provided; otherwise retain the existing V3 version format. Add CLI options `--dataset-version` and `--protected-manifest`, and load `source_sha256` values from the protected CSV.

- [ ] **Step 4: Add an assertion for continued trolley exclusion**

The dataset report must include `excluded_source_policy: "source registry exclusions preserved"`. The test must assert that no record contains `commons_19822898_Paris_Est_caddie_sur_un_quai` and that the source never appears under output images.

- [ ] **Step 5: Run builder and complete repository tests**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_build_tactile_v3_dataset -v
rtk .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Expected: all tests pass and existing ratio-2/ratio-4 behavior remains unchanged.

- [ ] **Step 6: Commit the dataset guard**

```powershell
rtk git add scripts/build_tactile_v3_dataset.py tests/test_build_tactile_v3_dataset.py
rtk git commit -m "feat: build protected-safe tactile v4 mix"
```

### Task 4: Record Configurable Training Resolution

**Files:**
- Modify: `scripts/train_tactile_v3.py`
- Modify: `tests/test_train_tactile_v3.py`

- [ ] **Step 1: Write a failing test for explicit image size**

```python
config = build_training_config(
    dataset, checkpoint, runs, "candidate", imgsz=960
)
self.assertEqual(config["imgsz"], 960)
```

- [ ] **Step 2: Run the focused test and verify the missing-argument failure**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_train_tactile_v3 -v
```

- [ ] **Step 3: Implement and validate `imgsz`**

Add keyword argument `imgsz: int = 640` to `build_training_config`, reject non-positive values, store it in `training_config.json`, and add CLI option `--imgsz`. Keep seed, patience, deterministic mode, GuideTWSI checkpoint enforcement, and Ultralytics version unchanged.

- [ ] **Step 4: Run focused and full tests**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_train_tactile_v3 -v
rtk .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

- [ ] **Step 5: Commit the recorded-resolution support**

```powershell
rtk git add scripts/train_tactile_v3.py tests/test_train_tactile_v3.py
rtk git commit -m "feat: record tactile training resolution"
```

### Task 5: Enforce The False-Positive Protected Gate

**Files:**
- Modify: `scripts/evaluate_tactile_candidate.py`
- Modify: `tests/test_evaluate_tactile_candidate.py`

- [ ] **Step 1: Write a failing test for FPR above the maximum**

```python
from evaluate_tactile_candidate import deployment_gate


def test_deployment_gate_rejects_excessive_false_positive_rate(self):
    gate = deployment_gate(
        {"recall": 1.0, "mean_iou": 0.80, "false_positive_rate": 0.51},
        minimum_recall=0.90,
        minimum_mean_iou=0.75,
        maximum_false_positive_rate=0.50,
    )
    self.assertFalse(gate["passed"])
    self.assertEqual(gate["status"], "mobile_export_rejected")
```

- [ ] **Step 2: Run the focused tests and verify the missing-function failure**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_evaluate_tactile_candidate -v
```

- [ ] **Step 3: Extract and enforce the complete gate**

```python
def deployment_gate(
    report: dict[str, Any],
    *,
    minimum_recall: float,
    minimum_mean_iou: float,
    maximum_false_positive_rate: float,
) -> dict[str, Any]:
    recall = report.get("recall")
    mean_iou = report.get("mean_iou")
    fpr = report.get("false_positive_rate")
    passed = bool(
        recall is not None
        and mean_iou is not None
        and fpr is not None
        and recall >= minimum_recall
        and mean_iou >= minimum_mean_iou
        and fpr <= maximum_false_positive_rate
    )
    return {
        "minimum_recall": minimum_recall,
        "minimum_mean_iou": minimum_mean_iou,
        "maximum_false_positive_rate": maximum_false_positive_rate,
        "passed": passed,
        "status": "mobile_export_allowed" if passed else "mobile_export_rejected",
    }
```

Add CLI option `--maximum-false-positive-rate` with default `0.50`, validate it is within `[0, 1]`, and call this function from `evaluate`.

- [ ] **Step 4: Run focused and full tests**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_evaluate_tactile_candidate -v
rtk .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

- [ ] **Step 5: Commit the complete gate**

```powershell
rtk git add scripts/evaluate_tactile_candidate.py tests/test_evaluate_tactile_candidate.py
rtk git commit -m "fix: enforce tactile false-positive gate"
```

### Task 6: Create The V4 Colab Notebook

**Files:**
- Create: `notebooks/train_tactile_v4_data_first_colab.ipynb`
- Modify: `tests/test_tactile_training_notebook.py`

- [ ] **Step 1: Write a failing notebook contract test**

The test must require all of these source fragments:

```python
required = (
    "BRANCH = 'codex/tactile-v4-data-first'",
    "TRAIN_RATIO = 1",
    "tactile-v4-public1-station1-datafirst",
    "tactile-one-class-v4-public1-station1-datafirst",
    "--protected-manifest",
    "--imgsz", "640",
    "torch.cuda.is_available",
    "REQUIRED_OUTPUTS",
)
```

It must forbid `data/ground_truth`, `data/samples`, protected evaluation, saved execution output, and `files.upload`.

- [ ] **Step 2: Run the notebook tests and verify the file-missing failure**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_tactile_training_notebook -v
```

- [ ] **Step 3: Build the clean six-cell notebook**

The notebook must:

1. install pinned dependencies and Git LFS;
2. clone the feature branch with selective LFS pull;
3. verify and extract the public archive safely;
4. build the explicit V4 1:1 dataset with protected-hash rejection;
5. require CUDA and train Candidate A at 640 px;
6. validate required artifacts and download one ZIP.

The protected manifest may be used only to load hashes during dataset construction. The notebook must not contain protected images, masks, annotations, evaluator calls, or threshold tuning.

- [ ] **Step 4: Run notebook contract and Python compilation tests**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest tests.test_tactile_training_notebook -v
```

Expected: notebook has no outputs, every Python cell compiles, and all contract assertions pass.

- [ ] **Step 5: Commit the notebook**

```powershell
rtk git add notebooks/train_tactile_v4_data_first_colab.ipynb tests/test_tactile_training_notebook.py
rtk git commit -m "feat: add tactile v4 Colab training"
```

### Task 7: Run Local Preflight And Human Review Gate

**Files:**
- Generated, not committed: `runs/tactile-v4-validation-audit/`
- Modify only when manual review approves a correction: `data/training/annotations/station-tactile-v2/*.json`
- Modify only when an annotation hash changes: `data/training/review_station_tactile_v2.csv`
- Regenerate only after an approved correction: `artifacts/datasets/station-tactile-v2/`

- [ ] **Step 1: Run the environment, integrity, and full test suite**

```powershell
rtk .\.venv\Scripts\python.exe scripts\check_environment.py
rtk git lfs fsck
rtk .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

- [ ] **Step 2: Run and inspect the V3 validation audit**

```powershell
rtk .\.venv\Scripts\python.exe scripts\audit_tactile_validation.py `
  --candidate-dir artifacts\candidates\tactile-one-class-v3-public2-station1 `
  --training-manifest data\training\manifests\station-tactile-v2.json `
  --annotations-dir data\training\annotations\station-tactile-v2 `
  --validation-images-dir artifacts\datasets\station-tactile-v2\tactile\images\val `
  --output-dir runs\tactile-v4-validation-audit
```

Record the number of missed positives, low-IoU positives, false positives, mean IoU, and mean boundary F1.

- [ ] **Step 3: Stop for human review when any annotation needs correction**

The reviewer opens flagged source/ground-truth/prediction overlays in VS Code and either corrects the ordinary annotation or records an exclusion. No automated correction is accepted. For corrected sample IDs, refresh the review hashes and export with:

```powershell
rtk .\.venv\Scripts\python.exe scripts\training_label_gate.py `
  --manifest data\training\manifests\station-tactile-v2.json `
  --annotations-dir data\training\annotations\station-tactile-v2 `
  --review-manifest data\training\review_station_tactile_v2.csv `
  --taxonomy data\training\taxonomy_tactile_v1.json `
  review --reviewer Riyadh --samples $approvedSampleIds
rtk .\.venv\Scripts\python.exe scripts\training_label_gate.py `
  --manifest data\training\manifests\station-tactile-v2.json `
  --annotations-dir data\training\annotations\station-tactile-v2 `
  --review-manifest data\training\review_station_tactile_v2.csv `
  --taxonomy data\training\taxonomy_tactile_v1.json validate
rtk .\.venv\Scripts\python.exe scripts\training_label_gate.py `
  --manifest data\training\manifests\station-tactile-v2.json `
  --annotations-dir data\training\annotations\station-tactile-v2 `
  --review-manifest data\training\review_station_tactile_v2.csv `
  --taxonomy data\training\taxonomy_tactile_v1.json `
  export --output-dir artifacts\datasets\station-tactile-v2-reviewed
```

`$approvedSampleIds` must contain only IDs whose overlays the reviewer approved. Build V4 from `station-tactile-v2-reviewed` when this export exists; otherwise retain the unchanged reviewed V2 export.

- [ ] **Step 4: Re-run leakage and dataset tests after review**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
rtk git lfs fsck
```

Expected: all tests pass, no protected hash appears in train/validation, and the trolley source remains absent.

- [ ] **Step 5: Commit only reviewed label/manifests when changes exist**

```powershell
rtk git add data/training artifacts/datasets/station-tactile-v2
rtk git commit -m "data: refine reviewed tactile boundaries"
```

Do not make an empty commit when the audit produces no approved label changes.

### Task 8: Train And Select Candidate A In Colab

**Files:**
- Generated in Colab: `/content/tactile-one-class-v4-public1-station1-datafirst.zip`
- Add through Git LFS after download: `artifacts/candidates/tactile-one-class-v4-public1-station1-datafirst/best.pt`
- Add: remaining candidate metadata files in the same directory

- [ ] **Step 1: Push the feature branch or use a repository fork accessible from Colab**

```powershell
rtk git push -u origin codex/tactile-v4-data-first
```

Expected: branch is available to the notebook. If GitHub returns 403, create or select a fork with write access and update only the notebook repository URL; do not expose credentials.

- [ ] **Step 2: Run all notebook cells on a CUDA GPU**

Expected: the notebook reports a real GPU, completes training or early stopping, and downloads one ZIP with the required artifacts.

- [ ] **Step 3: Import and verify the candidate locally**

```powershell
rtk .\.venv\Scripts\python.exe scripts\verify_tactile_candidate.py artifacts\candidates\tactile-one-class-v4-public1-station1-datafirst
rtk git lfs fsck
```

- [ ] **Step 4: Run the validation-only audit on Candidate A**

Run `scripts/audit_tactile_validation.py` with the V4 candidate. Lock the threshold selected by recall, mean IoU, FPR, and confidence order. Do not run `evaluate_tactile_candidate.py` yet.

- [ ] **Step 5: Apply the experiment decision**

If Candidate A improves ordinary validation mean IoU and does not reduce recall, lock Candidate A. If it does not, run exactly one 960 px Candidate B using the same reviewed dataset, seed, and checkpoint. Record CPU latency for both. Do not switch to YOLO11s-seg in this plan.

- [ ] **Step 6: Commit the selected candidate through Git LFS**

```powershell
rtk git add artifacts/candidates/tactile-one-class-v4-public1-station1-datafirst
rtk git commit -m "feat: add tactile v4 data-first candidate"
```

### Task 9: Run The Locked Protected Gate Once

**Files:**
- Create: `artifacts/candidates/tactile-one-class-v4-public1-station1-datafirst/evaluation_report.json`
- Modify: `artifacts/candidates/tactile-one-class-v4-public1-station1-datafirst/MODEL_CARD.md`
- Modify: `docs/HANDOFF_TACTILE_V3.md`

- [ ] **Step 1: Confirm the protected report path does not exist**

```powershell
rtk powershell -NoProfile -Command "Test-Path 'artifacts/candidates/tactile-one-class-v4-public1-station1-datafirst/evaluation_report.json'"
```

Expected: `False`. If it is `True`, stop; do not rerun or overwrite the report.

- [ ] **Step 2: Run the protected evaluator once**

```powershell
rtk .\.venv\Scripts\python.exe scripts\evaluate_tactile_candidate.py `
  --candidate-dir artifacts\candidates\tactile-one-class-v4-public1-station1-datafirst `
  --training-manifest data\training\manifests\station-tactile-v2.json `
  --annotations-dir data\training\annotations\station-tactile-v2 `
  --validation-images-dir artifacts\datasets\station-tactile-v2\tactile\images\val `
  --output artifacts\candidates\tactile-one-class-v4-public1-station1-datafirst\evaluation_report.json
```

Expected exit code: `0` only when recall is at least 0.90, positive mean IoU is at least 0.75, and FPR is at most 0.50. Otherwise expected exit code is `2` and the candidate remains rejected.

- [ ] **Step 3: Record the exact result without changing the gate**

Update the model card and handoff with GPU type, duration, validation metrics, protected recall/mean IoU/FPR, latency, SHA-256, and honest status. State that COCO person detection is only smoke-tested and hazard/depth/direction remain unsupported.

- [ ] **Step 4: Run final verification**

```powershell
rtk .\.venv\Scripts\python.exe scripts\verify_tactile_candidate.py artifacts\candidates\tactile-one-class-v4-public1-station1-datafirst
rtk .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
rtk git lfs fsck
rtk git diff --check
rtk git status --short --branch
```

- [ ] **Step 5: Commit the evaluation and handoff**

```powershell
rtk git add artifacts/candidates/tactile-one-class-v4-public1-station1-datafirst docs/HANDOFF_TACTILE_V3.md
rtk git commit -m "docs: report tactile v4 protected evaluation"
```

### Task 10: Review And Integration Handoff

**Files:**
- Review: all changes since `7624ed5`

- [ ] **Step 1: Request code review**

Review for protected-data leakage, accidental model capability claims, threshold tuning from protected results, model/artifact integrity, and test coverage.

- [ ] **Step 2: Re-run verification after review fixes**

```powershell
rtk .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
rtk git lfs fsck
rtk git diff --check
rtk git status --short --branch
```

- [ ] **Step 3: Present the branch outcome**

Report changed files, tests, validation and protected scores, candidate status, Git status, commits, push status, and the next independent milestone. The next milestone is COCO/tactile corridor fusion only after tactile passes; station-hazard fine-tuning waits for reviewed object/hazard labels.
