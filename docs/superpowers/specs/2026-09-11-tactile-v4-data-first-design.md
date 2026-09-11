# Tactile V4 Data-First Fine-Tuning Design

## Objective

Improve the one-class `tactile_paving` segmentation model until it passes the locked protected-test gate without using protected samples for training, label repair, threshold selection, or experiment selection. The tactile mask remains the primary walking-corridor signal. YOLO11 COCO remains a separate object detector and does not replace tactile segmentation.

This phase produces offline research evidence only. It does not authorize independent walking or mobile deployment.

## Current Evidence

The current `tactile-one-class-v3-public2-station1` candidate reached mask mAP50 `85.75%` and mask mAP50-95 `73.01%` on its training validation output. Its locked protected evaluation reached recall `100%`, positive mean IoU `62.39%`, and false-positive rate `50%`. The candidate therefore remains rejected because mean IoU is below the `75%` gate.

The failure pattern shows poor spatial overlap on several validation images, including predictions with near-zero IoU. More epochs alone do not address boundary quality, label consistency, or station-domain coverage.

The repository also contains a pinned YOLO11n COCO detector with 80 classes. A smoke test on 17 station images produced 103 `person` detections, including 13 detections on the Stasiun Angke sample. These counts prove that the checkpoint executes and emits `person` detections; they do not measure precision or recall because the repository has no reviewed object ground truth.

## Scope

This specification covers one independently testable milestone:

1. audit tactile validation errors;
2. repair or reject eligible training and validation labels through human review;
3. build a station-heavier, leakage-safe tactile dataset;
4. fine-tune and select one tactile candidate using validation data only;
5. run the protected test once after the candidate and confidence threshold are locked.

The following work remains outside this milestone:

- fine-tuning the COCO object detector;
- training station-specific hazard classes;
- calibrated depth or metre-based distance output;
- validated left, right, and straight decisions;
- a complete multi-model decision layer;
- Android integration or a mobile-ready claim.

Those components require separate datasets, gates, and implementation plans.

## Safety And Data Invariants

- Keep all 17 protected samples and their ground truth outside every train and validation directory.
- Reject any source or near-duplicate whose hash matches protected data.
- Keep the previously excluded trolley source excluded.
- Use only reviewed data with recorded provenance and compatible licensing.
- Preserve the one-class taxonomy `{0: "tactile_paving"}`.
- Label visible tactile pixels rather than yellow colour in general. Ordinary yellow tiles, paint, platform markings, shadows, and repeating floor textures are negative examples.
- Do not modify protected labels after seeing candidate predictions.
- Do not select a checkpoint, threshold, augmentation, or resolution from protected-test results.
- Missing, stale, low-confidence, or ambiguous perception must later fail closed to `STOP` or `Uncertain`.

## Data Audit

A deterministic audit command will evaluate the current candidate on the ordinary validation split and write a machine-readable per-image report. For every image it records presence classification, IoU, mask coverage, predicted confidence, and a boundary-overlap diagnostic. It also renders side-by-side source, ground-truth, and prediction overlays for human review.

The audit will flag:

- positive images with no predicted mask;
- predictions with IoU below `0.50`;
- negative images with any tactile prediction;
- polygons that are empty, self-intersecting, out of bounds, or implausibly small;
- ambiguous images where visible tactile pixels cannot be reviewed confidently.

Automated flags do not change labels. A human reviewer must approve every corrected annotation, and the existing review manifest must bind that approval to the corrected annotation hash.

## Dataset V4

The first candidate uses a `1:1` public-to-station training ratio to increase station-domain weight while retaining GuideTWSI diversity. The dataset builder will sample only the approved GuideTWSI training pool and reviewed station training samples. It will preserve the existing station validation split and keep protected data separate.

The station training pool should emphasize:

- narrow and distant tactile paths;
- turns and intersections;
- partial occlusion by people or luggage;
- glare, blur, shadows, and low light;
- yellow non-tactile surfaces;
- platform markings, rails, edges, and repeated floor patterns as negatives.

If the reviewed station pool cannot supply these scenarios, training stops at dataset validation and reports the missing categories. The pipeline must not create synthetic safety evidence or reuse protected samples to fill gaps.

## Training Strategy

Candidate A is `tactile-one-class-v4-public1-station1-datafirst`:

- initialization: `models/guidetwsi/yolo11n_tactile.pt`;
- task: instance segmentation;
- image size: `640`;
- maximum epochs: `80`;
- early-stopping patience: `15`;
- seed: `42`;
- single approved class: `tactile_paving`;
- realistic photometric and mild geometric augmentation only.

The run does not continue to 100 epochs after validation stops improving. If Candidate A fails to improve the locked validation metrics after the data audit, the next experiment may use the same dataset and YOLO11n checkpoint at `960` image size. That experiment must include latency and memory measurements. A larger architecture such as YOLO11s-seg requires a separate mobile-performance decision and is not automatic.

## Candidate Selection And Gates

Candidate selection uses only the ordinary validation split. The selection order is:

1. recall;
2. positive mean IoU;
3. lower false-positive rate;
4. lower latency when accuracy is equivalent.

Per-image IoU and the boundary diagnostic identify regressions that an average can hide. The confidence threshold is locked from validation data before the protected test.

The protected gate remains:

- recall at least `90%`;
- positive mean IoU at least `75%`;
- false-positive rate at most `50%`;
- no protected sample used in training or tuning.

The protected evaluator runs once for the locked candidate. A failed gate keeps the status `rejected / not mobile-ready`. A pass means only that tactile segmentation may proceed to the next integration milestone; it does not validate object hazards, depth, navigation decisions, or safe independent use.

## Outputs

The selected candidate directory must contain:

- `best.pt`;
- `metrics.json`;
- `training_config.json`;
- `MODEL_CARD.md`;
- `sha256.txt`;
- `evaluation_report.json` after the protected run.

The repository will also contain the validation audit report, review overlays, dataset manifest, clean Colab notebook, and automated tests for leakage prevention, taxonomy, deterministic selection, and report structure.

## Multi-Model Follow-Up

After the tactile gate passes, the system can use the tactile mask as the walking corridor and intersect it with YOLO11 COCO detections. A person or common object should trigger an obstacle state only when it blocks the corridor or presents another reviewed risk.

Station hazards such as holes, platform edges, rails, platform-train gaps, and drop-offs need a separately labeled model. Metre-based distance needs device-specific calibration. Stable turn guidance needs temporal validation across consecutive frames. The final decision layer must apply this priority order:

1. sensor or inference failure: `STOP` or `Uncertain`;
2. confirmed hazard: `STOP`;
3. object blocking the tactile corridor: obstacle warning or `STOP`;
4. stable tactile direction: straight, left, or right;
5. all ambiguous states: `Uncertain`.

## Acceptance Criteria

- All repository unit tests pass.
- Dataset validation proves zero protected-test leakage and continued trolley exclusion.
- Candidate configuration and model hash are reproducible.
- Validation reports include per-image failure evidence rather than aggregate metrics alone.
- Protected evaluation follows the locked single-run procedure.
- Documentation reports the result without claiming unsupported object, hazard, depth, direction, or mobile capabilities.
