# Tactile candidate tactile-one-class-v3-public2-station1

Status: `mobile_export_rejected`. This candidate is not approved for deployment or safe walking.

## Scope

- Dataset: `tactile-v3-public2-station1`
- Task: instance segmentation
- Only label: `tactile_paving`
- Initialization: GuideTWSI `79f0bb39a354dd66d367bb5b97184df626c85f91568456e099e49a8cdbfcd878`
- Checkpoint SHA-256: `acb3b61192ad4ca92cc05f00051b04287ad62d1931eed78930075e555027660c`
- Training: Tesla T4, 55 epochs with early stopping, 7,420.44 seconds

## Validation

- Mask mAP50: 85.75%
- Mask mAP50-95: 73.01%
- Mask precision: 94.11%
- Mask recall: 76.80%

At locked confidence `0.05`, the 17-image protected test produced 100.00% recall, 62.39% positive mean IoU, 78.57% precision, and a 50.00% false-positive rate. Mean IoU remains below the 75% gate.

## Limitations

This checkpoint does not detect people, common objects, holes, platform edges, rails, train-platform gaps, drop-offs, turn direction, or metric distance. A complete system requires a separate COCO object detector, station-hazard model, calibrated depth, temporal checks, and a decision layer. Hazard must override direction; stale frames, camera failure, low confidence, or ambiguity must return `STOP` or `Uncertain`.

Protected ground truth was not used for training or threshold tuning. The excluded trolley source remains excluded. Failure cases require new legal training examples rather than reuse of protected samples.
