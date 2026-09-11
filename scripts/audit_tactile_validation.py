from __future__ import annotations

import cv2
import numpy as np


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
