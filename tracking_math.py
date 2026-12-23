import cv2
import numpy as np
from config import MIN_MASK_AREA, WIDTH_WINDOW

class TipTracker:
    def __init__(self, process_noise=1e-2, measurement_noise=1e-1):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.initialized = False

    def update(self, tip_xy):
        if tip_xy is not None and not self.initialized:
            self.kf.statePre = np.array([[tip_xy[0]], [tip_xy[1]], [0.], [0.]], dtype=np.float32)
            self.initialized = True
        predicted = self.kf.predict()
        px, py = int(predicted[0].item()), int(predicted[1].item())
        if not self.initialized: return None
        if tip_xy is not None:
            meas = np.array([[np.float32(tip_xy[0])], [np.float32(tip_xy[1])]])
            corr = self.kf.correct(meas)
            return int(corr[0].item()), int(corr[1].item())
        return px, py

def largest_component_and_fill(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    largest = max(contours, key=cv2.contourArea)
    clean_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)
    return clean_mask

def local_width(pts_yx: np.ndarray, anchor_yx: np.ndarray, axis: np.ndarray, window: int = WIDTH_WINDOW) -> float:
    diff = pts_yx - anchor_yx
    proj = diff @ axis
    nearby = diff[np.abs(proj) < window]
    if len(nearby) < 2:
        return 0.0
    perp_axis = np.array([-axis[1], axis[0]], dtype=pts_yx.dtype)
    perp_vals = nearby @ perp_axis
    return float(perp_vals.max() - perp_vals.min())

def get_tip_and_angle(mask: np.ndarray):
    clean = largest_component_and_fill(mask)
    y_idx, x_idx = np.where(clean > 0)
    if len(y_idx) < MIN_MASK_AREA:
        return None

    pts_yx = np.column_stack((y_idx, x_idx)).astype(np.float32)

    mean = pts_yx.mean(axis=0)
    centered = pts_yx - mean
    # 2x2 covariance eigendecomposition in float64 avoids precision loss and N x 2 SVD allocation
    cov = np.einsum("ij,ik->jk", centered, centered, dtype=np.float64)
    _, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, 1].astype(np.float32)

    projections = centered @ axis
    end_a, end_b = pts_yx[np.argmax(projections)], pts_yx[np.argmin(projections)]
    width_a, width_b = local_width(pts_yx, end_a, axis), local_width(pts_yx, end_b, axis)

    h, w = mask.shape
    margin_a = min(end_a[1], w - end_a[1], end_a[0], h - end_a[0])
    margin_b = min(end_b[1], w - end_b[1], end_b[0], h - end_b[0])

    max_w, max_m = max(width_a, width_b) + 1e-6, max(margin_a, margin_b) + 1e-6
    score_a = (1 - width_a / max_w) * 0.7 + (margin_a / max_m) * 0.3
    score_b = (1 - width_b / max_w) * 0.7 + (margin_b / max_m) * 0.3

    tip_yx, base_yx = (end_a, end_b) if score_a > score_b else (end_b, end_a)
    if np.dot(axis, tip_yx - base_yx) < 0:
        axis = -axis
    return int(tip_yx[1]), int(tip_yx[0]), int(base_yx[1]), int(base_yx[0]), float(np.degrees(np.arctan2(axis[0], axis[1])))