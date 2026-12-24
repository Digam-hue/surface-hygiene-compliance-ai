"""
motion_analyzer.py
──────────────────
Optical flow computation and 2D wipe-action classification.

Supports:
- Dense Farneback optical flow (works on uniform cloths with no corners)
- ROI-restricted flow analysis (ignores background motion outside the surface)
- 2D wipe classification (horizontal, vertical, diagonal, and circular wipes)
"""

from collections import deque
import cv2
import numpy as np


class OpticalFlowComputer:
    """Wraps cv2.calcOpticalFlowFarneback with tuned defaults for surface wiping."""

    PARAMS = dict(
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )

    def __init__(self):
        self._prev_gray = None

    def reset(self):
        """Clear previous frame state."""
        self._prev_gray = None

    def compute(self, frame_bgr):
        """
        Compute dense optical flow between the previous frame and this one.

        Returns:
            np.ndarray (H, W, 2) float32 or None on the very first frame.
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return None

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray,
            gray,
            None,
            **self.PARAMS,
        )
        self._prev_gray = gray
        return flow

    @staticmethod
    def magnitude(flow):
        """Compute per-pixel Euclidean flow magnitude sqrt(dx^2 + dy^2)."""
        return np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)

    @staticmethod
    def mean_magnitude_in_box(mag_map, x1, y1, x2, y2):
        """Average flow magnitude inside a bounding box."""
        region = mag_map[y1:y2, x1:x2]
        if region.size == 0:
            return 0.0
        return float(np.mean(region))

    @staticmethod
    def analyze_roi_flow(flow, mag_map, roi_mask=None, active_pixel_thresh=1.0):
        """
        Analyze optical flow inside an optional binary ROI mask.

        Returns:
            dict with:
                mean_mag: average magnitude across active/ROI pixels
                mean_dx: average horizontal flow vector
                mean_dy: average vertical flow vector
                centroid: (cx, cy) of active motion pixels, or None
                active_mask: boolean mask of pixels exceeding active_pixel_thresh
        """
        if roi_mask is not None:
            valid = roi_mask > 0
        else:
            valid = np.ones(mag_map.shape, dtype=bool)

        if not np.any(valid):
            return {
                "mean_mag": 0.0,
                "mean_dx": 0.0,
                "mean_dy": 0.0,
                "centroid": None,
                "active_mask": np.zeros(mag_map.shape, dtype=bool),
            }

        roi_mags = mag_map[valid]
        active_mask = valid & (mag_map >= active_pixel_thresh)
        active_count = int(np.sum(active_mask))

        if active_count >= 20:
            ys, xs = np.where(active_mask)
            centroid = (float(np.mean(xs)), float(np.mean(ys)))
            mean_mag = float(np.mean(mag_map[active_mask]))
            mean_dx = float(np.mean(flow[:, :, 0][active_mask]))
            mean_dy = float(np.mean(flow[:, :, 1][active_mask]))
        else:
            centroid = None
            mean_mag = float(np.mean(roi_mags))
            mean_dx = float(np.mean(flow[:, :, 0][valid]))
            mean_dy = float(np.mean(flow[:, :, 1][valid]))

        return {
            "mean_mag": mean_mag,
            "mean_dx": mean_dx,
            "mean_dy": mean_dy,
            "centroid": centroid,
            "active_mask": active_mask,
        }


class WipeClassifier:
    """
    Classifies whether motion in a sliding window is a genuine wiping action.

    Supports horizontal, vertical, diagonal, and circular wiping by analyzing:
    1. Average flow magnitude >= flow_thresh
    2. Spatial travel range (max of x_range, y_range) >= x_range_min
    3. Direction reversals >= reversal_min (across X, Y, or 2D velocity dot-product)
    """

    def __init__(
        self,
        window_size=18,
        flow_thresh=1.5,
        reversal_min=2,
        x_range_min=15,
    ):
        self.window_size = window_size
        self.flow_thresh = flow_thresh
        self.reversal_min = reversal_min
        self.x_range_min = x_range_min

        self._positions = deque(maxlen=window_size)
        self._vectors = deque(maxlen=window_size)
        self._flows = deque(maxlen=window_size)
        self.is_cleaning = False

    def update(self, position, flow_mag, velocity_vec=None):
        """
        Process one frame of motion data.

        Args:
            position: (x, y) pixel position (wrist or motion centroid)
            flow_mag: mean optical flow magnitude
            velocity_vec: optional (dx, dy) mean motion vector for 2D reversal checks
        """
        if position is not None:
            self._positions.append((float(position[0]), float(position[1])))
        elif self._positions:
            self._positions.append(self._positions[-1])
        else:
            self._positions.append((0.0, 0.0))

        if velocity_vec is not None:
            self._vectors.append((float(velocity_vec[0]), float(velocity_vec[1])))
        elif len(self._positions) >= 2:
            dx = self._positions[-1][0] - self._positions[-2][0]
            dy = self._positions[-1][1] - self._positions[-2][1]
            self._vectors.append((dx, dy))
        else:
            self._vectors.append((0.0, 0.0))

        self._flows.append(float(flow_mag))

        if len(self._flows) < min(8, self.window_size):
            self.is_cleaning = False
            return False

        self.is_cleaning = self._classify()
        return self.is_cleaning

    def reset(self):
        """Clear sliding window history."""
        self._positions.clear()
        self._vectors.clear()
        self._flows.clear()
        self.is_cleaning = False

    @staticmethod
    def _count_axis_reversals(coords, min_step=1.0):
        if len(coords) < 3:
            return 0
        diffs = np.diff(coords)
        diffs = diffs[np.abs(diffs) >= min_step]
        if len(diffs) < 2:
            return 0
        signs = np.sign(diffs)
        return int(np.sum(np.diff(signs) != 0))

    def _count_vector_reversals(self, min_vec_mag=0.35):
        if len(self._vectors) < 3:
            return 0
        vecs = [
            np.array(v, dtype=np.float32)
            for v in self._vectors
            if np.hypot(v[0], v[1]) >= min_vec_mag
        ]
        if len(vecs) < 2:
            return 0

        reversals = 0
        ref = vecs[0]
        for v in vecs[1:]:
            if float(np.dot(ref, v)) < 0.0:
                reversals += 1
                ref = v
        return reversals

    def _classify(self):
        avg_flow = float(np.mean(self._flows))
        if avg_flow < self.flow_thresh:
            return False

        xs = np.array([p[0] for p in self._positions], dtype=np.float32)
        ys = np.array([p[1] for p in self._positions], dtype=np.float32)

        x_range = float(xs.max() - xs.min())
        y_range = float(ys.max() - ys.min())
        travel_range = max(x_range, y_range)
        if travel_range < self.x_range_min:
            return False

        rev_x = self._count_axis_reversals(xs)
        rev_y = self._count_axis_reversals(ys)
        rev_vec = self._count_vector_reversals()
        reversal_count = max(rev_x, rev_y, rev_vec)

        return reversal_count >= self.reversal_min

    def debug_info(self):
        """Return internal metrics for HUD & WebSocket telemetry."""
        if len(self._positions) < 2:
            return {
                "status": "collecting",
                "frames_in_window": len(self._positions),
                "avg_flow_mag": 0.0,
                "x_range_px": 0.0,
                "y_range_px": 0.0,
                "direction_reversals": 0,
                "is_cleaning": False,
                "flow_ok": False,
                "range_ok": False,
                "reversals_ok": False,
            }

        xs = np.array([p[0] for p in self._positions], dtype=np.float32)
        ys = np.array([p[1] for p in self._positions], dtype=np.float32)
        x_range = float(xs.max() - xs.min())
        y_range = float(ys.max() - ys.min())
        avg_flow = float(np.mean(self._flows))

        rev = max(
            self._count_axis_reversals(xs),
            self._count_axis_reversals(ys),
            self._count_vector_reversals(),
        )

        return {
            "frames_in_window": len(self._positions),
            "avg_flow_mag": round(avg_flow, 2),
            "x_range_px": round(x_range, 1),
            "y_range_px": round(y_range, 1),
            "direction_reversals": rev,
            "is_cleaning": self.is_cleaning,
            "flow_ok": avg_flow >= self.flow_thresh,
            "range_ok": max(x_range, y_range) >= self.x_range_min,
            "reversals_ok": rev >= self.reversal_min,
        }
