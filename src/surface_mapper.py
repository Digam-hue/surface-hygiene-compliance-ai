"""
surface_mapper.py
─────────────────
Tracks which regions of a surface have been cleaned using a 4-point ROI
and homography perspective transform into a top-down grid.

Features:
- 4-corner ROI calibration (maps angled camera view -> flat top-down surface)
- Per-cell clean state, clean count, and hygiene decay (dirty_timeout)
- Perspective-projected overlay onto camera frames
- Standalone top-down heatmap rendering and PNG export
"""

import time
import cv2
import numpy as np


class SurfaceGrid:
    """Divides a calibrated 4-point surface ROI into a top-down grid."""

    def __init__(
        self,
        frame_width,
        frame_height,
        rows=12,
        cols=16,
        roi_points=None,
        dirty_timeout=0.0,
    ):
        self.frame_w = int(frame_width)
        self.frame_h = int(frame_height)
        self.rows = int(rows)
        self.cols = int(cols)
        self.dirty_timeout = float(dirty_timeout)

        self.cleaned = np.zeros((self.rows, self.cols), dtype=bool)
        self.clean_count = np.zeros((self.rows, self.cols), dtype=np.int32)
        self.last_cleaned_at = np.zeros((self.rows, self.cols), dtype=np.float64)
        self.expired_count = 0

        # Canonical top-down canvas dimensions (each cell = 30x30 px)
        self.top_cell_px = 30
        self.top_w = self.cols * self.top_cell_px
        self.top_h = self.rows * self.top_cell_px

        self.roi_points = None
        self.roi_mask = None
        self._H = None       # camera -> top-down
        self._H_inv = None   # top-down -> camera
        self.set_roi(roi_points)

    def set_roi(self, roi_points=None):
        """
        Configure 4-corner ROI in [TL, TR, BR, BL] pixel coordinates.
        If None, defaults to the full frame.
        """
        if roi_points is None or len(roi_points) != 4:
            pts = np.array(
                [
                    [0, 0],
                    [self.frame_w - 1, 0],
                    [self.frame_w - 1, self.frame_h - 1],
                    [0, self.frame_h - 1],
                ],
                dtype=np.float32,
            )
        else:
            pts = np.array(roi_points, dtype=np.float32).reshape(4, 2)
            pts[:, 0] = np.clip(pts[:, 0], 0, self.frame_w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, self.frame_h - 1)

        self.roi_points = pts

        # Build binary mask in camera space
        mask = np.zeros((self.frame_h, self.frame_w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
        self.roi_mask = mask

        dst = np.array(
            [
                [0, 0],
                [self.top_w - 1, 0],
                [self.top_w - 1, self.top_h - 1],
                [0, self.top_h - 1],
            ],
            dtype=np.float32,
        )
        self._H = cv2.getPerspectiveTransform(pts, dst)
        self._H_inv = cv2.getPerspectiveTransform(dst, pts)

    def pixel_to_cell(self, px, py):
        """Project a camera pixel (px, py) via homography to top-down (row, col)."""
        pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
        warped = cv2.perspectiveTransform(pt, self._H)[0, 0]
        col = int(np.clip(warped[0] // self.top_cell_px, 0, self.cols - 1))
        row = int(np.clip(warped[1] // self.top_cell_px, 0, self.rows - 1))
        return row, col

    def mark_cleaned(self, px, py, radius_cells=1, now=None):
        """Mark the projected cell and its neighborhood as cleaned."""
        now = time.time() if now is None else float(now)
        center_row, center_col = self.pixel_to_cell(px, py)

        for dr in range(-radius_cells, radius_cells + 1):
            for dc in range(-radius_cells, radius_cells + 1):
                r = int(np.clip(center_row + dr, 0, self.rows - 1))
                c = int(np.clip(center_col + dc, 0, self.cols - 1))
                self.cleaned[r, c] = True
                self.clean_count[r, c] += 1
                self.last_cleaned_at[r, c] = now

    def mark_cleaned_mask(self, active_mask, min_fill_ratio=0.08, now=None):
        """
        Warp a boolean active-motion mask from camera space to top-down grid space
        and mark cells whose active pixel ratio >= min_fill_ratio.
        """
        if active_mask is None or not np.any(active_mask):
            return 0

        now = time.time() if now is None else float(now)
        mask_u8 = (active_mask.astype(np.uint8)) * 255
        warped = cv2.warpPerspective(
            mask_u8,
            self._H,
            (self.top_w, self.top_h),
            flags=cv2.INTER_NEAREST,
        )

        # Downsample into (rows, cols) by averaging each cell block
        cell_area = float(self.top_cell_px * self.top_cell_px)
        marked = 0
        for r in range(self.rows):
            y1 = r * self.top_cell_px
            y2 = y1 + self.top_cell_px
            for c in range(self.cols):
                x1 = c * self.top_cell_px
                x2 = x1 + self.top_cell_px
                active_px = np.count_nonzero(warped[y1:y2, x1:x2])
                if (active_px / cell_area) >= min_fill_ratio:
                    self.cleaned[r, c] = True
                    self.clean_count[r, c] += 1
                    self.last_cleaned_at[r, c] = now
                    marked += 1
        return marked

    def expire_stale_cells(self, now=None):
        """
        If dirty_timeout > 0, revert cells that have not been wiped within
        dirty_timeout seconds back to uncleaned.
        """
        if self.dirty_timeout <= 0:
            self.expired_count = 0
            return 0

        now = time.time() if now is None else float(now)
        stale = self.cleaned & ((now - self.last_cleaned_at) > self.dirty_timeout)
        count = int(np.sum(stale))
        if count > 0:
            self.cleaned[stale] = False
        self.expired_count = count
        return count

    def get_coverage_percent(self):
        """Return percentage of surface cells currently marked clean."""
        total = self.rows * self.cols
        if total == 0:
            return 0.0
        return 100.0 * float(np.sum(self.cleaned)) / float(total)

    def _build_topdown_canvas(self, dark_bg=True):
        """Build the top-down grid image (used for both overlay and heatmap)."""
        bg_color = (20, 24, 33) if dark_bg else (255, 255, 255)
        canvas = np.full((self.top_h, self.top_w, 3), bg_color, dtype=np.uint8)

        for r in range(self.rows):
            for c in range(self.cols):
                x1 = c * self.top_cell_px
                y1 = r * self.top_cell_px
                x2 = x1 + self.top_cell_px
                y2 = y1 + self.top_cell_px

                if self.cleaned[r, c]:
                    intensity = min(140 + int(self.clean_count[r, c]) * 18, 255)
                    color = (40, intensity, 80) if dark_bg else (30, max(100, 220 - int(self.clean_count[r, c]) * 10), 30)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
                elif self.clean_count[r, c] > 0:
                    # Previously cleaned, now expired due to dirty_timeout
                    color = (0, 120, 210) if dark_bg else (200, 220, 255)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)

        return canvas

    def draw_overlay(self, frame, alpha=0.35, show_grid=True):
        """
        Project the top-down cleaned grid back onto the camera frame via inverse
        homography, and draw the ROI polygon border.
        """
        top_overlay = np.zeros((self.top_h, self.top_w, 3), dtype=np.uint8)

        for r in range(self.rows):
            for c in range(self.cols):
                x1 = c * self.top_cell_px
                y1 = r * self.top_cell_px
                x2 = x1 + self.top_cell_px
                y2 = y1 + self.top_cell_px
                if self.cleaned[r, c]:
                    g = min(180 + int(self.clean_count[r, c]) * 10, 255)
                    cv2.rectangle(top_overlay, (x1, y1), (x2, y2), (20, g, 60), -1)
                elif self.clean_count[r, c] > 0:
                    # Expired cell indicator (amber)
                    cv2.rectangle(top_overlay, (x1, y1), (x2, y2), (0, 140, 255), -1)

        if show_grid:
            grid_color = (90, 95, 110)
            for c in range(self.cols + 1):
                x = min(c * self.top_cell_px, self.top_w - 1)
                cv2.line(top_overlay, (x, 0), (x, self.top_h - 1), grid_color, 1)
            for r in range(self.rows + 1):
                y = min(r * self.top_cell_px, self.top_h - 1)
                cv2.line(top_overlay, (0, y), (self.top_w - 1, y), grid_color, 1)

        warped_overlay = cv2.warpPerspective(
            top_overlay,
            self._H_inv,
            (self.frame_w, self.frame_h),
        )

        # Blend only where warped_overlay is non-zero (inside ROI)
        mask = np.any(warped_overlay > 0, axis=2)
        result = frame.copy()
        if np.any(mask):
            blended = cv2.addWeighted(warped_overlay, alpha, frame, 1.0 - alpha, 0)
            result[mask] = blended[mask]

        # Draw ROI polygon outline
        if self.roi_points is not None:
            pts_i = self.roi_points.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(result, [pts_i], isClosed=True, color=(0, 220, 255), thickness=2)
            for idx, (px, py) in enumerate(self.roi_points.astype(np.int32)):
                cv2.circle(result, (int(px), int(py)), 5, (0, 220, 255), -1)

        return result

    def render_topdown_map(self, width=480, height=360):
        """Render a crisp standalone top-down heatmap for dashboard & export."""
        canvas = self._build_topdown_canvas(dark_bg=True)

        # Draw grid lines
        for c in range(self.cols + 1):
            x = min(c * self.top_cell_px, self.top_w - 1)
            cv2.line(canvas, (x, 0), (x, self.top_h - 1), (45, 52, 68), 1)
        for r in range(self.rows + 1):
            y = min(r * self.top_cell_px, self.top_h - 1)
            cv2.line(canvas, (0, y), (self.top_w - 1, y), (45, 52, 68), 1)

        resized = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_NEAREST)

        cov = self.get_coverage_percent()
        cv2.rectangle(resized, (0, height - 34), (width, height), (12, 15, 22), -1)
        cv2.putText(
            resized,
            f"Top-Down Surface Coverage: {cov:.1f}%",
            (12, height - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 230, 245),
            1,
            cv2.LINE_AA,
        )
        return resized

    def save_map_image(self, path):
        """Save standalone top-down heatmap PNG."""
        img = self.render_topdown_map(width=640, height=480)
        cv2.imwrite(path, img)
        return path

    def reset(self):
        """Reset all cleaning history."""
        self.cleaned[:] = False
        self.clean_count[:] = 0
        self.last_cleaned_at[:] = 0.0
        self.expired_count = 0
