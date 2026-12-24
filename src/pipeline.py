"""
pipeline.py
───────────
Unified Cleaning Tracker CV Engine + CLI runner.

Can be used:
1. Programmatically by the FastAPI backend (`CleaningTrackerEngine.process_frame`)
2. From the command line (`python src/pipeline.py --source data/raw_videos/cleaning.mp4`)
"""

import argparse
from collections import deque
import os
import sys
import time
import cv2
import numpy as np

# Ensure local imports work whether invoked as `python src/pipeline.py` or `import src.pipeline`
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from motion_analyzer import OpticalFlowComputer, WipeClassifier
from surface_mapper import SurfaceGrid

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    mp = None
    HAS_MEDIAPIPE = False


DEFAULT_CONFIG = {
    "frame_width": 640,
    "frame_height": 480,
    "window_size": 18,
    "flow_thresh": 1.5,
    "reversal_min": 2,
    "x_range_min": 15,
    "grid_rows": 12,
    "grid_cols": 16,
    "dirty_timeout": 0.0,
    "overlay_alpha": 0.35,
    "show_debug_info": True,
    "show_grid": True,
    "use_mediapipe": False,
}


class CleaningTrackerEngine:
    """Stateful CV engine that processes one BGR frame at a time."""

    def __init__(self, frame_w=640, frame_h=480, roi_points=None, config=None):
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)

        self.flow_computer = OpticalFlowComputer()
        self.classifier = WipeClassifier(
            window_size=self.cfg["window_size"],
            flow_thresh=self.cfg["flow_thresh"],
            reversal_min=self.cfg["reversal_min"],
            x_range_min=self.cfg["x_range_min"],
        )
        self.grid = SurfaceGrid(
            self.frame_w,
            self.frame_h,
            rows=self.cfg["grid_rows"],
            cols=self.cfg["grid_cols"],
            roi_points=roi_points,
            dirty_timeout=self.cfg["dirty_timeout"],
        )

        self.frame_times = deque(maxlen=30)
        self.frame_count = 0
        self.wipe_events = 0
        self._was_cleaning = False

        self._hand_detector = None
        if self.cfg.get("use_mediapipe") and HAS_MEDIAPIPE:
            self._hand_detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.65,
                min_tracking_confidence=0.5,
            )

    def update_roi(self, roi_points):
        """Update 4-point ROI polygon in pixel coordinates."""
        self.grid.set_roi(roi_points)

    def update_config(self, **kwargs):
        """Update runtime thresholds without losing grid state."""
        for k, v in kwargs.items():
            self.cfg[k] = v
        if "flow_thresh" in kwargs:
            self.classifier.flow_thresh = float(kwargs["flow_thresh"])
        if "reversal_min" in kwargs:
            self.classifier.reversal_min = int(kwargs["reversal_min"])
        if "x_range_min" in kwargs:
            self.classifier.x_range_min = float(kwargs["x_range_min"])
        if "dirty_timeout" in kwargs:
            self.grid.dirty_timeout = float(kwargs["dirty_timeout"])

    def reset(self):
        """Reset surface grid, classifier, and flow state."""
        self.flow_computer.reset()
        self.classifier.reset()
        self.grid.reset()
        self.wipe_events = 0
        self._was_cleaning = False

    def close(self):
        if self._hand_detector is not None:
            self._hand_detector.close()
            self._hand_detector = None

    def process_frame(self, frame_bgr, flip=False, draw_hud_overlay=True):
        """
        Process a single BGR frame.

        Returns:
            (annotated_frame, telemetry_dict)
        """
        t0 = time.time()
        frame = cv2.resize(frame_bgr, (self.frame_w, self.frame_h))
        if flip:
            frame = cv2.flip(frame, 1)

        now = time.time()
        self.grid.expire_stale_cells(now=now)

        flow = self.flow_computer.compute(frame)
        is_cleaning = False
        debug_info = self.classifier.debug_info()
        motion_center = None

        if flow is not None:
            flow_mag = OpticalFlowComputer.magnitude(flow)
            roi_stats = OpticalFlowComputer.analyze_roi_flow(
                flow,
                flow_mag,
                roi_mask=self.grid.roi_mask,
                active_pixel_thresh=max(0.6, self.classifier.flow_thresh * 0.5),
            )

            motion_center = roi_stats["centroid"]
            mean_mag = roi_stats["mean_mag"]
            vel_vec = (roi_stats["mean_dx"], roi_stats["mean_dy"])

            # Optional MediaPipe wrist refinement if enabled
            if self._hand_detector is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = self._hand_detector.process(rgb)
                rgb.flags.writeable = True
                if res.multi_hand_landmarks:
                    lm = res.multi_hand_landmarks[0]
                    wrist = lm.landmark[mp.solutions.hands.HandLandmark.WRIST]
                    motion_center = (wrist.x * self.frame_w, wrist.y * self.frame_h)

            if motion_center is not None or mean_mag >= 0.4:
                is_cleaning = self.classifier.update(motion_center, mean_mag, velocity_vec=vel_vec)
            else:
                self.classifier.update(None, mean_mag, velocity_vec=(0.0, 0.0))

            debug_info = self.classifier.debug_info()

            if is_cleaning:
                if not self._was_cleaning:
                    self.wipe_events += 1
                marked = self.grid.mark_cleaned_mask(roi_stats["active_mask"], min_fill_ratio=0.06, now=now)
                if marked == 0 and motion_center is not None:
                    self.grid.mark_cleaned(motion_center[0], motion_center[1], radius_cells=1, now=now)

            self._was_cleaning = is_cleaning

        annotated = self.grid.draw_overlay(
            frame,
            alpha=self.cfg["overlay_alpha"],
            show_grid=self.cfg["show_grid"],
        )

        if motion_center is not None:
            dot_color = (0, 255, 100) if is_cleaning else (0, 165, 255)
            cv2.circle(annotated, (int(motion_center[0]), int(motion_center[1])), 8, dot_color, -1)

        self.frame_times.append(max(time.time() - t0, 1e-4))
        self.frame_count += 1
        fps = len(self.frame_times) / sum(self.frame_times)
        coverage = self.grid.get_coverage_percent()

        if draw_hud_overlay:
            annotated = draw_hud(
                annotated,
                fps=fps,
                coverage=coverage,
                motion_detected=motion_center is not None,
                is_cleaning=is_cleaning,
                debug_info=debug_info,
                show_debug=self.cfg["show_debug_info"],
            )

        telemetry = {
            "frame_count": self.frame_count,
            "fps": round(fps, 1),
            "coverage_pct": round(coverage, 1),
            "is_cleaning": bool(is_cleaning),
            "motion_detected": motion_center is not None,
            "wipe_events": self.wipe_events,
            "expired_cells": self.grid.expired_count,
            "avg_flow_mag": debug_info.get("avg_flow_mag", 0.0),
            "direction_reversals": debug_info.get("direction_reversals", 0),
            "x_range_px": debug_info.get("x_range_px", 0.0),
            "y_range_px": debug_info.get("y_range_px", 0.0),
        }
        return annotated, telemetry


def draw_hud(frame, fps, coverage, motion_detected, is_cleaning, debug_info, show_debug=True):
    """Draw compact status HUD onto the frame."""
    h, w = frame.shape[:2]
    hud_bg = frame.copy()
    cv2.rectangle(hud_bg, (0, 0), (w, 96), (10, 12, 18), -1)
    frame = cv2.addWeighted(hud_bg, 0.55, frame, 0.45, 0)

    fps_color = (0, 255, 100) if fps >= 10 else ((0, 220, 255) if fps >= 3 else (0, 80, 255))
    cv2.putText(frame, f"FPS: {fps:.1f}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, fps_color, 2)

    cov_color = (0, 255, 100) if coverage >= 80 else (0, 180, 255)
    cv2.putText(frame, f"Cleaned: {coverage:.1f}%", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cov_color, 2)

    if is_cleaning:
        status, color = "WIPING DETECTED", (0, 255, 100)
    elif motion_detected:
        status, color = "Motion (not wiping)", (0, 180, 255)
    else:
        status, color = "Idle", (160, 165, 175)
    cv2.putText(frame, status, (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if show_debug and isinstance(debug_info, dict):
        mag = debug_info.get("avg_flow_mag", 0.0)
        rev = debug_info.get("direction_reversals", 0)
        xr = debug_info.get("x_range_px", 0.0)
        yr = debug_info.get("y_range_px", 0.0)
        cv2.putText(frame, f"Flow: {mag:.2f}", (w - 200, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 210, 220), 1)
        cv2.putText(frame, f"Range: {max(xr, yr):.0f}px", (w - 200, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 210, 220), 1)
        cv2.putText(frame, f"Reversals: {rev}", (w - 200, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 210, 220), 1)

    return frame


def run(source=None, output_path=None, flip=False, headless=False, config=None):
    """CLI entry point for processing a video file or webcam."""
    if source is None:
        source = os.path.join(PROJECT_ROOT, "data", "raw_videos", "cleaning.mp4")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")

    cfg = {**DEFAULT_CONFIG, **(config or {})}
    engine = CleaningTrackerEngine(
        frame_w=cfg["frame_width"],
        frame_h=cfg["frame_height"],
        config=cfg,
    )

    writer = None
    if output_path:
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps_src, (cfg["frame_width"], cfg["frame_height"]))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated, _ = engine.process_frame(frame, flip=flip)
            if writer:
                writer.write(annotated)
            if not headless:
                cv2.imshow("Cleaning Tracker — Q quit | R reset | S save", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    engine.reset()
                elif key == ord("s"):
                    os.makedirs(os.path.join(PROJECT_ROOT, "outputs"), exist_ok=True)
                    engine.grid.save_map_image(os.path.join(PROJECT_ROOT, "outputs", f"cleaning_map_{int(time.time())}.png"))
    finally:
        os.makedirs(os.path.join(PROJECT_ROOT, "outputs"), exist_ok=True)
        engine.grid.save_map_image(os.path.join(PROJECT_ROOT, "outputs", "final_cleaning_map.png"))
        engine.close()
        cap.release()
        if writer:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()

    return {
        "frames": engine.frame_count,
        "coverage_pct": round(engine.grid.get_coverage_percent(), 1),
        "wipe_events": engine.wipe_events,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cleaning Action Tracker CLI")
    parser.add_argument("--source", default=os.path.join(PROJECT_ROOT, "data", "raw_videos", "cleaning.mp4"))
    parser.add_argument("--output", default=None)
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--flow-thresh", type=float, default=DEFAULT_CONFIG["flow_thresh"])
    parser.add_argument("--reversals", type=int, default=DEFAULT_CONFIG["reversal_min"])
    args = parser.parse_args()

    src = int(args.source) if str(args.source).isdigit() else args.source
    summary = run(
        source=src,
        output_path=args.output,
        flip=args.flip,
        headless=args.headless,
        config={"flow_thresh": args.flow_thresh, "reversal_min": args.reversals},
    )
    print("Session Summary:", summary)
