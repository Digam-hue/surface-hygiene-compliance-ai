"""
engine_manager.py
─────────────────
Manages background CV workers for each surface zone, streaming annotated
frames, top-down heatmaps, and live telemetry.
"""

import os
import threading
import time
from typing import Any, Dict, Optional
import cv2
import numpy as np

from src.pipeline import CleaningTrackerEngine
from app.database import Database, PROJECT_ROOT


def resolve_video_source(source: str):
    """Resolve camera index or relative/absolute video file path."""
    if str(source).isdigit():
        return int(source)
    if os.path.isabs(source):
        return source
    candidate = os.path.join(PROJECT_ROOT, source)
    if os.path.exists(candidate):
        return candidate
    data_candidate = os.path.join(PROJECT_ROOT, "data", "raw_videos", source)
    if os.path.exists(data_candidate):
        return data_candidate
    upload_candidate = os.path.join(PROJECT_ROOT, "data", "uploads", source)
    if os.path.exists(upload_candidate):
        return upload_candidate
    return candidate


def get_preview_frame_jpeg(source: str, width: int = 640, height: int = 480) -> bytes:
    """Grab a single frame from a video source for ROI calibration."""
    resolved = resolve_video_source(source)
    cap = cv2.VideoCapture(resolved)
    frame = None
    if cap.isOpened():
        ret, f = cap.read()
        if ret:
            frame = cv2.resize(f, (width, height))
    cap.release()

    if frame is None:
        frame = np.full((height, width, 3), (24, 28, 38), dtype=np.uint8)
        cv2.putText(
            frame,
            f"Preview unavailable: {source}",
            (30, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (180, 190, 210),
            2,
        )

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else b""


class ZoneWorker:
    """Background processing thread for a single surface zone."""

    def __init__(self, zone: Dict[str, Any], db: Database):
        self.zone = zone
        self.db = db
        self.zone_id = zone["id"]
        self.session_id: Optional[int] = None

        self.engine = CleaningTrackerEngine(
            frame_w=640,
            frame_h=480,
            roi_points=zone.get("roi_points"),
            config={
                "flow_thresh": zone.get("flow_thresh", 1.5),
                "reversal_min": zone.get("reversal_min", 2),
                "x_range_min": zone.get("x_range_min", 25.0),
                "dirty_timeout": zone.get("dirty_timeout", 0.0),
            },
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.running = False

        self.peak_coverage = 0.0
        self.latest_frame_jpeg: Optional[bytes] = None
        self.latest_heatmap_jpeg: Optional[bytes] = None
        self.latest_telemetry: Dict[str, Any] = {
            "zone_id": self.zone_id,
            "running": False,
            "coverage_pct": 0.0,
            "peak_coverage_pct": 0.0,
            "target_coverage": float(zone.get("target_coverage", 75.0)),
            "fps": 0.0,
            "is_cleaning": False,
            "wipe_events": 0,
            "expired_cells": 0,
            "avg_flow_mag": 0.0,
            "direction_reversals": 0,
            "compliance_status": "IDLE",
        }

    def start(self) -> int:
        if self.running:
            return self.session_id or 0
        self.engine.reset()
        self.peak_coverage = 0.0
        self._stop_event.clear()
        self.session_id = self.db.create_session(self.zone)
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self.session_id

    def stop(self) -> Optional[int]:
        if not self.running:
            return self.session_id
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.running = False

        if self.session_id is not None:
            out_dir = os.path.join(PROJECT_ROOT, "outputs")
            os.makedirs(out_dir, exist_ok=True)
            map_rel = os.path.join("outputs", f"session_{self.session_id}.png")
            map_abs = os.path.join(PROJECT_ROOT, map_rel)
            self.engine.grid.save_map_image(map_abs)
            self.db.finish_session(
                session_id=self.session_id,
                peak_coverage=self.peak_coverage,
                final_coverage=self.engine.grid.get_coverage_percent(),
                wipe_events=self.engine.wipe_events,
                target_coverage=float(self.zone.get("target_coverage", 75.0)),
                map_path=map_rel,
            )
        sid = self.session_id
        self.latest_telemetry["running"] = False
        return sid

    def reset_grid(self):
        self.engine.reset()
        self.peak_coverage = 0.0

    def apply_zone_config(self, zone: Dict[str, Any]):
        self.zone = zone
        self.engine.update_roi(zone.get("roi_points"))
        self.engine.update_config(
            flow_thresh=zone.get("flow_thresh", 1.5),
            reversal_min=zone.get("reversal_min", 2),
            x_range_min=zone.get("x_range_min", 25.0),
            dirty_timeout=zone.get("dirty_timeout", 0.0),
        )
        self.latest_telemetry["target_coverage"] = float(zone.get("target_coverage", 75.0))

    def _loop(self):
        source = resolve_video_source(self.zone["source"])
        cap = cv2.VideoCapture(source)
        is_file = not isinstance(source, int)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_delay = 1.0 / min(max(src_fps, 10.0), 30.0)

        try:
            while not self._stop_event.is_set():
                t_start = time.time()
                ret, frame = cap.read()
                if not ret:
                    if is_file and cap.isOpened():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.engine.flow_computer.reset()
                        continue
                    break

                annotated, tel = self.engine.process_frame(frame, flip=False, draw_hud_overlay=True)
                heatmap = self.engine.grid.render_topdown_map(width=480, height=360)

                cov = tel["coverage_pct"]
                if cov > self.peak_coverage:
                    self.peak_coverage = cov

                target = float(self.zone.get("target_coverage", 75.0))
                if cov >= target:
                    comp_status = "COMPLIANT"
                elif tel["is_cleaning"]:
                    comp_status = "WIPING"
                elif tel["expired_cells"] > 0:
                    comp_status = "EXPIRED"
                else:
                    comp_status = "NEEDS_WIPE"

                ok1, buf1 = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                ok2, buf2 = cv2.imencode(".jpg", heatmap, [cv2.IMWRITE_JPEG_QUALITY, 85])

                with self._lock:
                    if ok1:
                        self.latest_frame_jpeg = buf1.tobytes()
                    if ok2:
                        self.latest_heatmap_jpeg = buf2.tobytes()
                    self.latest_telemetry = {
                        **tel,
                        "zone_id": self.zone_id,
                        "session_id": self.session_id,
                        "running": True,
                        "peak_coverage_pct": round(self.peak_coverage, 1),
                        "target_coverage": target,
                        "compliance_status": comp_status,
                    }

                elapsed = time.time() - t_start
                if is_file and elapsed < frame_delay:
                    time.sleep(frame_delay - elapsed)
        finally:
            cap.release()
            self.running = False

    def get_frame_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self.latest_frame_jpeg

    def get_heatmap_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self.latest_heatmap_jpeg

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.latest_telemetry)


class EngineManager:
    """Registry of ZoneWorkers across all configured surfaces."""

    def __init__(self, db: Database):
        self.db = db
        self._workers: Dict[int, ZoneWorker] = {}
        self._lock = threading.Lock()

    def get_worker(self, zone_id: int) -> Optional[ZoneWorker]:
        zone = self.db.get_zone(zone_id)
        if not zone:
            return None
        with self._lock:
            if zone_id not in self._workers:
                self._workers[zone_id] = ZoneWorker(zone, self.db)
            return self._workers[zone_id]

    def sync_zone(self, zone: Dict[str, Any]):
        with self._lock:
            w = self._workers.get(zone["id"])
            if w:
                w.apply_zone_config(zone)

    def stop_all(self):
        with self._lock:
            for w in self._workers.values():
                if w.running:
                    w.stop()
