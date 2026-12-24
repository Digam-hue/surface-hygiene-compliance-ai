"""
database.py
───────────
SQLite persistence for surface zones and cleaning compliance sessions.
"""

import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "data", "cleaning_platform.db")


class Database:
    """Thread-safe SQLite wrapper for zones and cleaning sessions."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_defaults()

    def _init_schema(self):
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS zones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    roi_points TEXT,
                    flow_thresh REAL DEFAULT 1.5,
                    reversal_min INTEGER DEFAULT 2,
                    x_range_min REAL DEFAULT 25.0,
                    dirty_timeout REAL DEFAULT 0.0,
                    target_coverage REAL DEFAULT 75.0,
                    created_at REAL NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    zone_id INTEGER NOT NULL,
                    zone_name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    duration_sec REAL DEFAULT 0.0,
                    peak_coverage_pct REAL DEFAULT 0.0,
                    final_coverage_pct REAL DEFAULT 0.0,
                    wipe_events INTEGER DEFAULT 0,
                    target_coverage REAL DEFAULT 75.0,
                    status TEXT NOT NULL DEFAULT 'IN_PROGRESS',
                    map_path TEXT,
                    FOREIGN KEY (zone_id) REFERENCES zones(id)
                )
                """
            )
            self._conn.commit()

    def _seed_defaults(self):
        with self._lock:
            cur = self._conn.cursor()
            count = cur.execute("SELECT COUNT(*) FROM zones").fetchone()[0]
            if count > 0:
                return

            now = time.time()
            default_roi = json.dumps([[80, 90], [560, 90], [580, 430], [60, 430]])
            cur.execute(
                """
                INSERT INTO zones (name, source, roi_points, flow_thresh, reversal_min, x_range_min, dirty_timeout, target_coverage, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("Prep Table A (Demo 1)", "cleaning.mp4", default_roi, 1.5, 2, 15.0, 0.0, 70.0, now),
            )
            cur.execute(
                """
                INSERT INTO zones (name, source, roi_points, flow_thresh, reversal_min, x_range_min, dirty_timeout, target_coverage, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("Countertop B (Demo 2)", "cleaning2.mp4", default_roi, 1.5, 2, 15.0, 60.0, 75.0, now),
            )
            self._conn.commit()

    @staticmethod
    def _row_to_zone(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["roi_points"] = json.loads(d["roi_points"]) if d.get("roi_points") else None
        return d

    def list_zones(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM zones ORDER BY id ASC").fetchall()
            return [self._row_to_zone(r) for r in rows]

    def get_zone(self, zone_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM zones WHERE id = ?", (zone_id,)).fetchone()
            return self._row_to_zone(row) if row else None

    def create_zone(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            roi_json = json.dumps(data.get("roi_points")) if data.get("roi_points") else None
            now = time.time()
            cur = self._conn.execute(
                """
                INSERT INTO zones (name, source, roi_points, flow_thresh, reversal_min, x_range_min, dirty_timeout, target_coverage, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["name"],
                    data["source"],
                    roi_json,
                    float(data.get("flow_thresh", 1.5)),
                    int(data.get("reversal_min", 2)),
                    float(data.get("x_range_min", 25.0)),
                    float(data.get("dirty_timeout", 0.0)),
                    float(data.get("target_coverage", 75.0)),
                    now,
                ),
            )
            self._conn.commit()
            zone_id = cur.lastrowid
        return self.get_zone(zone_id)

    def update_zone(self, zone_id: int, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        existing = self.get_zone(zone_id)
        if not existing:
            return None

        roi_points = data["roi_points"] if "roi_points" in data else existing["roi_points"]
        roi_json = json.dumps(roi_points) if roi_points is not None else None

        with self._lock:
            self._conn.execute(
                """
                UPDATE zones
                SET name = ?, source = ?, roi_points = ?, flow_thresh = ?,
                    reversal_min = ?, x_range_min = ?, dirty_timeout = ?, target_coverage = ?
                WHERE id = ?
                """,
                (
                    data.get("name", existing["name"]),
                    data.get("source", existing["source"]),
                    roi_json,
                    float(data.get("flow_thresh", existing["flow_thresh"])),
                    int(data.get("reversal_min", existing["reversal_min"])),
                    float(data.get("x_range_min", existing["x_range_min"])),
                    float(data.get("dirty_timeout", existing["dirty_timeout"])),
                    float(data.get("target_coverage", existing["target_coverage"])),
                    zone_id,
                ),
            )
            self._conn.commit()
        return self.get_zone(zone_id)

    def delete_zone(self, zone_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM zones WHERE id = ?", (zone_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def create_session(self, zone: Dict[str, Any]) -> int:
        with self._lock:
            now = time.time()
            cur = self._conn.execute(
                """
                INSERT INTO sessions (zone_id, zone_name, source, started_at, target_coverage, status)
                VALUES (?, ?, ?, ?, ?, 'IN_PROGRESS')
                """,
                (zone["id"], zone["name"], zone["source"], now, float(zone["target_coverage"])),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def finish_session(
        self,
        session_id: int,
        peak_coverage: float,
        final_coverage: float,
        wipe_events: int,
        target_coverage: float,
        map_path: Optional[str] = None,
    ):
        with self._lock:
            row = self._conn.execute("SELECT started_at FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if not row:
                return
            ended_at = time.time()
            duration = max(0.0, ended_at - float(row["started_at"]))
            status = "PASS" if peak_coverage >= target_coverage else "FAIL"
            self._conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?, duration_sec = ?, peak_coverage_pct = ?,
                    final_coverage_pct = ?, wipe_events = ?, status = ?, map_path = ?
                WHERE id = ?
                """,
                (
                    ended_at,
                    round(duration, 1),
                    round(peak_coverage, 1),
                    round(final_coverage, 1),
                    int(wipe_events),
                    status,
                    map_path,
                    session_id,
                ),
            )
            self._conn.commit()

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return dict(row) if row else None
