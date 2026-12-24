"""Unit and API tests for CleanTrack AI."""

import time
import numpy as np
from fastapi.testclient import TestClient

from src.motion_analyzer import WipeClassifier
from src.surface_mapper import SurfaceGrid
from app.main import app


def test_wipe_classifier_horizontal_and_vertical():
    clf = WipeClassifier(window_size=12, flow_thresh=1.5, reversal_min=2, x_range_min=20)

    # Horizontal back-and-forth wipe
    xs = [100, 115, 130, 145, 130, 115, 100, 115, 135, 150, 130, 110]
    res = False
    for x in xs:
        res = clf.update((x, 200), flow_mag=3.0)
    assert res is True

    # Vertical back-and-forth wipe
    clf.reset()
    ys = [100, 120, 140, 160, 140, 120, 100, 120, 145, 160, 135, 110]
    res_v = False
    for y in ys:
        res_v = clf.update((200, y), flow_mag=3.0)
    assert res_v is True


def test_wipe_classifier_rejects_monotonic_walk():
    clf = WipeClassifier(window_size=12, flow_thresh=1.5, reversal_min=2, x_range_min=20)
    res = False
    for i in range(12):
        res = clf.update((100 + i * 15, 200), flow_mag=4.0)
    assert res is False


def test_surface_grid_homography_and_dirty_timeout():
    roi = [[100, 100], [500, 100], [540, 400], [60, 400]]
    grid = SurfaceGrid(640, 480, rows=4, cols=4, roi_points=roi, dirty_timeout=0.05)

    t0 = time.time()
    grid.mark_cleaned(300, 250, radius_cells=0, now=t0)
    assert grid.get_coverage_percent() > 0.0

    # Before timeout
    assert grid.expire_stale_cells(now=t0 + 0.01) == 0
    assert grid.get_coverage_percent() > 0.0

    # After timeout
    expired = grid.expire_stale_cells(now=t0 + 0.2)
    assert expired >= 1
    assert grid.get_coverage_percent() == 0.0


def test_surface_grid_mark_cleaned_mask():
    grid = SurfaceGrid(320, 240, rows=4, cols=4)
    mask = np.zeros((240, 320), dtype=bool)
    mask[0:60, 0:80] = True
    marked = grid.mark_cleaned_mask(mask, min_fill_ratio=0.5)
    assert marked == 1
    assert np.isclose(grid.get_coverage_percent(), 6.25)


def test_api_endpoints():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r_zones = client.get("/api/zones")
    assert r_zones.status_code == 200
    assert len(r_zones.json()["zones"]) >= 1

    r_videos = client.get("/api/videos")
    assert r_videos.status_code == 200
    assert "videos" in r_videos.json()

    r_sessions = client.get("/api/sessions")
    assert r_sessions.status_code == 200
    assert "sessions" in r_sessions.json()
