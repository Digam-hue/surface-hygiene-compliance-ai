# CleanTrack AI — Surface Hygiene & Cleaning Compliance Platform

A full-stack, real-time Computer Vision platform that verifies whether surfaces (tables, counters, floors, sanitization stations) are **genuinely wiped and cleaned**—distinguishing active cleaning strokes from background movement, static touch, or passing pedestrians—and tracks spatial coverage on a **perspective-corrected top-down heatmap**.

Built as an end-to-end deployable platform with **FastAPI**, **OpenCV (Dense Optical Flow + Homography)**, **WebSockets**, **SQLite**, and a zero-build **HTML5 / Vanilla JS** operations dashboard.

---

## Visual Preview

| Live Surface Tracking | Top-Down Compliance Heatmap |
| :---: | :---: |
| ![Live Surface Tracking](outputs/Live_Surface_Tracking.png) | ![Top-Down Compliance Heatmap](outputs/session_7.png) |

---

## Why CleanTrack AI?

In commercial kitchens, hospitals, laboratories, and hospitality facilities, simple motion detection fails because:
- Someone walking past a counter or resting a hand on a table triggers false "cleaned" events.
- Angled CCTV cameras distort surface area, making raw pixel grids inaccurate.
- Facility managers need **auditable compliance proof** (coverage %, timestamps, pass/fail logs, and visual maps), not just raw video.

**CleanTrack AI** solves this with a 3-stage CV + compliance pipeline:
1. **Active-Region Dense Optical Flow** (`src/motion_analyzer.py`) — Isolates moving pixels inside a calibrated surface ROI so large static backgrounds never dilute small mop/cloth motions.
2. **2D Wipe Action Classifier** (`WipeClassifier`) — Confirms genuine wiping by requiring sustained motion magnitude, minimum stroke travel (`x_range_min`), and back-and-forth direction reversals across X, Y, or 2D velocity vectors (supporting horizontal, vertical, diagonal, and circular wipes).
3. **Homography Top-Down Mapping & Hygiene Decay** (`src/surface_mapper.py`) — Warps the 4-corner camera ROI into a flat top-down grid, tracks clean counts per cell, and supports configurable `dirty_timeout` expiration.

---

## Platform Features

- **Live Dual-Viewport Dashboard (`http://localhost:8000`)**
  - **Left:** Live annotated camera stream with homography-projected grid overlay and active motion centroid.
  - **Right:** Real-time **Top-Down Surface Heatmap** showing cleaned vs. uncleaned vs. expired cells.
- **Browser-Based 4-Point ROI Calibrator**
  - Click 4 corners (`Top-Left → Top-Right → Bottom-Right → Bottom-Left`) directly on the camera preview to calibrate any angled surface without touching code.
- **Multi-Zone & Video Source Management**
  - Monitor multiple surfaces, switch between sample clips (`cleaning.mp4`, `cleaning2.mp4`), upload custom `.mp4/.avi/.mov` videos, or connect a live webcam (`0`).
- **Real-Time WebSocket Telemetry & Tuning**
  - Live FPS, Surface Coverage %, Peak Coverage %, Wipe Events, Avg Flow (`px/f`), Direction Reversals, and Compliance Status (`IDLE`, `WIPING`, `NEEDS_WIPE`, `COMPLIANT`, `EXPIRED`).
  - Adjust `flow_thresh`, `reversal_min`, `x_range_min` (Min Stroke Length), `dirty_timeout`, and `target_coverage` at runtime.
- **Compliance Audit History & Exports**
  - Every monitoring session is persisted in SQLite (`data/cleaning_platform.db`) with `PASS`/`FAIL` status and one-click **CSV Report** and **Top-Down Heatmap PNG** downloads.

---

## Architecture

```text
┌───────────────────────────┐
│  Video / Webcam / Upload  │
└─────────────┬─────────────┘
              ▼
┌───────────────────────────────────────────┐
│  CleaningTrackerEngine (src/pipeline.py)  │
│  ├─ OpticalFlowComputer (Farneback Flow)  │
│  ├─ WipeClassifier (2D Reversal Window)   │
│  └─ SurfaceGrid (Homography + Decay)      │
└─────────────┬─────────────────────────────┘
              │
    ┌─────────┴──────────┐
    ▼                    ▼
┌──────────────┐   ┌─────────────────────────┐
│ SQLite DB    │   │ FastAPI (app/main.py)   │
│ Zones &      │◄──┤ ├─ MJPEG Video/Heatmap  │
│ Sessions     │   │ ├─ WebSocket Telemetry  │
└──────────────┘   │ └─ REST + CSV/PNG Export│
                   └────────────┬────────────┘
                                ▼
                   ┌─────────────────────────┐
                   │ HTML5 / JS Dashboard    │
                   │ (app/static/)           │
                   └─────────────────────────┘
```

---

## Quick Start

### 1. Local Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Web Platform
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open **http://localhost:8000** in your browser (Swagger API docs at **http://localhost:8000/docs**).

### 3. CLI Mode (Headless or Local Window)
```bash
# Headless processing (saves final map to outputs/final_cleaning_map.png)
python src/pipeline.py --source data/raw_videos/cleaning.mp4 --headless

# Save annotated output video
python src/pipeline.py --source cleaning.mp4 --output outputs/annotated.mp4 --headless
```

### 4. Docker
```bash
docker compose up --build
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/videos` | List available sample, uploaded, and webcam sources |
| `POST` | `/api/upload` | Upload a video file to `data/uploads/` |
| `GET` / `POST` | `/api/zones` | List or create surface zones |
| `PUT` / `DELETE` | `/api/zones/{zone_id}` | Update zone ROI/thresholds or delete a zone |
| `GET` | `/api/zones/{zone_id}/preview.jpg` | Grab a preview frame for 4-point ROI calibration |
| `POST` | `/api/zones/{zone_id}/start` | Start monitoring & open a compliance session |
| `POST` | `/api/zones/{zone_id}/stop` | Stop monitoring, save PNG map, and log `PASS`/`FAIL` |
| `POST` | `/api/zones/{zone_id}/reset` | Reset the surface coverage grid |
| `GET` | `/api/stream/{zone_id}` | Live MJPEG annotated camera stream |
| `GET` | `/api/heatmap/{zone_id}` | Live MJPEG top-down homography heatmap stream |
| `WS` | `/ws/telemetry/{zone_id}` | Real-time JSON telemetry stream |
| `GET` | `/api/sessions` | List historical compliance sessions |
| `GET` | `/api/sessions/{session_id}/report.csv` | Download session audit report as CSV |
| `GET` | `/api/sessions/{session_id}/map.png` | Download session final top-down heatmap PNG |

---

## Testing

```bash
python -m pytest -v
```
Includes unit tests for 2D `WipeClassifier` (horizontal, vertical, and monotonic-motion rejection), `SurfaceGrid` (homography projection, mask marking, and `dirty_timeout` expiration), and FastAPI endpoint integration tests in `tests/test_cv_engine.py`.

---

## Project Structure

```text
cleaning-tracker/
├── app/
│   ├── __init__.py
│   ├── database.py          # SQLite persistence (zones & compliance sessions)
│   ├── engine_manager.py    # Threaded ZoneWorker & MJPEG/telemetry manager
│   ├── main.py              # FastAPI routes, WebSockets, & static serving
│   └── static/
│       ├── index.html       # Operations dashboard UI
│       ├── styles.css       # Dark-mode industrial styling
│       └── app.js           # WebSocket client & 4-point ROI calibrator
├── src/
│   ├── motion_analyzer.py   # Farneback optical flow & 2D WipeClassifier
│   ├── surface_mapper.py    # Homography SurfaceGrid & top-down heatmap
│   └── pipeline.py          # Unified CleaningTrackerEngine & CLI runner
├── tests/
│   └── test_cv_engine.py    # Unit & API tests
├── data/                    # Sample videos, uploads, & SQLite DB
├── outputs/                 # Saved session heatmap PNGs
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── readme.md
```
