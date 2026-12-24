"""
main.py
───────
FastAPI application for the Cleaning Compliance AI Platform.
Serves the REST API, MJPEG live streams, WebSocket telemetry, and HTML/JS dashboard.
"""

import asyncio
import csv
import io
import os
import shutil
import time
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.database import Database, PROJECT_ROOT
from app.engine_manager import EngineManager, get_preview_frame_jpeg

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
UPLOAD_DIR = os.path.join(PROJECT_ROOT, "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

app = FastAPI(title="CleanTrack AI — Surface Hygiene & Compliance Platform", version="2.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

db = Database()
manager = EngineManager(db)


class ZoneCreate(BaseModel):
    name: str
    source: str = "cleaning.mp4"
    roi_points: Optional[List[List[float]]] = None
    flow_thresh: float = 1.5
    reversal_min: int = 2
    x_range_min: float = 25.0
    dirty_timeout: float = 0.0
    target_coverage: float = 75.0


class ZoneUpdate(BaseModel):
    name: Optional[str] = None
    source: Optional[str] = None
    roi_points: Optional[List[List[float]]] = None
    flow_thresh: Optional[float] = None
    reversal_min: Optional[int] = None
    x_range_min: Optional[float] = None
    dirty_timeout: Optional[float] = None
    target_coverage: Optional[float] = None


@app.on_event("shutdown")
def on_shutdown():
    manager.stop_all()


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h1>Dashboard not built yet.</h1>", status_code=200)
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": time.time()}


@app.get("/api/videos")
def list_videos():
    """List available sample and uploaded video files."""
    videos = []
    search_dirs = [
        ("", PROJECT_ROOT),
        ("data/raw_videos", os.path.join(PROJECT_ROOT, "data", "raw_videos")),
        ("data/uploads", UPLOAD_DIR),
    ]
    seen = set()
    for prefix, folder in search_dirs:
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                rel = f"{prefix}/{fname}".lstrip("/")
                if rel not in seen:
                    seen.add(rel)
                    videos.append({"label": rel, "value": rel})
    videos.append({"label": "Webcam (0)", "value": "0"})
    return {"videos": videos}


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename or f"upload_{int(time.time())}.mp4")
    dest = os.path.join(UPLOAD_DIR, safe_name)
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    rel_path = f"data/uploads/{safe_name}"
    return {"filename": safe_name, "source": rel_path}


@app.get("/api/zones")
def list_zones():
    zones = db.list_zones()
    for z in zones:
        w = manager.get_worker(z["id"])
        z["running"] = bool(w and w.running)
        z["telemetry"] = w.get_telemetry() if w else {}
    return {"zones": zones}


@app.post("/api/zones")
def create_zone(payload: ZoneCreate):
    zone = db.create_zone(payload.model_dump())
    return {"zone": zone}


@app.put("/api/zones/{zone_id}")
def update_zone(zone_id: int, payload: ZoneUpdate):
    data = {k: v for k, v in payload.model_dump().items() if v is not None}
    zone = db.update_zone(zone_id, data)
    if not zone:
        raise HTTPException(status_code=404, detail="Zone not found")
    manager.sync_zone(zone)
    return {"zone": zone}


@app.delete("/api/zones/{zone_id}")
def delete_zone(zone_id: int):
    w = manager.get_worker(zone_id)
    if w and w.running:
        w.stop()
    if not db.delete_zone(zone_id):
        raise HTTPException(status_code=404, detail="Zone not found")
    return {"deleted": True}


@app.get("/api/zones/{zone_id}/preview.jpg")
def zone_preview(zone_id: int):
    zone = db.get_zone(zone_id)
    if not zone:
        raise HTTPException(status_code=404, detail="Zone not found")
    jpg = get_preview_frame_jpeg(zone["source"])
    return Response(content=jpg, media_type="image/jpeg")


@app.post("/api/zones/{zone_id}/start")
def start_zone(zone_id: int):
    worker = manager.get_worker(zone_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Zone not found")
    session_id = worker.start()
    return {"status": "started", "zone_id": zone_id, "session_id": session_id}


@app.post("/api/zones/{zone_id}/stop")
def stop_zone(zone_id: int):
    worker = manager.get_worker(zone_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Zone not found")
    session_id = worker.stop()
    return {"status": "stopped", "zone_id": zone_id, "session_id": session_id}


@app.post("/api/zones/{zone_id}/reset")
def reset_zone(zone_id: int):
    worker = manager.get_worker(zone_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Zone not found")
    worker.reset_grid()
    return {"status": "reset", "zone_id": zone_id}


def _mjpeg_generator(worker, kind: str = "frame"):
    while True:
        if not worker.running:
            time.sleep(0.15)
            continue
        data = worker.get_frame_jpeg() if kind == "frame" else worker.get_heatmap_jpeg()
        if data:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
            )
        time.sleep(0.05)


@app.get("/api/stream/{zone_id}")
def stream_zone(zone_id: int):
    worker = manager.get_worker(zone_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Zone not found")
    return StreamingResponse(
        _mjpeg_generator(worker, "frame"),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/heatmap/{zone_id}")
def stream_heatmap(zone_id: int):
    worker = manager.get_worker(zone_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Zone not found")
    return StreamingResponse(
        _mjpeg_generator(worker, "heatmap"),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/sessions")
def list_sessions(limit: int = 50):
    return {"sessions": db.list_sessions(limit=limit)}


@app.get("/api/sessions/{session_id}/report.csv")
def download_session_csv(session_id: int):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(list(sess.keys()))
    writer.writerow(list(sess.values()))
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="cleaning_session_{session_id}.csv"'},
    )


@app.get("/api/sessions/{session_id}/map.png")
def download_session_map(session_id: int):
    sess = db.get_session(session_id)
    if not sess or not sess.get("map_path"):
        raise HTTPException(status_code=404, detail="Session map not found")
    abs_path = os.path.join(PROJECT_ROOT, sess["map_path"])
    if not os.path.exists(abs_path):
        raise HTTPException(status_code=404, detail="Map file missing on disk")
    return FileResponse(abs_path, media_type="image/png", filename=f"cleaning_map_{session_id}.png")


@app.websocket("/ws/telemetry/{zone_id}")
async def ws_telemetry(websocket: WebSocket, zone_id: int):
    await websocket.accept()
    worker = manager.get_worker(zone_id)
    if not worker:
        await websocket.close(code=1008)
        return
    try:
        while True:
            await websocket.send_json(worker.get_telemetry())
            await asyncio.sleep(0.15)
    except WebSocketDisconnect:
        pass
