"""
CHAKRAVYUH backend API.

Serves:
  - static/ : the real frontend (vanilla HTML/JS, dark command-center style)
  - /api/*  : REST endpoints for upload processing, zones, alerts, reports
  - /ws/live/{zone_id} : websocket for live frames (webcam from the browser,
    or any client that can send JPEG frames) through the SAME ZonePipeline
    used for uploaded video.

Run with: python app.py   (or: uvicorn app:app --host 0.0.0.0 --port 8000)
"""
from __future__ import annotations

import asyncio
import base64
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import Cookie, Depends, FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

import config
from modules.auth import AuthManager, IntegrityMonitor, Session
from modules.human_detection import HumanDetector
from modules.video_input import ZonePipeline, process_uploaded_video
from modules.report_generator import ReportBuilder
from modules.zone_manager import ZoneManager
from modules.threat_assessment import ThreatLevel

app = FastAPI(title="CHAKRAVYUH API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- shared singletons -------------------------------------------------
# NOTE: each ZonePipeline below gets its OWN HumanDetector (own YOLO model
# object + own tracker state) -- see video_input.py's ZonePipeline docstring
# for why a single shared detector across zones is unsafe.
_zone_manager = ZoneManager()
_live_pipelines: dict[str, ZonePipeline] = {}   # zone_id -> persistent ZonePipeline, for live streams only
_jobs: dict[str, dict] = {}                     # job_id -> {status, progress, report, ...}
_auth = AuthManager()
_integrity = IntegrityMonitor()
_security_log: list[dict] = []   # commander-visible log of config changes + tamper events


def _log_security_event(kind: str, detail: str, actor: str = "system") -> None:
    _security_log.append({
        "timestamp": time.time(), "kind": kind, "detail": detail, "actor": actor,
    })


async def require_session(chakravyuh_session: Optional[str] = Cookie(default=None)) -> Session:
    session = _auth.get_session(chakravyuh_session)
    if not session:
        raise HTTPException(401, "Not authenticated")
    return session


async def require_commander(session: Session = Depends(require_session)) -> Session:
    if session.role != "commander":
        raise HTTPException(403, "Commander role required")
    return session


async def _integrity_check_loop():
    while True:
        await asyncio.sleep(5)
        for event in _integrity.check():
            _log_security_event("file_tampered_on_disk", event.detail, actor="unknown")


@app.on_event("startup")
async def _on_startup():
    asyncio.create_task(_integrity_check_loop())


# --- auth ----------------------------------------------------------------

@app.post("/api/auth/login")
def login(payload: dict):
    username, password = payload.get("username", ""), payload.get("password", "")
    session = _auth.authenticate(username, password)
    if not session:
        raise HTTPException(401, "Invalid username or password")
    resp = JSONResponse({"ok": True, "username": session.username, "role": session.role, "display_name": session.display_name})
    resp.set_cookie("chakravyuh_session", session.token, httponly=True, samesite="lax")
    return resp


@app.post("/api/auth/logout")
def logout(chakravyuh_session: Optional[str] = Cookie(default=None)):
    if chakravyuh_session:
        _auth.logout(chakravyuh_session)
    resp = JSONResponse({"ok": True})
    resp.delete_cookie("chakravyuh_session")
    return resp


@app.get("/api/auth/me")
def me(session: Session = Depends(require_session)):
    return {"username": session.username, "role": session.role, "display_name": session.display_name}


@app.get("/api/security-log")
def security_log(_: Session = Depends(require_commander)):
    return sorted(_security_log, key=lambda e: e["timestamp"], reverse=True)


def get_live_pipeline(zone_id: str) -> ZonePipeline:
    """Persistent pipeline per zone, used only by the live-webcam websocket
    so tracking continuity is kept across the whole live session."""
    if zone_id not in _live_pipelines:
        _live_pipelines[zone_id] = ZonePipeline(zone_id)
    return _live_pipelines[zone_id]


# --- health / config -----------------------------------------------------

@app.get("/api/health")
def health():
    weights_path = config.MODELS_DIR / config.YOLO_MODEL_NAME
    return {
        "status": "ok",
        "model_loaded": weights_path.exists() and weights_path.stat().st_size > 0,
        "model": config.YOLO_MODEL_NAME,
        "live_camera_count": _zone_manager.live_camera_count(),
        "time": time.time(),
    }


@app.get("/api/config")
def get_config(_: Session = Depends(require_session)):
    return {
        "yolo_model": config.YOLO_MODEL_NAME,
        "yolo_conf_threshold": config.YOLO_CONF_THRESHOLD,
        "threat_weights": config.THREAT_WEIGHTS,
        "threat_medium_score": config.THREAT_MEDIUM_SCORE,
        "threat_high_score": config.THREAT_HIGH_SCORE,
        "default_zones": config.DEFAULT_ZONES,
    }


@app.put("/api/config")
def update_config(payload: dict, session: Session = Depends(require_session)):
    """
    Live threshold changes. ANY change here -- whoever makes it, officer or
    commander -- is logged and raises a security event visible to the
    commander, because the commander's job is to know when the system's
    behavior has changed, not to approve every tweak in advance.
    """
    applied = {}
    for key in ("YOLO_CONF_THRESHOLD", "THREAT_MEDIUM_SCORE", "THREAT_HIGH_SCORE"):
        if key in payload:
            old = getattr(config, key)
            setattr(config, key, payload[key])
            applied[key] = {"old": old, "new": payload[key]}

    if not applied:
        raise HTTPException(400, "No recognized config fields in payload")

    event = _integrity.record_api_config_change(session.username, applied)
    _log_security_event("config_changed_via_api", event.detail, actor=session.username)
    return {"ok": True, "applied": applied, "note": "logged as a security event for the commander"}


# --- zones -----------------------------------------------------------------

@app.get("/api/zones")
def list_zones(_: Session = Depends(require_session)):
    return [vars(z) for z in _zone_manager.list_zones()]


@app.post("/api/zones/{zone_id}/switch")
def switch_zone(zone_id: str, _: Session = Depends(require_session)):
    zone = _zone_manager.switch_active(zone_id)
    if not zone:
        raise HTTPException(404, f"Unknown zone {zone_id}")
    return vars(zone)


@app.get("/api/zones/{zone_id}/blind-spots")
def blind_spots(zone_id: str, _: Session = Depends(require_session)):
    """
    Coverage-confidence grid for this zone: which parts of the frame are
    currently unreliable for surveillance (low texture, bad exposure, or a
    history of weak detections there), with a plain-language reason per
    cell. Prefers the live pipeline for this zone; falls back to the most
    recent upload job's pipeline if there's no live session running.
    """
    pipeline = _live_pipelines.get(zone_id)
    if pipeline is None:
        candidates = [j.get("_pipeline") for j in _jobs.values() if j.get("_pipeline") and j["_pipeline"].zone_id == zone_id]
        pipeline = candidates[-1] if candidates else None
    if pipeline is None:
        raise HTTPException(404, f"No pipeline has run yet for zone {zone_id}")
    return pipeline.blind_spot_analyzer.summary()


# --- alerts ------------------------------------------------------------
#
# Alerts live on whichever ZonePipeline produced them. Live-zone pipelines
# are kept in _live_pipelines for the lifetime of the server; upload-job
# pipelines are kept inside their job record (job["_pipeline"]) in _jobs so
# a completed upload's alert history is still reachable afterwards.

def _all_pipelines():
    for zid, pipeline in _live_pipelines.items():
        yield zid, pipeline
    for job in _jobs.values():
        p = job.get("_pipeline")
        if p is not None:
            yield p.zone_id, p


@app.get("/api/alerts")
def list_alerts(zone_id: Optional[str] = None, session: Session = Depends(require_session)):
    alerts = []
    for zid, pipeline in _all_pipelines():
        if zone_id and zid != zone_id:
            continue
        for a in pipeline.threat_engine.history():
            alerts.append({
                "id": a.id, "zone_id": a.zone_id, "level": a.level.value,
                "state": a.state.value, "track_id": a.track_id,
                "confidence": a.confidence, "direction": a.direction,
                "reason": a.reason, "score": a.score, "timestamp": a.timestamp,
            })
    alerts.sort(key=lambda a: a["timestamp"], reverse=True)
    return alerts


@app.post("/api/alerts/{alert_id}/confirm")
def confirm_alert(alert_id: int, session: Session = Depends(require_session)):
    for _, pipeline in _all_pipelines():
        if pipeline.threat_engine.confirm(alert_id):
            return {"ok": True}
    raise HTTPException(404, "Alert not found")


@app.post("/api/alerts/{alert_id}/dismiss")
def dismiss_alert(alert_id: int, session: Session = Depends(require_session)):
    for _, pipeline in _all_pipelines():
        if pipeline.threat_engine.dismiss(alert_id):
            return {"ok": True}
    raise HTTPException(404, "Alert not found")


@app.post("/api/alerts/{alert_id}/review")
def review_alert(alert_id: int, session: Session = Depends(require_session)):
    for _, pipeline in _all_pipelines():
        if pipeline.threat_engine.mark_review(alert_id):
            return {"ok": True}
    raise HTTPException(404, "Alert not found")


# --- uploaded video processing ------------------------------------------

@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...), zone_id: str = "Zone Alpha", session: Session = Depends(require_session)):
    ext = Path(file.filename).suffix.lower()
    if ext not in config.SUPPORTED_VIDEO_EXT:
        raise HTTPException(400, f"Unsupported file type {ext}")

    job_id = uuid.uuid4().hex[:12]
    raw_path = config.FOOTAGE_DIR / f"{job_id}{ext}"
    with open(raw_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    _zone_manager.assign_source(zone_id, "upload", file.filename)
    _jobs[job_id] = {"status": "queued", "progress": 0, "zone_id": zone_id, "video_name": file.filename}

    asyncio.create_task(_run_job(job_id, raw_path, zone_id))
    return {"job_id": job_id, "status": "queued"}


async def _run_job(job_id: str, raw_path: Path, zone_id: str):
    job = _jobs[job_id]
    job["status"] = "processing"
    # Fresh pipeline (own detector, own tracker state) per upload job -- an
    # uploaded video is a standalone timeline and must not inherit track IDs
    # or alert counters left over from a previous unrelated upload to the
    # same zone label. Kept on the job record so /api/alerts can still read
    # its history after processing finishes.
    pipeline = ZonePipeline(zone_id)
    job["_pipeline"] = pipeline
    builder = ReportBuilder(video_name=raw_path.name)
    output_path = config.PROCESSED_DIR / f"{job_id}_annotated.mp4"

    loop = asyncio.get_event_loop()

    def do_work():
        for update in process_uploaded_video(raw_path, pipeline, output_path):
            builder.record_frame(update["analysis"], update["result"].alerts)
            job["progress"] = (
                round(100 * update["frame_idx"] / update["total_frames"], 1)
                if update["total_frames"] else None
            )
        return builder.build()

    try:
        report = await loop.run_in_executor(None, do_work)
        report_path = config.REPORTS_DIR / f"{job_id}_report.csv"
        report.to_csv(report_path)
        job["status"] = "done"
        job["progress"] = 100
        job["report"] = {
            "video_name": report.video_name,
            "duration_s": report.duration_s,
            "frames_processed": report.frames_processed,
            "fps_achieved": report.fps_achieved,
            "person_detection_events": report.person_detection_events,
            "movement_events": report.movement_events,
            "category_counts": report.category_counts,
            "alert_counts_by_level": report.alert_counts_by_level,
            "track_summaries": report.track_summaries,
        }
        job["report_csv"] = str(report_path)
        job["annotated_video"] = str(output_path)
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, session: Session = Depends(require_session)):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job")
    # strip internal, non-JSON-serializable fields (the live ZonePipeline object)
    return {k: v for k, v in job.items() if not k.startswith("_")}


@app.get("/api/jobs/{job_id}/report.csv")
def download_report(job_id: str, session: Session = Depends(require_session)):
    job = _jobs.get(job_id)
    if not job or "report_csv" not in job:
        raise HTTPException(404, "Report not ready")
    return FileResponse(job["report_csv"], filename=f"{job_id}_report.csv")


@app.get("/api/jobs/{job_id}/video")
def download_video(job_id: str, session: Session = Depends(require_session)):
    job = _jobs.get(job_id)
    if not job or "annotated_video" not in job:
        raise HTTPException(404, "Annotated video not ready")
    return FileResponse(job["annotated_video"], media_type="video/mp4")


# --- live websocket (webcam) ---------------------------------------------

@app.websocket("/ws/live/{zone_id}")
async def ws_live(websocket: WebSocket, zone_id: str):
    """
    Client sends base64 JPEG frames (e.g. from getUserMedia + canvas) as text
    messages: {"frame": "<base64>"}.
    Server runs the SAME ZonePipeline used for uploaded video and replies
    with {"analysis": ..., "alerts": [...], "annotated_frame": "<base64>"}.

    This has only been exercised with synthetic frames sent over the socket
    from this sandbox (no real webcam here). It needs to be verified with an
    actual browser + webcam on your laptop before being trusted live.
    """
    session = _auth.get_session(websocket.cookies.get("chakravyuh_session"))
    if not session:
        await websocket.close(code=4401)  # custom close code: unauthorized
        return

    await websocket.accept()
    _zone_manager.assign_source(zone_id, "webcam", "browser-webcam")
    pipeline = get_live_pipeline(zone_id)

    try:
        while True:
            msg = await websocket.receive_json()
            b64 = msg.get("frame")
            if not b64:
                continue
            jpg_bytes = base64.b64decode(b64.split(",")[-1])
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({"error": "could not decode frame"})
                continue

            result, analysis = pipeline.process_frame(frame, draw=True, show_blind_spots=bool(msg.get("show_blind_spots")))
            ok, buf = cv2.imencode(".jpg", result.annotated_frame)
            annotated_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

            await websocket.send_json({
                "frame_index": result.frame_index,
                "category": result.category,
                "reason": result.reason,
                "person_count": result.person_count,
                "per_person": result.per_person,
                "alerts": result.alerts,
                "annotated_frame": f"data:image/jpeg;base64,{annotated_b64}" if annotated_b64 else None,
            })
    except WebSocketDisconnect:
        _zone_manager.set_status(zone_id, "idle")


# --- gestures (separate channel; needs a real webcam -- see modules/gesture_recognition.py) ---

@app.websocket("/ws/gestures")
async def ws_gestures(websocket: WebSocket):
    """
    Same pattern as /ws/live but routes frames through GestureRecognizer and
    maps recognized gestures to alert/zone actions via GESTURE_ACTION_MAP.
    NOT verified end-to-end in this environment: no webcam, and the hand
    landmarker model file could not be downloaded here (network allowlist
    blocks storage.googleapis.com). It will download automatically the first
    time this runs on a machine with normal internet access.
    """
    from modules.gesture_recognition import GestureRecognizer, GESTURE_ACTION_MAP, is_danger_signal

    session = _auth.get_session(websocket.cookies.get("chakravyuh_session"))
    if not session:
        await websocket.close(code=4401)
        return

    await websocket.accept()
    try:
        recognizer = GestureRecognizer()
    except Exception as e:
        await websocket.send_json({"error": f"gesture model unavailable: {e}"})
        await websocket.close()
        return

    try:
        while True:
            msg = await websocket.receive_json()
            b64 = msg.get("frame")
            if not b64:
                continue
            jpg_bytes = base64.b64decode(b64.split(",")[-1])
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            event, _landmarks = recognizer.process(rgb)
            if event:
                payload = {
                    "gesture": event.gesture.value,
                    "confidence": event.confidence,
                    "is_danger": event.is_danger,
                }
                if event.is_danger:
                    # Danger hand-signals (held fist / distress wave) are
                    # NEVER just a UI action -- raise a real HIGH alert in
                    # whichever zone is currently active, the same way a
                    # detection-driven alert would surface to the officer
                    # console and the alerts feed. Falls back to the zone
                    # named in the client message, then "Zone Alpha", if no
                    # zone is currently marked active.
                    zone_id = (
                        msg.get("zone_id")
                        or _zone_manager.active_zone_id
                        or "Zone Alpha"
                    )
                    pipeline = _live_pipelines.get(zone_id)
                    threat_engine = pipeline.threat_engine if pipeline else None
                    if threat_engine is None:
                        # No live pipeline running for this zone yet -- still
                        # log it so the signal is never silently dropped, but
                        # there's no per-zone ThreatEngine to attach it to.
                        _log_security_event(
                            "gesture_danger_signal_no_active_pipeline",
                            f"{event.gesture.value} from {session.username} in {zone_id} "
                            f"(conf={event.confidence:.2f}) -- no live pipeline running",
                            actor=session.username,
                        )
                    else:
                        alert = threat_engine.raise_manual_alert(
                            zone_id=zone_id,
                            reason=f"Operator danger hand-signal: {event.gesture.value}",
                            level=ThreatLevel.HIGH,
                            confidence=event.confidence,
                        )
                        payload["alert_id"] = alert.id
                        _log_security_event(
                            "gesture_danger_signal",
                            f"{event.gesture.value} from {session.username} in {zone_id} "
                            f"(conf={event.confidence:.2f}) -> alert #{alert.id}",
                            actor=session.username,
                        )
                else:
                    payload["action"] = GESTURE_ACTION_MAP.get(event.gesture)
                await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass
    finally:
        recognizer.close()


# --- static frontend --------------------------------------------------

app.mount("/", StaticFiles(directory=str(Path(__file__).parent / "static"), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
