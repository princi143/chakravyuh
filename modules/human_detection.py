"""
Real pretrained human detection + persistent tracking.

Uses Ultralytics YOLOv8 (pretrained on COCO, class 0 = person) with its
built-in ByteTrack tracker for persistent IDs across frames. No random
numbers, no fabricated boxes: every Detection below comes from an actual
forward pass of the model on the given frame.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ultralytics import YOLO

import config


@dataclass
class Detection:
    track_id: Optional[int]
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    center: tuple[float, float]
    timestamp: float


class HumanDetector:
    """
    Wraps a single YOLO model instance. Reused across both the uploaded-video
    pipeline and the live-webcam pipeline (see CORE_MODULE_1 requirement:
    "do not make uploaded footage and live camera separate implementations").
    """

    def __init__(self, model_path: str | Path = config.MODELS_DIR / config.YOLO_MODEL_NAME):
        self.model = YOLO(str(model_path))
        self._track_history: dict[int, list[tuple[float, float, float]]] = {}
        # reset call is needed between independent video sources so track IDs
        # from a previous video/stream don't leak into a new one
        self._last_source_token: Optional[str] = None
        # Ultralytics' built-in tracker keeps its state on the model/predictor
        # object itself, which is NOT safe for concurrent calls from multiple
        # zones/threads at once (two zones processing at the same time could
        # corrupt each other's track IDs). This serializes inference across
        # zones -- correct but not parallel. For real multi-camera throughput,
        # give each zone its own HumanDetector/model instance instead.
        self._lock = threading.Lock()

    def reset_tracker(self, source_token: Optional[str] = None) -> None:
        if source_token != self._last_source_token:
            self._track_history.clear()
            self._last_source_token = source_token

    def detect_and_track(self, frame, source_token: Optional[str] = None) -> list[Detection]:
        """
        Run one real inference + tracking step on `frame` (a BGR numpy array).
        Returns a list of Detection objects, confidence scores included,
        straight from the model — never substituted or randomized.
        """
        with self._lock:
            self.reset_tracker(source_token)

            results = self.model.track(
                frame,
                persist=True,
                classes=[config.YOLO_PERSON_CLASS_ID],
                conf=config.YOLO_CONF_THRESHOLD,
                iou=config.YOLO_IOU_THRESHOLD,
                tracker=config.TRACKER_CFG,
                verbose=False,
            )

        detections: list[Detection] = []
        now = time.time()
        if not results:
            return detections

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return detections

        boxes_xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id
        ids = ids.int().cpu().numpy().tolist() if ids is not None else [None] * len(boxes_xyxy)

        for (x1, y1, x2, y2), conf, tid in zip(boxes_xyxy, confs, ids):
            # cast immediately: boxes_xyxy is a numpy array, so x1..y2 (and
            # anything derived from them) are numpy.float32 scalars here.
            # Those silently survive arithmetic and comparisons but FAIL
            # json.dumps() with "Object of type float32 is not JSON
            # serializable" -- caught via a real websocket round-trip test
            # where frame 2 of a live session (first frame with >=2 points of
            # track history to compute displacement from) crashed the socket.
            cx, cy = float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)
            det = Detection(
                track_id=tid,
                confidence=float(conf),
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                center=(float(cx), float(cy)),
                timestamp=now,
            )
            detections.append(det)

            if tid is not None:
                hist = self._track_history.setdefault(tid, [])
                hist.append((cx, cy, now))
                if len(hist) > config.TEMPORAL_WINDOW_FRAMES:
                    hist.pop(0)

        return detections

    def get_track_history(self, track_id: int) -> list[tuple[float, float, float]]:
        return self._track_history.get(track_id, [])

    def estimate_movement(self, track_id: int) -> dict:
        """
        Direction + duration estimate from genuine tracked centroids,
        accumulated over config.TEMPORAL_WINDOW_FRAMES — not a single
        frame-to-frame delta, so a slow-moving person isn't missed and a
        single noisy frame isn't over-weighted.
        """
        hist = self.get_track_history(track_id)
        if len(hist) < 2:
            return {"direction": "unknown", "displacement_px": 0.0, "duration_s": 0.0}

        (x0, y0, t0) = hist[0]
        (x1, y1, t1) = hist[-1]
        dx, dy = x1 - x0, y1 - y0
        displacement = (dx ** 2 + dy ** 2) ** 0.5
        duration = max(t1 - t0, 1e-6)

        if displacement < config.SLOW_MOVEMENT_MIN_DISPLACEMENT_PX:
            direction = "stationary"
        else:
            import math
            angle = math.degrees(math.atan2(dy, dx))
            dirs = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]
            idx = int(((angle + 180) / 45) % 8)
            direction = dirs[idx]

        return {
            "direction": direction,
            "displacement_px": round(displacement, 2),
            "duration_s": round(duration, 2),
        }
