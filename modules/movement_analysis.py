"""
Human movement vs background movement classification.

This module deliberately does NOT use frame differencing or optical flow to
decide "is this a human" — that decision belongs to the pretrained YOLO
detector in human_detection.py. Here we use:
  - frame differencing + optical flow for *background/global* motion evidence
    (trees, lighting, camera shake) that is independent of any person box
  - per-track stillness bookkeeping (object_tracking.py) + accumulated
    displacement over a temporal window (human_detection.py) to tell a
    genuinely still person apart from one moving slowly

Five output categories, exactly as specified:
  A. HUMAN_MOVEMENT        - human detected with movement
  B. HUMAN_STATIONARY      - human detected, little/no movement
  C. BACKGROUND_MOVEMENT   - environmental movement, no human involved
  D. UNCERTAIN             - motion present but evidence is weak/conflicting
  E. NO_ACTIVITY           - nothing notable
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

import config
from modules.object_tracking import TrackBookkeeper, iou


class MovementCategory(str, Enum):
    HUMAN_MOVEMENT = "human_detected_with_movement"
    HUMAN_STATIONARY = "human_detected_little_or_no_movement"
    BACKGROUND_MOVEMENT = "environmental_background_movement"
    UNCERTAIN = "uncertain_movement"
    NO_ACTIVITY = "no_significant_activity"


@dataclass
class FrameAnalysis:
    category: MovementCategory
    reason: str
    background_motion_ratio: float   # fraction of frame area with global motion
    optical_flow_mean_mag: float
    person_count: int
    per_person: list[dict]


class MovementAnalyzer:
    def __init__(self):
        self._prev_gray: np.ndarray | None = None
        self.tracker_book = TrackBookkeeper()

    def reset(self) -> None:
        self._prev_gray = None

    def _background_motion(self, gray: np.ndarray, person_boxes: list[tuple[int, int, int, int]]):
        """
        Frame differencing + dense optical flow computed over the WHOLE frame,
        then the ratio/flow that falls strictly outside any person bbox is
        reported as background motion evidence. This is what should fire for
        a tree swaying in wind, a lighting change, or camera shake.
        """
        h, w = gray.shape
        frame_area = h * w

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return 0.0, 0.0

        diff = cv2.absdiff(self._prev_gray, gray)
        _, thresh = cv2.threshold(diff, config.FRAME_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)

        mask = np.ones_like(thresh, dtype=np.uint8) * 255
        for (x1, y1, x2, y2) in person_boxes:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            mask[y1:y2, x1:x2] = 0

        background_changed = cv2.bitwise_and(thresh, thresh, mask=mask)
        contours, _ = cv2.findContours(background_changed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        changed_area = sum(cv2.contourArea(c) for c in contours)
        background_motion_ratio = changed_area / frame_area if frame_area else 0.0

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        flow_mask = mask > 0
        mean_mag = float(mag[flow_mask].mean()) if flow_mask.any() else 0.0

        self._prev_gray = gray
        return background_motion_ratio, mean_mag

    def analyze_frame(self, frame: np.ndarray, detections, detector) -> FrameAnalysis:
        """
        detections: list[Detection] from HumanDetector.detect_and_track for this frame
        detector: the HumanDetector instance (for track-history based displacement)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        person_boxes = [d.bbox for d in detections]
        bg_ratio, flow_mag = self._background_motion(gray, person_boxes)

        self.tracker_book.prune({d.track_id for d in detections if d.track_id is not None})

        per_person = []
        any_moving = False
        any_stationary = False

        for d in detections:
            if d.track_id is None:
                per_person.append({
                    "track_id": None, "confidence": d.confidence,
                    "status": "detected_untracked",
                })
                any_moving = True  # can't assess stillness without an ID; don't silently drop it
                continue

            still_info = self.tracker_book.update(d.track_id, d.bbox, config.STATIONARY_IOU_OVERLAP)
            movement = detector.estimate_movement(d.track_id)

            is_sustained_still = still_info["consecutive_still_frames"] >= 5
            has_real_displacement = movement["displacement_px"] >= config.SLOW_MOVEMENT_MIN_DISPLACEMENT_PX

            if has_real_displacement and not is_sustained_still:
                status = "moving"
                any_moving = True
            else:
                status = "stationary"
                any_stationary = True

            per_person.append({
                "track_id": d.track_id,
                "confidence": d.confidence,
                "status": status,
                "direction": movement["direction"],
                "displacement_px": movement["displacement_px"],
                "duration_s": movement["duration_s"],
                "self_iou": still_info["self_iou"],
            })

        person_count = len(detections)

        if person_count > 0:
            if any_moving:
                category = MovementCategory.HUMAN_MOVEMENT
                reason = "At least one tracked person shows accumulated displacement above the slow-movement floor."
            else:
                category = MovementCategory.HUMAN_STATIONARY
                reason = "Person(s) detected but bounding-box overlap across frames stayed above the stillness threshold."
        else:
            # No person -> any motion here is environmental by definition,
            # never promoted to "human movement" regardless of flow/diff magnitude.
            is_bg_motion = (
                bg_ratio >= config.FRAME_DIFF_MIN_AREA_RATIO
                or flow_mag >= config.OPTICAL_FLOW_MAG_THRESHOLD
            )
            if is_bg_motion and (bg_ratio >= config.FRAME_DIFF_MIN_AREA_RATIO and flow_mag >= config.OPTICAL_FLOW_MAG_THRESHOLD):
                category = MovementCategory.BACKGROUND_MOVEMENT
                reason = "No person detected; frame differencing and optical flow agree on background-only motion."
            elif is_bg_motion:
                category = MovementCategory.UNCERTAIN
                reason = "No person detected; only one of frame-diff/optical-flow signals fired, evidence is weak."
            else:
                category = MovementCategory.NO_ACTIVITY
                reason = "No person detected and no meaningful background motion signal."

        return FrameAnalysis(
            category=category,
            reason=reason,
            background_motion_ratio=round(bg_ratio, 5),
            optical_flow_mean_mag=round(flow_mag, 4),
            person_count=person_count,
            per_person=per_person,
        )
