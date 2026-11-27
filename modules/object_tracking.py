"""
Tracking support utilities that sit on top of HumanDetector's ByteTrack IDs.

Persistent IDs themselves come from Ultralytics' ByteTrack (see
human_detection.py). This module adds the frame-to-frame bbox bookkeeping
(IoU overlap) that movement_analysis.py needs to tell "person present but
basically still" apart from "person actively moving".
"""
from __future__ import annotations

from dataclasses import dataclass, field


def iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


@dataclass
class TrackBookkeeper:
    """Keeps the last bbox per track_id so we can compute self-IoU over time."""

    _last_bbox: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    _consecutive_still_frames: dict[int, int] = field(default_factory=dict)

    def update(self, track_id: int, bbox: tuple[int, int, int, int], still_iou_threshold: float) -> dict:
        prev = self._last_bbox.get(track_id)
        self._last_bbox[track_id] = bbox

        if prev is None:
            self._consecutive_still_frames[track_id] = 0
            return {"self_iou": None, "consecutive_still_frames": 0}

        overlap = iou(prev, bbox)
        if overlap >= still_iou_threshold:
            self._consecutive_still_frames[track_id] = self._consecutive_still_frames.get(track_id, 0) + 1
        else:
            self._consecutive_still_frames[track_id] = 0

        return {
            "self_iou": round(overlap, 3),
            "consecutive_still_frames": self._consecutive_still_frames[track_id],
        }

    def forget(self, track_id: int) -> None:
        self._last_bbox.pop(track_id, None)
        self._consecutive_still_frames.pop(track_id, None)

    def active_ids(self) -> set[int]:
        return set(self._last_bbox.keys())

    def prune(self, keep_ids: set[int]) -> None:
        for tid in list(self._last_bbox.keys()):
            if tid not in keep_ids:
                self.forget(tid)
