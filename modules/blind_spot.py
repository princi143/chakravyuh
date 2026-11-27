"""
Blind-Spot Intelligence: continuously estimate which parts of a camera's
view are unreliable for surveillance -- not "is someone there right now"
(that's human_detection.py) but "if someone WERE there, could we actually
tell?"

This is a heuristic, explainable estimate from three real, measurable
signals per grid cell, each with a documented reason -- never a vague
"AI confidence" number pulled from nowhere:

  1. Texture/contrast (Laplacian variance): a feature-less patch (blank
     wall, sky, deep shadow with no detail) carries little visual
     information to detect anything against.
  2. Brightness extremity: a cell that is consistently near-black or
     near-white (underexposed/overexposed/glare) degrades whatever runs
     on it.
  3. Historical detection confidence: cells where YOLO's own detections
     have, over time, come in with below-average confidence (e.g. far
     from the camera, at an oblique angle, partially behind a railing)
     get marked down -- this ties the estimate to the actual detector's
     real performance in that zone, not a generic image-quality guess.

Honesty note: this is a heuristic coverage estimate, not a calibrated
"probability a person would be missed." It's meant to tell an operator
"trust this corner of the frame less," not to guarantee detection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import cv2
import numpy as np

GRID_ROWS = 6
GRID_COLS = 8

TEXTURE_LOW_THRESHOLD = 60.0     # Laplacian variance below this = low-texture/featureless
BRIGHTNESS_DARK = 35             # mean brightness below this = underexposed
BRIGHTNESS_BRIGHT = 225          # mean brightness above this = overexposed/glare
CONFIDENCE_EMA_ALPHA = 0.1
MIN_DETECTIONS_FOR_CONFIDENCE_SIGNAL = 3


class ReliabilityLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class CellState:
    row: int
    col: int
    texture_ema: float = 0.0
    brightness_ema: float = 128.0
    detection_confidence_ema: float = 0.0
    detection_count: int = 0
    level: ReliabilityLevel = ReliabilityLevel.MEDIUM
    reasons: list[str] = field(default_factory=list)


class BlindSpotAnalyzer:
    def __init__(self, rows: int = GRID_ROWS, cols: int = GRID_COLS):
        self.rows, self.cols = rows, cols
        self.cells: dict[tuple[int, int], CellState] = {
            (r, c): CellState(row=r, col=c) for r in range(rows) for c in range(cols)
        }
        self._frame_count = 0
        self._global_conf_ema: float = 0.0
        self._degraded = False  # for check_coverage_alert()'s hysteresis

    def _cell_for_point(self, x: float, y: float, w: int, h: int) -> tuple[int, int]:
        col = min(self.cols - 1, max(0, int(x / w * self.cols)))
        row = min(self.rows - 1, max(0, int(y / h * self.rows)))
        return row, col

    def update(self, frame: np.ndarray, detections) -> None:
        """Call once per processed frame. detections: list of Detection (human_detection.py)."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cell_h, cell_w = h / self.rows, w / self.cols

        for r in range(self.rows):
            for c in range(self.cols):
                y0, y1 = int(r * cell_h), int((r + 1) * cell_h)
                x0, x1 = int(c * cell_w), int((c + 1) * cell_w)
                patch = gray[y0:y1, x0:x1]
                if patch.size == 0:
                    continue
                texture = cv2.Laplacian(patch, cv2.CV_64F).var()
                brightness = float(patch.mean())

                cell = self.cells[(r, c)]
                a = 0.05 if self._frame_count > 20 else 0.3  # settle faster at startup
                cell.texture_ema = (1 - a) * cell.texture_ema + a * texture
                cell.brightness_ema = (1 - a) * cell.brightness_ema + a * brightness

        for d in detections:
            cx, cy = d.center
            row, col = self._cell_for_point(cx, cy, w, h)
            cell = self.cells[(row, col)]
            cell.detection_count += 1
            cell.detection_confidence_ema = (
                (1 - CONFIDENCE_EMA_ALPHA) * cell.detection_confidence_ema
                + CONFIDENCE_EMA_ALPHA * d.confidence
                if cell.detection_count > 1 else d.confidence
            )
            self._global_conf_ema = (
                0.9 * self._global_conf_ema + 0.1 * d.confidence
                if self._frame_count > 0 else d.confidence
            )

        self._frame_count += 1
        self._classify_all()

    def _classify_all(self) -> None:
        for cell in self.cells.values():
            reasons = []
            score = 1.0  # start fully reliable, subtract for each real issue found

            if cell.texture_ema < TEXTURE_LOW_THRESHOLD:
                reasons.append(f"low texture (var={cell.texture_ema:.0f}) -- featureless/occluded patch")
                score -= 0.4

            if cell.brightness_ema < BRIGHTNESS_DARK:
                reasons.append(f"underexposed (mean={cell.brightness_ema:.0f})")
                score -= 0.35
            elif cell.brightness_ema > BRIGHTNESS_BRIGHT:
                reasons.append(f"overexposed/glare (mean={cell.brightness_ema:.0f})")
                score -= 0.35

            if (cell.detection_count >= MIN_DETECTIONS_FOR_CONFIDENCE_SIGNAL
                    and self._global_conf_ema > 0
                    and cell.detection_confidence_ema < 0.75 * self._global_conf_ema):
                reasons.append(
                    f"detections here average {cell.detection_confidence_ema:.2f} confidence vs "
                    f"{self._global_conf_ema:.2f} zone average -- historically weaker detections"
                )
                score -= 0.25

            score = max(0.0, min(1.0, score))
            if score >= 0.66:
                level = ReliabilityLevel.HIGH
            elif score >= 0.33:
                level = ReliabilityLevel.MEDIUM
            else:
                level = ReliabilityLevel.LOW

            cell.level = level
            cell.reasons = reasons or ["no coverage issues detected"]

    def summary(self) -> dict:
        cells_out = []
        for (r, c), cell in self.cells.items():
            cells_out.append({
                "row": r, "col": c, "level": cell.level.value, "reasons": cell.reasons,
                "detection_count": cell.detection_count,
            })
        low = sum(1 for c in self.cells.values() if c.level == ReliabilityLevel.LOW)
        total = len(self.cells)
        return {
            "rows": self.rows, "cols": self.cols,
            "cells": cells_out,
            "low_reliability_cell_count": low,
            "low_reliability_fraction": round(low / total, 3) if total else 0.0,
            "frames_observed": self._frame_count,
        }

    def check_coverage_alert(self, threshold: float, recovery_threshold: Optional[float] = None) -> Optional[dict]:
        """
        Call once per frame AFTER update(). Returns a transition event (not a
        steady-state status -- callers should log/alert only on the returned
        dict, not on every frame) when the fraction of LOW-reliability cells
        crosses into or out of "degraded". Uses hysteresis (a lower recovery
        threshold than the alert threshold, 70% of it by default) so a
        fraction sitting right at the boundary doesn't flap an alert/recovery
        event every single frame. Returns None when there's no state change.
        """
        recovery_threshold = threshold * 0.7 if recovery_threshold is None else recovery_threshold
        fraction = self.summary()["low_reliability_fraction"]
        if not self._degraded and fraction >= threshold:
            self._degraded = True
            return {"transition": "degraded", "low_reliability_fraction": fraction, "threshold": threshold}
        if self._degraded and fraction <= recovery_threshold:
            self._degraded = False
            return {"transition": "recovered", "low_reliability_fraction": fraction, "threshold": recovery_threshold}
        return None

    def draw_overlay(self, frame: np.ndarray, alpha: float = 0.28) -> np.ndarray:
        h, w = frame.shape[:2]
        cell_h, cell_w = h / self.rows, w / self.cols
        overlay = frame.copy()
        colors = {
            ReliabilityLevel.HIGH: (0, 160, 0),
            ReliabilityLevel.MEDIUM: (0, 180, 220),
            ReliabilityLevel.LOW: (0, 0, 200),
        }
        for (r, c), cell in self.cells.items():
            y0, y1 = int(r * cell_h), int((r + 1) * cell_h)
            x0, x1 = int(c * cell_w), int((c + 1) * cell_w)
            cv2.rectangle(overlay, (x0, y0), (x1, y1), colors[cell.level], -1)
        return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
