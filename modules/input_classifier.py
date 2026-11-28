"""
Multi-modal footage intelligence: classifies the VISUAL FORMAT of an incoming
frame -- standard daylight RGB, green-tinted night-vision (NVG), dim/low-light
RGB, or indeterminate grayscale -- from real, measurable pixel statistics
(HSV saturation/value and per-channel color balance). This is deliberately
NOT a scene classifier (it says nothing about "mountain" vs "urban" content,
which is a terrain label the operator sets, not a visual signature) and it
deliberately NEVER auto-labels a frame as thermal.

Why no automatic thermal detection: a thermal/IR camera's output is a
false-color (or grayscale) palette applied to a heat map, not a pixel-stat
signature reliably distinguishable from, say, a warm sunset or a heavily
color-graded night-vision feed. Guessing "thermal" from color stats risks
exactly the failure this project's brief warns against: silently running
ordinary RGB through the visible-light human-detection model and reporting
it as validated thermal detection. So thermal is operator-selected only
(OperatorInputMode.THERMAL) and selecting it always attaches the
"unsupported pipeline" caveat via resolve_pipeline() -- it is never inferred,
and inference never claims it either.

Every classification here is a heuristic estimate from real pixel math, not
a trained model -- consistent with the rest of this project's "measured, not
claimed" posture (see blind_spot.py and the README for the same stance).
Thresholds are documented inline; see tests/test_input_classifier.py for
synthetic-frame coverage of each branch, and `python -m modules.input_classifier`
for a standalone self-test with no camera required.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import cv2
import numpy as np

import config


class DetectedInputType(str, Enum):
    DAYLIGHT_RGB = "daylight_rgb"
    NIGHT_VISION = "night_vision"              # green-tinted, colorless-apart-from-tint (classic NVG look)
    LOW_LIGHT_RGB = "low_light_rgb"            # dim but still genuinely colored RGB (dusk, indoor low light)
    GRAYSCALE_UNKNOWN = "grayscale_unknown"    # desaturated, no green tint -- could be IR, could be a
                                                # genuinely monochrome camera; this module does not guess further
    UNCERTAIN = "uncertain"


class OperatorInputMode(str, Enum):
    """What the operator has told the system this feed actually is. AUTO
    defers entirely to DetectedInputType. MOUNTAIN_BORDER doesn't change the
    processing pipeline (it's a terrain label, not a visual format) but is
    tracked because the project brief calls it out as its own input type with
    its own caveat (environmental visibility conditions, not pixel format).
    THERMAL is always flagged unsupported -- see resolve_pipeline() below."""
    AUTO = "auto"
    DAYLIGHT_RGB = "daylight_rgb"
    NIGHT_VISION = "night_vision"
    MOUNTAIN_BORDER = "mountain_border"
    THERMAL = "thermal"

    @classmethod
    def from_str(cls, value: Optional[str]) -> "OperatorInputMode":
        try:
            return cls(value) if value else cls.AUTO
        except ValueError:
            return cls.AUTO


@dataclass
class ClassificationResult:
    detected_type: DetectedInputType
    confidence: float              # 0-1, heuristic signal strength -- NOT a calibrated probability
    reason: str                    # plain-language, cites the actual numbers that drove the decision
    mean_saturation: float
    mean_brightness: float
    channel_balance: float         # |mean(R) - mean(B)|
    green_dominance: float         # mean(G) - max(mean(R), mean(B))

    def to_dict(self) -> dict:
        return {
            "detected_type": self.detected_type.value,
            "confidence": self.confidence,
            "reason": self.reason,
            "mean_saturation": self.mean_saturation,
            "mean_brightness": self.mean_brightness,
            "channel_balance": self.channel_balance,
            "green_dominance": self.green_dominance,
        }


class InputClassifier:
    """
    Call classify() on a sampled frame (the caller decides sampling cadence --
    see config.INPUT_CLASSIFIER_SAMPLE_EVERY_N_FRAMES; classifying every
    single frame is wasted CPU since lighting conditions don't change that
    fast) and read smoothed_type() for a majority-vote label that doesn't
    flicker frame to frame on borderline footage.
    """

    def __init__(self):
        self._history: list[DetectedInputType] = []
        self._last_result: Optional[ClassificationResult] = None

    def classify(self, frame: np.ndarray) -> ClassificationResult:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat = float(hsv[:, :, 1].mean())
        val = float(hsv[:, :, 2].mean())
        b = float(frame[:, :, 0].mean())
        g = float(frame[:, :, 1].mean())
        r = float(frame[:, :, 2].mean())
        channel_balance = abs(r - b)
        green_dominance = g - max(r, b)

        if (channel_balance <= config.NIGHT_VISION_CHANNEL_BALANCE_MAX
                and green_dominance >= config.NIGHT_VISION_GREEN_DOMINANCE_MIN):
            detected = DetectedInputType.NIGHT_VISION
            confidence = min(1.0, green_dominance / (config.NIGHT_VISION_GREEN_DOMINANCE_MIN * 2))
            reason = (f"R and B channels are nearly equal (diff {channel_balance:.0f}) while G exceeds "
                      f"them by {green_dominance:.0f} -- the classic colorless-except-for-tint signature "
                      f"of image-intensifier night-vision optics")
        elif sat <= config.GRAYSCALE_SATURATION_MAX:
            detected = DetectedInputType.GRAYSCALE_UNKNOWN
            confidence = 0.5
            reason = (f"low color saturation ({sat:.0f}/255) with no green-channel bias -- desaturated "
                      f"footage of an undetermined source (could be IR, could be a genuinely monochrome "
                      f"camera); select the input mode manually if it's known")
        elif val <= config.LOW_LIGHT_BRIGHTNESS_MAX:
            detected = DetectedInputType.LOW_LIGHT_RGB
            confidence = min(1.0, (config.LOW_LIGHT_BRIGHTNESS_MAX - val) / config.LOW_LIGHT_BRIGHTNESS_MAX + 0.3)
            reason = (f"genuine color present (saturation {sat:.0f}/255) but mean brightness only "
                      f"{val:.0f}/255 -- dim RGB footage, not true night-vision")
        elif sat >= config.DAYLIGHT_SATURATION_MIN:
            detected = DetectedInputType.DAYLIGHT_RGB
            confidence = min(1.0, sat / (config.DAYLIGHT_SATURATION_MIN * 1.5))
            reason = f"normal color saturation ({sat:.0f}/255) and brightness ({val:.0f}/255) -- standard daylight RGB"
        else:
            detected = DetectedInputType.UNCERTAIN
            confidence = 0.3
            reason = (f"saturation ({sat:.0f}/255) and brightness ({val:.0f}/255) sit between the "
                      f"known profiles -- ask the operator to select the input mode manually")

        result = ClassificationResult(
            detected_type=detected,
            confidence=round(confidence, 2),
            reason=reason,
            mean_saturation=round(sat, 1),
            mean_brightness=round(val, 1),
            channel_balance=round(channel_balance, 1),
            green_dominance=round(green_dominance, 1),
        )
        self._last_result = result
        self._history.append(detected)
        if len(self._history) > config.INPUT_CLASSIFIER_SMOOTHING_WINDOW:
            self._history.pop(0)
        return result

    def smoothed_type(self) -> Optional[DetectedInputType]:
        """Majority vote over the recent sampled history."""
        if not self._history:
            return None
        counts: dict[DetectedInputType, int] = {}
        for t in self._history:
            counts[t] = counts.get(t, 0) + 1
        return max(counts, key=counts.get)

    @property
    def last_result(self) -> Optional[ClassificationResult]:
        return self._last_result


def resolve_pipeline(operator_mode: OperatorInputMode, detected_type: Optional[DetectedInputType]) -> dict:
    """
    Decide what the detection pipeline is actually allowed to claim, given
    what the operator selected (or AUTO) and what was auto-detected. This is
    what app.py and video_input.py surface to the UI, and what gates the
    "THERMAL INPUT NOT SUPPORTED" banner -- it is the single place that
    decision is made, so the live path and the upload path can never disagree
    about it.
    """
    if operator_mode == OperatorInputMode.THERMAL:
        return {
            "pipeline": "unsupported_thermal_passthrough",
            "supported": False,
            "message": "THERMAL INPUT NOT SUPPORTED BY THE CURRENT MODEL.",
            "detail": (
                "No validated thermal-detection pipeline exists in this build. Frames are still "
                "run through the standard visible-light YOLO model so the feed isn't blacked out, "
                "but its detections, confidence scores, and alerts are not meaningful for thermal "
                "imagery and should not be trusted or reported as thermal results."
            ),
        }

    if operator_mode == OperatorInputMode.NIGHT_VISION:
        return {
            "pipeline": "low_light_rgb", "supported": True, "message": None,
            "detail": "Low-light-adjusted processing; expect reduced detection confidence versus daylight footage.",
        }
    if operator_mode in (OperatorInputMode.DAYLIGHT_RGB, OperatorInputMode.MOUNTAIN_BORDER):
        extra = " with additional environmental-visibility considerations (see Blind-Spot Intelligence)" \
            if operator_mode == OperatorInputMode.MOUNTAIN_BORDER else ""
        return {
            "pipeline": "standard_rgb", "supported": True, "message": None,
            "detail": f"Standard object detection and tracking{extra}.",
        }

    # AUTO: base the pipeline label on what was actually detected.
    if detected_type == DetectedInputType.NIGHT_VISION:
        return {
            "pipeline": "low_light_rgb", "supported": True, "message": None,
            "detail": "Auto-detected night-vision tint; same YOLO model, reduced-confidence expectations apply.",
        }
    if detected_type == DetectedInputType.LOW_LIGHT_RGB:
        return {
            "pipeline": "low_light_rgb", "supported": True, "message": None,
            "detail": "Auto-detected dim RGB footage; same model, reduced-confidence expectations apply.",
        }
    if detected_type == DetectedInputType.DAYLIGHT_RGB:
        return {
            "pipeline": "standard_rgb", "supported": True, "message": None,
            "detail": "Auto-detected standard daylight RGB.",
        }
    return {
        "pipeline": "standard_rgb", "supported": True,
        "message": "Input type could not be confidently auto-detected -- select it manually if known.",
        "detail": "Running the standard pipeline; detection still works, but confidence expectations assume an unknown lighting regime.",
    }


if __name__ == "__main__":
    # Minimal self-test with synthetic frames -- no camera needed, mirrors
    # this project's existing `python -m modules.X` self-test convention
    # (see modules/gesture_recognition.py).
    clf = InputClassifier()

    daylight = np.zeros((100, 100, 3), dtype=np.uint8)
    daylight[:, :, 0] = 40   # B
    daylight[:, :, 1] = 90   # G
    daylight[:, :, 2] = 180  # R
    r1 = clf.classify(daylight)
    print("daylight sample:", r1)
    assert r1.detected_type == DetectedInputType.DAYLIGHT_RGB, r1

    nvg = np.zeros((100, 100, 3), dtype=np.uint8)
    nvg[:, :, 1] = 160  # pure green channel -- R and B at 0, classic NVG tint
    r2 = clf.classify(nvg)
    print("night-vision sample:", r2)
    assert r2.detected_type == DetectedInputType.NIGHT_VISION, r2

    dark_gray = np.full((100, 100, 3), 20, dtype=np.uint8)
    r3 = clf.classify(dark_gray)
    print("dark grayscale sample:", r3)
    assert r3.detected_type == DetectedInputType.GRAYSCALE_UNKNOWN, r3

    dim_color = np.zeros((100, 100, 3), dtype=np.uint8)
    dim_color[:, :, 0] = 30  # B
    dim_color[:, :, 1] = 35  # G
    dim_color[:, :, 2] = 50  # R
    r4 = clf.classify(dim_color)
    print("dim color sample:", r4)
    assert r4.detected_type == DetectedInputType.LOW_LIGHT_RGB, r4

    thermal_mode_result = resolve_pipeline(OperatorInputMode.THERMAL, None)
    assert thermal_mode_result["supported"] is False
    print("thermal mode correctly flagged unsupported:", thermal_mode_result["message"])

    print(f"\nAll self-tests passed ({len(clf._history)} frames classified).")
