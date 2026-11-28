"""
Synthetic-frame unit tests for modules/input_classifier.py -- covers every
branch of InputClassifier.classify() (daylight / night-vision / low-light /
grayscale-unknown / uncertain), the majority-vote smoothing window, and
resolve_pipeline()'s thermal-unsupported caveat. No camera or real footage
required; modules/input_classifier.py's own `python -m modules.input_classifier`
self-test additionally sanity-checks the same branches, and this project's
README documents a separate sanity check of the classifier against the real
footage/vtest.avi and footage/synthetic_blindspot.mp4 clips (both correctly
tagged daylight_rgb).

Run: python3 tests/test_input_classifier.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from modules.input_classifier import (
    ClassificationResult,
    DetectedInputType,
    InputClassifier,
    OperatorInputMode,
    resolve_pipeline,
)


def solid_frame(b: int, g: int, r: int, size=(80, 80)) -> np.ndarray:
    frame = np.zeros((*size, 3), dtype=np.uint8)
    frame[:, :, 0] = b
    frame[:, :, 1] = g
    frame[:, :, 2] = r
    return frame


def test_daylight():
    clf = InputClassifier()
    result = clf.classify(solid_frame(b=40, g=90, r=180))
    assert result.detected_type == DetectedInputType.DAYLIGHT_RGB, result
    assert result.confidence > 0.5
    print("PASS: daylight RGB classified correctly ->", result.reason)


def test_night_vision():
    clf = InputClassifier()
    # Pure green channel, R and B both zero -- the textbook NVG signature:
    # colorless apart from the intensifier tint.
    result = clf.classify(solid_frame(b=0, g=160, r=0))
    assert result.detected_type == DetectedInputType.NIGHT_VISION, result
    print("PASS: night-vision tint classified correctly ->", result.reason)


def test_night_vision_with_slight_rb_noise_still_detected():
    # Real NVG footage has a little sensor noise, not perfectly equal R/B --
    # confirm the channel-balance tolerance (NIGHT_VISION_CHANNEL_BALANCE_MAX)
    # still catches it.
    clf = InputClassifier()
    result = clf.classify(solid_frame(b=6, g=150, r=2))
    assert result.detected_type == DetectedInputType.NIGHT_VISION, result
    print("PASS: night-vision with minor R/B noise still classified correctly")


def test_grayscale_unknown():
    clf = InputClassifier()
    result = clf.classify(solid_frame(b=20, g=20, r=20))
    assert result.detected_type == DetectedInputType.GRAYSCALE_UNKNOWN, result
    print("PASS: true grayscale (no green tint) classified as indeterminate, not guessed as thermal")


def test_low_light_rgb():
    clf = InputClassifier()
    result = clf.classify(solid_frame(b=30, g=35, r=50))
    assert result.detected_type == DetectedInputType.LOW_LIGHT_RGB, result
    print("PASS: dim-but-colored footage classified as low-light RGB, not night-vision")


def test_uncertain_when_ambiguous():
    clf = InputClassifier()
    # Nearly-neutral color balance, well-lit -- doesn't clearly match any profile.
    result = clf.classify(solid_frame(b=100, g=105, r=108))
    assert result.detected_type == DetectedInputType.UNCERTAIN, result
    print("PASS: ambiguous footage reported as uncertain rather than forced into a category")


def test_smoothing_majority_vote():
    clf = InputClassifier()
    # Feed mostly night-vision frames with one noisy daylight-looking outlier.
    for _ in range(5):
        clf.classify(solid_frame(b=0, g=160, r=0))
    clf.classify(solid_frame(b=40, g=90, r=180))
    assert clf.smoothed_type() == DetectedInputType.NIGHT_VISION, clf.smoothed_type()
    print("PASS: majority-vote smoothing survives a single noisy outlier frame")


def test_thermal_always_flagged_unsupported_regardless_of_detection():
    # Even if the auto-detector thinks a frame looks like clean daylight RGB,
    # an operator-selected THERMAL mode must still refuse to claim a validated
    # thermal result -- this is a hard rule, not a heuristic one.
    for guess in (DetectedInputType.DAYLIGHT_RGB, DetectedInputType.NIGHT_VISION, None):
        result = resolve_pipeline(OperatorInputMode.THERMAL, guess)
        assert result["supported"] is False, result
        assert "NOT SUPPORTED" in result["message"]
    print("PASS: thermal mode never claims a supported/validated pipeline")


def test_auto_mode_never_resolves_to_thermal():
    # AUTO must never silently resolve to a thermal pipeline no matter what
    # was detected -- thermal is operator-selected only, per the module's
    # own design rule.
    for guess in DetectedInputType:
        result = resolve_pipeline(OperatorInputMode.AUTO, guess)
        assert result["pipeline"] != "unsupported_thermal_passthrough", (guess, result)
    print("PASS: AUTO mode never auto-resolves to the thermal pipeline")


def test_daylight_and_mountain_border_both_use_standard_pipeline():
    daylight = resolve_pipeline(OperatorInputMode.DAYLIGHT_RGB, None)
    mountain = resolve_pipeline(OperatorInputMode.MOUNTAIN_BORDER, None)
    assert daylight["supported"] and daylight["pipeline"] == "standard_rgb"
    assert mountain["supported"] and mountain["pipeline"] == "standard_rgb"
    assert "environmental-visibility" in mountain["detail"]
    print("PASS: daylight and mountain-border both map to the standard (supported) pipeline")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"\nAll {len(tests)} input-classifier tests passed.")
