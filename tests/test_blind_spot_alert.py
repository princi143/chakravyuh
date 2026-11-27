"""
Direct test of BlindSpotAnalyzer.check_coverage_alert()'s hysteresis transition
logic, isolated from the full YOLO pipeline (which is too slow to iterate on
for this). Builds synthetic frames with a controlled dark/featureless region
to drive low_reliability_fraction up past the alert threshold, then switches
to bright/textured frames to drive it back down past the recovery threshold,
and asserts the transition events fire exactly once each, in the right
direction, not on every frame.

Run: python3 tests/test_blind_spot_alert.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from modules.blind_spot import BlindSpotAnalyzer

WIDTH, HEIGHT = 640, 480
THRESHOLD = 0.25


def make_frame(dark_cols: int, rng: np.random.Generator) -> np.ndarray:
    """
    8-col grid. The leftmost `dark_cols` columns are near-black and
    featureless (low texture + underexposed -> LOW reliability). The rest is
    bright random noise (high texture, no brightness issue -> HIGH
    reliability). dark_cols=0 means the whole frame is bright/textured.
    """
    frame = (rng.integers(150, 200, size=(HEIGHT, WIDTH, 3), dtype=np.uint8))
    col_w = WIDTH // 8
    for c in range(dark_cols):
        x0, x1 = c * col_w, (c + 1) * col_w
        frame[:, x0:x1, :] = rng.integers(0, 4, size=(HEIGHT, x1 - x0, 3), dtype=np.uint8)
    return frame


def run():
    rng = np.random.default_rng(42)
    analyzer = BlindSpotAnalyzer()
    events = []

    # Phase 1: settle on a fully-bright/textured frame (should stay HIGH everywhere).
    for _ in range(25):
        f = make_frame(dark_cols=0, rng=rng)
        analyzer.update(f, detections=[])
        ev = analyzer.check_coverage_alert(THRESHOLD)
        if ev:
            events.append(("phase1", ev))

    frac_after_phase1 = analyzer.summary()["low_reliability_fraction"]
    print(f"After phase 1 (all bright/textured): low_reliability_fraction={frac_after_phase1}")
    assert frac_after_phase1 < THRESHOLD, "baseline should not already be degraded"
    assert events == [], f"no transition should fire while staying healthy, got {events}"

    # Phase 2: darken 4 of 8 columns (fraction = 0.5, well above 0.25 threshold).
    # The analyzer's brightness/texture EMAs settle slowly (alpha=0.05) once past
    # the first 20 frames, mirroring a real camera where a gradual occlusion
    # (e.g. fog rolling in) shouldn't flip the status on a single noisy frame --
    # so this phase needs enough frames for the EMA to actually cross the line.
    for i in range(250):
        f = make_frame(dark_cols=4, rng=rng)
        analyzer.update(f, detections=[])
        ev = analyzer.check_coverage_alert(THRESHOLD)
        if ev:
            events.append(("phase2", i, ev))

    frac_after_phase2 = analyzer.summary()["low_reliability_fraction"]
    print(f"After phase 2 (4/8 cols dark): low_reliability_fraction={frac_after_phase2}")
    degraded_events = [e for e in events if e[2]["transition"] == "degraded"]
    assert len(degraded_events) == 1, f"expected exactly one degraded transition, got {degraded_events}"
    assert frac_after_phase2 >= THRESHOLD

    # Phase 3: back to fully bright/textured -- should recover below the hysteresis
    # recovery threshold (0.7 * 0.25 = 0.175) and fire exactly one recovered event.
    for i in range(250):
        f = make_frame(dark_cols=0, rng=rng)
        analyzer.update(f, detections=[])
        ev = analyzer.check_coverage_alert(THRESHOLD)
        if ev:
            events.append(("phase3", i, ev))

    frac_after_phase3 = analyzer.summary()["low_reliability_fraction"]
    print(f"After phase 3 (back to all bright/textured): low_reliability_fraction={frac_after_phase3}")
    recovered_events = [e for e in events if e[2]["transition"] == "recovered"]
    assert len(recovered_events) == 1, f"expected exactly one recovered transition, got {recovered_events}"
    assert frac_after_phase3 <= THRESHOLD * 0.7

    # No further events should fire if we keep feeding stable bright frames.
    extra = []
    for _ in range(10):
        f = make_frame(dark_cols=0, rng=rng)
        analyzer.update(f, detections=[])
        ev = analyzer.check_coverage_alert(THRESHOLD)
        if ev:
            extra.append(ev)
    assert extra == [], f"should stay quiet once settled, got {extra}"

    print(f"\nAll events in order: {[(e[0], e[-1]['transition']) for e in events]}")
    print("PASS: exactly one degraded + one recovered transition, no flapping.")


if __name__ == "__main__":
    run()
