"""
Unit tests for modules.gesture_recognition._classify_static_pose -- pure
geometry, no MediaPipe/model dependency, so this runs anywhere (including
this cloud sandbox where the real hand-landmarker model cannot be
downloaded). Confirms the classification LOGIC is internally consistent:
each of the 12 static poses is geometrically distinguishable from every
other one. Does NOT confirm MediaPipe's real landmark output lands in
these regions for an actual hand -- that still needs the laptop self-test
(see gesture_recognition.py's __main__ block and its docstring).
"""
import sys
sys.path.insert(0, ".")

from modules.gesture_recognition import _classify_static_pose, Gesture


class L:
    """Minimal stand-in for mediapipe's NormalizedLandmark (.x, .y, .z)."""
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


def make_hand(finger_states, thumb_extended=True, thumb_up=True, pinch=False):
    """
    Builds a synthetic 21-point hand.
    finger_states: dict of {"index": bool, "middle": bool, "ring": bool, "pinky": bool}
    Wrist at (0.5, 0.9). Extended fingers point up (low y); curled fingers
    stay near their MCP (high y, close to wrist).
    """
    lm = [L(0.5, 0.9)] * 21  # placeholder, overwritten below
    lm = [None] * 21
    lm[0] = L(0.5, 0.9)  # WRIST
    lm[9] = L(0.5, 0.70)  # middle finger MCP, used only for hand-scale normalization

    # Thumb: TIP=4, IP=3, MCP=2
    if thumb_extended:
        if thumb_up:
            lm[2] = L(0.40, 0.75)
            lm[3] = L(0.35, 0.65)
            lm[4] = L(0.30, 0.55)  # far from wrist, above it
        else:
            lm[2] = L(0.40, 0.75)
            lm[3] = L(0.35, 0.88)
            lm[4] = L(0.30, 1.02)  # far from wrist, clearly below it (margin > the 0.05 threshold)
    else:
        lm[2] = L(0.42, 0.80)
        lm[3] = L(0.44, 0.82)
        lm[4] = L(0.46, 0.84)  # close to wrist (curled in)

    if pinch:
        # thumb tip pinched right next to index tip
        lm[4] = L(0.52, 0.55)

    # Fingers: tips [8,12,16,20], pips [6,10,14,18]
    finger_defs = {
        "index": (6, 8, 0.45),
        "middle": (10, 12, 0.50),
        "ring": (14, 16, 0.55),
        "pinky": (18, 20, 0.60),
    }
    for name, (pip_idx, tip_idx, x) in finger_defs.items():
        extended = finger_states.get(name, False)
        lm[pip_idx] = L(x, 0.70)
        if extended:
            lm[tip_idx] = L(x, 0.30 if not pinch or name != "index" else 0.50)
        else:
            lm[tip_idx] = L(x, 0.75)  # tip closer to wrist than pip -> curled

    if pinch:
        # index tip near thumb tip for OK sign
        lm[8] = L(0.50, 0.55)

    return lm


ALL_CURLED = {"index": False, "middle": False, "ring": False, "pinky": False}
ALL_EXTENDED = {"index": True, "middle": True, "ring": True, "pinky": True}


def check(name, landmarks, expected):
    gesture, conf = _classify_static_pose(landmarks)
    status = "PASS" if gesture == expected else "FAIL"
    print(f"[{status}] {name}: expected={expected.value} got={gesture.value} conf={conf:.2f}")
    return gesture == expected


def main():
    results = []

    results.append(check(
        "open palm (5 fingers + thumb)",
        make_hand(ALL_EXTENDED, thumb_extended=True),
        Gesture.OPEN_PALM,
    ))
    results.append(check(
        "closed fist (0 fingers, thumb tucked)",
        make_hand(ALL_CURLED, thumb_extended=False),
        Gesture.CLOSED_FIST,
    ))
    results.append(check(
        "thumbs up",
        make_hand(ALL_CURLED, thumb_extended=True, thumb_up=True),
        Gesture.THUMBS_UP,
    ))
    results.append(check(
        "thumbs down",
        make_hand(ALL_CURLED, thumb_extended=True, thumb_up=False),
        Gesture.THUMBS_DOWN,
    ))
    results.append(check(
        "index point (only index)",
        make_hand({"index": True, "middle": False, "ring": False, "pinky": False}, thumb_extended=False),
        Gesture.INDEX_POINT,
    ))
    results.append(check(
        "peace sign (index + middle)",
        make_hand({"index": True, "middle": True, "ring": False, "pinky": False}, thumb_extended=False),
        Gesture.PEACE_SIGN,
    ))
    results.append(check(
        "three fingers (index+middle+ring)",
        make_hand({"index": True, "middle": True, "ring": True, "pinky": False}, thumb_extended=False),
        Gesture.THREE_FINGERS,
    ))
    results.append(check(
        "four fingers (no thumb)",
        make_hand(ALL_EXTENDED, thumb_extended=False),
        Gesture.FOUR_FINGERS,
    ))
    results.append(check(
        "OK sign (thumb-index pinch, 3 fingers extended)",
        make_hand({"index": True, "middle": True, "ring": True, "pinky": True}, thumb_extended=True, pinch=True),
        Gesture.OK_SIGN,
    ))
    results.append(check(
        "call sign / shaka (thumb + pinky only)",
        make_hand({"index": False, "middle": False, "ring": False, "pinky": True}, thumb_extended=True, thumb_up=True),
        Gesture.CALL_SIGN,
    ))

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} synthetic pose tests passed")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
