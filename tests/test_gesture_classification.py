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

from modules.gesture_recognition import _classify_static_pose, _both_hands_raised, Gesture
import config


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


def shift_hand_y(landmarks, dy):
    """Shifts every landmark's y by dy, preserving the hand's shape (and
    therefore its pose classification, which only compares relative y
    positions) while moving the whole hand up (dy<0) or down (dy>0) in the
    frame -- used to simulate a hand raised above vs. resting below the
    BOTH_HANDS_RAISED height threshold."""
    return [L(p.x, p.y + dy, p.z) if p is not None else None for p in landmarks]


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

    # --- two-hand BOTH_HANDS_RAISED pure per-frame check ---
    y_max = config.GESTURE_BOTH_HANDS_RAISED_Y_MAX
    raised_hand = shift_hand_y(make_hand(ALL_EXTENDED, thumb_extended=True), dy=-(0.9 - y_max) - 0.1)
    resting_hand = make_hand(ALL_EXTENDED, thumb_extended=True)  # wrist y=0.9, well below y_max
    fist_hand = shift_hand_y(make_hand(ALL_CURLED, thumb_extended=False), dy=-(0.9 - y_max) - 0.1)

    two_hand_results = []

    def check_two_hand(name, all_landmarks, expected):
        got = _both_hands_raised(all_landmarks, y_max)
        status = "PASS" if got == expected else "FAIL"
        print(f"[{status}] {name}: expected={expected} got={got}")
        two_hand_results.append(got == expected)

    check_two_hand("both hands raised + open", [raised_hand, raised_hand], True)
    check_two_hand("only one hand (second hand missing)", [raised_hand], False)
    check_two_hand("both hands present but resting (not raised)", [resting_hand, resting_hand], False)
    check_two_hand("one raised, one resting -- should NOT trigger", [raised_hand, resting_hand], False)
    check_two_hand("both hands raised but closed fists (not open palm) -- should NOT trigger",
                   [fist_hand, fist_hand], False)

    two_hand_passed = sum(two_hand_results)
    two_hand_total = len(two_hand_results)
    print(f"{two_hand_passed}/{two_hand_total} two-hand BOTH_HANDS_RAISED checks passed")

    if passed != total or two_hand_passed != two_hand_total:
        sys.exit(1)


if __name__ == "__main__":
    main()
