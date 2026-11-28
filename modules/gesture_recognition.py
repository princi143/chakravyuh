"""
MediaPipe Hands-based gesture recognition -- defense/field hand-signal set.

Real border and field units already communicate with a known, standardized
vocabulary of silent hand signals (US military/NATO arm-and-hand signals,
and the civilian equivalents divers/riggers use for the same reason: no
radio, no noise, line-of-sight only). This module recognizes a subset of
that vocabulary from a single camera view of one hand, so a person moving
near a monitored zone -- or an officer at a console -- can signal the
system directly, without touching a keyboard.

Two different consumers of a recognized gesture:
  1. UI actions (navigate zones, acknowledge/dismiss an alert) -- convenience,
     low stakes if misread.
  2. DANGER / DISTRESS signals -- these are explicitly separated (see
     DANGER_GESTURES below) and are wired in app.py to raise a real HIGH
     alert via ThreatEngine.raise_manual_alert(), not just a UI event. A
     misread here is a false alarm, not a missed danger signal, which is
     the direction you want a safety-relevant classifier to be wrong in --
     see GESTURE_MIN_DETECTION_CONFIDENCE / debounce / hold-time below for
     how that's kept in check.

Gesture vocabulary (12 static poses + 4 motion gestures + 1 two-hand signal = 17 total):
  Static poses (single-frame hand shape):
    - OPEN_PALM          five fingers + thumb extended, facing camera
                           -> UI: acknowledge alert
    - CLOSED_FIST        all fingers + thumb curled
                           -> UI: STOP / HALT marker (brief)
    - FIST_HELD          CLOSED_FIST sustained >= GESTURE_DANGER_HOLD_FRAMES
                           -> DANGER: matches the real "freeze/danger" signal
                              (a held, raised fist is the actual NATO signal
                              for "enemy in sight / danger")
    - THUMBS_UP          -> UI: mark alert reviewed / "status OK"
    - THUMBS_DOWN        -> UI: dismiss alert / "not OK"
    - INDEX_POINT        only index extended -> UI: direction marker
    - PEACE_SIGN         index + middle extended ("V")
                           -> UI/count: numeral 2
    - THREE_FINGERS      index + middle + ring extended -> numeral 3
    - FOUR_FINGERS       four fingers, thumb tucked -> numeral 4
    - OK_SIGN            thumb tip + index tip pinched into a circle,
                          other three fingers extended
                           -> UI: "all clear" (the actual diver/field OK sign)
    - CALL_SIGN          thumb + pinky extended, middle fingers curled
                          ("shaka"/phone shape)
                           -> UI: "need radio contact"
    - AMBIGUOUS / NONE   classifier could not confidently resolve a pose

  Motion gestures (short rolling window of wrist position):
    - SWIPE_LEFT / SWIPE_RIGHT   fast horizontal wrist travel -> UI: prev/next zone
    - SWIPE_UP / SWIPE_DOWN      fast vertical wrist travel   -> UI: zoom/detail toggle
    - DISTRESS_WAVE              rapid side-to-side reversals within a short
                                  window (the real-world "waving to attract
                                  attention" distress motion, used when no
                                  static sign is practical)
                                   -> DANGER

  Two-hand signal (requires both hands visible in frame):
    - BOTH_HANDS_RAISED          both hands open-palm, both wrists above
                                  GESTURE_BOTH_HANDS_RAISED_Y_MAX of the frame,
                                  sustained >= GESTURE_BOTH_HANDS_HOLD_FRAMES
                                  (the real-world "hands up / need help"
                                  signal used in hiking, diving and
                                  aviation distress signaling when no other
                                  equipment is available)
                                   -> DANGER (assistance request)

IMPORTANT / honesty note (unchanged from the original build):
The pip-installed `mediapipe` on this host (0.10.32, the newest build
available for Python 3.13) has DROPPED the old `mediapipe.solutions.hands`
API entirely -- only `mediapipe.tasks.python.vision.HandLandmarker` (the
newer Tasks API) ships with this package now. That Tasks API requires a
`.task` model file that is downloaded on first use; this cloud sandbox's
network is restricted to package registries and GitHub, so it cannot reach
storage.googleapis.com to fetch that file, and NONE of the 16 gestures
above have been verified against a real hand or webcam in this environment.
What HAS been verified here (see tests/test_gesture_classification.py):
the pure-geometry `_classify_static_pose()` function, against synthetic
landmark sets constructed to represent each of the 12 static poses. That
confirms the classification LOGIC is internally consistent and each pose
is geometrically distinguishable from the others -- it does NOT confirm
MediaPipe's real hand-landmark output will land in the same regions for a
real hand, different hand sizes, or oblique camera angles. `ensure_model()`
below will download the model automatically the first time this runs on
your laptop, which has normal internet access. Run
`python -m modules.gesture_recognition` once there to confirm the download
and a live self-test with your own hand -- in particular, re-check the
OK_SIGN pinch-distance threshold and the FIST_HELD hold-duration against
your own camera's frame rate before relying on either for the demo.

BOTH_HANDS_RAISED is additionally untested in one specific way the others
aren't: it needs TWO hands in frame simultaneously, which requires both the
`num_hands=2` landmarker option (changed from 1) and a wider/farther camera
framing than a single-hand demo uses. It also relies on a plain wrist-height
heuristic (GESTURE_BOTH_HANDS_RAISED_Y_MAX), not real shoulder-relative pose
estimation, so re-check that threshold against your own camera's framing
before the demo -- a hand raised from a crouch, or a very close-up webcam
shot, may not cross the configured line even when a person would clearly
read it as "hands up."
"""
from __future__ import annotations

import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

import config

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = config.MODELS_DIR / "hand_landmarker.task"


def ensure_model() -> Path:
    """Download the HandLandmarker model file if it isn't already present."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
        return MODEL_PATH
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


class Gesture(str, Enum):
    OPEN_PALM = "open_palm"
    CLOSED_FIST = "closed_fist"
    FIST_HELD = "fist_held"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    INDEX_POINT = "index_point"
    PEACE_SIGN = "peace_sign"
    THREE_FINGERS = "three_fingers"
    FOUR_FINGERS = "four_fingers"
    OK_SIGN = "ok_sign"
    CALL_SIGN = "call_sign"
    SWIPE_LEFT = "swipe_left"
    SWIPE_RIGHT = "swipe_right"
    SWIPE_UP = "swipe_up"
    SWIPE_DOWN = "swipe_down"
    DISTRESS_WAVE = "distress_wave"
    BOTH_HANDS_RAISED = "both_hands_raised"
    AMBIGUOUS = "ambiguous"
    NONE = "none"


# Gestures that mean "danger/distress" and are wired to raise a real alert
# (see app.py's /ws/gestures handler), never just a UI action.
DANGER_GESTURES = {Gesture.FIST_HELD, Gesture.DISTRESS_WAVE, Gesture.BOTH_HANDS_RAISED}


def is_danger_signal(gesture: Gesture) -> bool:
    return gesture in DANGER_GESTURES


# Landmark indices (MediaPipe Hands, 21 points per hand) -- unchanged between
# the old solutions API and the new Tasks API; both return the same 21-point
# hand topology with .x/.y/.z normalized coordinates per landmark.
WRIST = 0
THUMB_TIP, THUMB_IP, THUMB_MCP = 4, 3, 2
INDEX_TIP = 8
FINGER_TIPS = [8, 12, 16, 20]      # index, middle, ring, pinky
FINGER_PIPS = [6, 10, 14, 18]


def _xy(landmarks, idx) -> np.ndarray:
    return np.array([landmarks[idx].x, landmarks[idx].y])


def _finger_extended(landmarks, tip_idx, pip_idx) -> bool:
    wrist = _xy(landmarks, WRIST)
    tip = _xy(landmarks, tip_idx)
    pip = _xy(landmarks, pip_idx)
    return np.linalg.norm(tip - wrist) > np.linalg.norm(pip - wrist)


def _hand_scale(landmarks) -> float:
    """Rough hand size in normalized-image units, used to scale distance
    thresholds (e.g. the OK-sign pinch) so they don't depend on how close
    the hand is to the camera."""
    wrist = _xy(landmarks, WRIST)
    middle_mcp = _xy(landmarks, 9)
    return max(np.linalg.norm(middle_mcp - wrist), 1e-6)


def _classify_static_pose(landmarks) -> tuple[Gesture, float]:
    """
    Pure geometry, no model inference -- takes the 21 hand landmarks
    MediaPipe already produced and classifies the static pose. Unit-tested
    in tests/test_gesture_classification.py against synthetic landmark sets
    for every pose below.
    """
    four_fingers_extended = [
        _finger_extended(landmarks, t, p) for t, p in zip(FINGER_TIPS, FINGER_PIPS)
    ]
    index_ext, middle_ext, ring_ext, pinky_ext = four_fingers_extended
    n_extended = sum(four_fingers_extended)

    thumb_tip = _xy(landmarks, THUMB_TIP)
    thumb_mcp = _xy(landmarks, THUMB_MCP)
    wrist = _xy(landmarks, WRIST)
    thumb_extended = np.linalg.norm(thumb_tip - wrist) > np.linalg.norm(thumb_mcp - wrist)
    scale = _hand_scale(landmarks)

    # OK sign: thumb tip and index tip pinched close together, while the
    # other three fingers stay extended. Checked before the generic
    # finger-count rules below because the pinch collapses the "index
    # extended" geometric test in a way that's distinctive on its own.
    index_tip = _xy(landmarks, INDEX_TIP)
    pinch_dist = np.linalg.norm(thumb_tip - index_tip) / scale
    if pinch_dist < 0.35 and middle_ext and ring_ext and pinky_ext:
        return Gesture.OK_SIGN, 0.85

    if n_extended == 4 and thumb_extended:
        return Gesture.OPEN_PALM, 0.9

    if n_extended == 0 and thumb_extended:
        if thumb_tip[1] < wrist[1] - 0.05:
            return Gesture.THUMBS_UP, 0.85
        if thumb_tip[1] > wrist[1] + 0.05:
            return Gesture.THUMBS_DOWN, 0.85
        return Gesture.AMBIGUOUS, 0.4

    if n_extended == 0 and not thumb_extended:
        return Gesture.CLOSED_FIST, 0.8

    if index_ext and not middle_ext and not ring_ext and not pinky_ext and not thumb_extended:
        return Gesture.INDEX_POINT, 0.8

    if index_ext and middle_ext and not ring_ext and not pinky_ext:
        return Gesture.PEACE_SIGN, 0.8

    if index_ext and middle_ext and ring_ext and not pinky_ext:
        return Gesture.THREE_FINGERS, 0.75

    if n_extended == 4 and not thumb_extended:
        return Gesture.FOUR_FINGERS, 0.75

    if thumb_extended and pinky_ext and not index_ext and not middle_ext and not ring_ext:
        return Gesture.CALL_SIGN, 0.75

    return Gesture.NONE, 0.0


def _is_open_palm_raised(landmarks, y_max: float) -> bool:
    """True if this single hand is an open palm AND its wrist sits above
    (numerically less than) y_max of the frame height. Used per-hand by the
    two-hand BOTH_HANDS_RAISED check below -- a reused building block of
    _classify_static_pose's OPEN_PALM rule, not a new classifier."""
    gesture, _ = _classify_static_pose(landmarks)
    if gesture != Gesture.OPEN_PALM:
        return False
    wrist = _xy(landmarks, WRIST)
    return wrist[1] < y_max


def _both_hands_raised(all_landmarks: list, y_max: float) -> bool:
    """Pure per-frame check: are (at least) the first two detected hands both
    open-palm and both raised above y_max? No temporal/hold-frame state here
    -- that streak+debounce logic lives in GestureRecognizer.process(), which
    needs a real MediaPipe landmarker and so isn't unit-testable in this
    sandbox (see the module docstring); this pure function is."""
    if len(all_landmarks) < 2:
        return False
    return all(_is_open_palm_raised(lm, y_max) for lm in all_landmarks[:2])


@dataclass
class GestureEvent:
    gesture: Gesture
    confidence: float
    timestamp: float
    is_danger: bool = False


class GestureRecognizer:
    """
    Wraps mediapipe.tasks.python.vision.HandLandmarker in IMAGE running mode
    (one still frame per call -- matches how both the uploaded-video loop and
    the live-webcam loop feed frames in this project).
    """

    def __init__(self):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            HandLandmarker,
            HandLandmarkerOptions,
            RunningMode,
        )
        import mediapipe as mp

        model_path = ensure_model()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=config.GESTURE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.GESTURE_MIN_TRACKING_CONFIDENCE,
        )
        self._mp = mp
        self.landmarker = HandLandmarker.create_from_options(options)
        self._wrist_history: deque[tuple[float, float, float]] = deque(maxlen=20)  # (x, y, t)
        self._last_fired: dict[Gesture, float] = {}
        self._fist_streak = 0
        self._both_raised_streak = 0

    def close(self):
        self.landmarker.close()

    def _debounced(self, gesture: Gesture) -> bool:
        now = time.time()
        last = self._last_fired.get(gesture, 0)
        if now - last < config.GESTURE_DEBOUNCE_SECONDS:
            return False
        self._last_fired[gesture] = now
        return True

    def _check_motion(self) -> tuple[Gesture, float] | None:
        """Looks at the rolling wrist-position window for swipes or the
        rapid-reversal distress wave. Only called when the current frame's
        static pose is NONE (open hand in transit, not a held sign)."""
        if len(self._wrist_history) < 5:
            return None

        xs = [p[0] for p in self._wrist_history]
        ys = [p[1] for p in self._wrist_history]
        t0, t1 = self._wrist_history[0][2], self._wrist_history[-1][2]
        dt = max(t1 - t0, 1e-6)
        if dt > config.GESTURE_MOTION_WINDOW_S:
            return None

        dx = xs[-1] - xs[0]
        dy = ys[-1] - ys[0]

        # Distress wave: count direction reversals in x over the window.
        # A deliberate "come here / help" wave reverses several times in
        # under a second; a single swipe reverses zero or one times.
        reversals = 0
        last_sign = None
        for i in range(1, len(xs)):
            d = xs[i] - xs[i - 1]
            if abs(d) < 0.01:
                continue
            sign = d > 0
            if last_sign is not None and sign != last_sign:
                reversals += 1
            last_sign = sign
        if reversals >= config.GESTURE_DISTRESS_WAVE_REVERSALS:
            return Gesture.DISTRESS_WAVE, 0.8

        if abs(dx) > 0.25 and abs(dx) > abs(dy):
            return (Gesture.SWIPE_RIGHT if dx > 0 else Gesture.SWIPE_LEFT), min(abs(dx) * 2, 0.95)
        if abs(dy) > 0.25 and abs(dy) > abs(dx):
            return (Gesture.SWIPE_DOWN if dy > 0 else Gesture.SWIPE_UP), min(abs(dy) * 2, 0.95)

        return None

    def process(self, frame_rgb: np.ndarray) -> tuple[GestureEvent | None, list]:
        """
        frame_rgb: numpy array in RGB (NOT BGR -- caller must convert from
        OpenCV's default BGR before calling this).
        """
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.landmarker.detect(mp_image)

        if not result.hand_landmarks:
            self._wrist_history.clear()
            self._fist_streak = 0
            self._both_raised_streak = 0
            return None, []

        all_landmarks = result.hand_landmarks  # list of per-hand landmark lists

        # Two-hand check takes priority over single-hand poses when both hands
        # are visible: a person signaling "hands up" has both hands in frame,
        # which single-hand logic below would otherwise just read as hand[0]'s
        # OPEN_PALM (a low-stakes UI action), silently losing the real signal.
        if len(all_landmarks) >= 2:
            both_raised = _both_hands_raised(all_landmarks, config.GESTURE_BOTH_HANDS_RAISED_Y_MAX)
            if both_raised:
                self._both_raised_streak += 1
            else:
                self._both_raised_streak = 0
            if self._both_raised_streak >= config.GESTURE_BOTH_HANDS_HOLD_FRAMES:
                if not self._debounced(Gesture.BOTH_HANDS_RAISED):
                    return None, all_landmarks
                return (
                    GestureEvent(gesture=Gesture.BOTH_HANDS_RAISED, confidence=0.85,
                                 timestamp=time.time(), is_danger=True),
                    all_landmarks,
                )
        else:
            self._both_raised_streak = 0

        landmarks = all_landmarks[0]  # primary hand for all single-hand gestures below

        wrist = landmarks[WRIST]
        self._wrist_history.append((wrist.x, wrist.y, time.time()))

        gesture, conf = _classify_static_pose(landmarks)

        # FIST_HELD: a CLOSED_FIST sustained across consecutive frames is the
        # danger signal; a single-frame fist is just the brief STOP marker.
        if gesture == Gesture.CLOSED_FIST:
            self._fist_streak += 1
            if self._fist_streak >= config.GESTURE_DANGER_HOLD_FRAMES:
                gesture, conf = Gesture.FIST_HELD, 0.9
        else:
            self._fist_streak = 0

        if gesture == Gesture.NONE:
            motion = self._check_motion()
            if motion:
                gesture, conf = motion

        if gesture in (Gesture.NONE, Gesture.AMBIGUOUS):
            return None, [landmarks]

        if not self._debounced(gesture):
            return None, [landmarks]

        return (
            GestureEvent(gesture=gesture, confidence=conf, timestamp=time.time(),
                         is_danger=is_danger_signal(gesture)),
            [landmarks],
        )


# UI-action gestures -- low stakes, just navigate/acknowledge. Danger
# gestures (FIST_HELD, DISTRESS_WAVE) are intentionally NOT in this map;
# they're handled separately in app.py via ThreatEngine.raise_manual_alert()
# so a danger signal can never be silently swallowed as a mere UI action.
GESTURE_ACTION_MAP = {
    Gesture.OPEN_PALM: "confirm_alert",
    Gesture.CLOSED_FIST: "halt_marker",
    Gesture.THUMBS_UP: "mark_reviewed",
    Gesture.THUMBS_DOWN: "dismiss_alert",
    Gesture.INDEX_POINT: "direction_marker",
    Gesture.PEACE_SIGN: "numeral_2",
    Gesture.THREE_FINGERS: "numeral_3",
    Gesture.FOUR_FINGERS: "numeral_4",
    Gesture.OK_SIGN: "all_clear",
    Gesture.CALL_SIGN: "request_radio_contact",
    Gesture.SWIPE_LEFT: "previous_zone",
    Gesture.SWIPE_RIGHT: "next_zone",
    Gesture.SWIPE_UP: "zoom_in",
    Gesture.SWIPE_DOWN: "zoom_out",
}


if __name__ == "__main__":
    # Self-test entry point to run ON YOUR LAPTOP (needs internet once, and a
    # webcam). Not runnable in the cloud sandbox this file was authored in.
    import cv2

    print("Downloading/verifying hand landmarker model...")
    ensure_model()
    print("Model ready at", MODEL_PATH)

    recognizer = GestureRecognizer()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No webcam available on this machine -- cannot self-test live.")
    else:
        # requirements.txt pins opencv-python-headless (the FastAPI server never
        # needs a GUI window), but that build has no cv2.imshow support. The
        # real app doesn't need it either -- the browser renders the webcam
        # feed, not OpenCV -- so this is only cosmetic for this standalone
        # debug script. Fall back to a printout-only loop if imshow errors.
        display_available = True
        print("Webcam opened. Try each pose in the module docstring. Hold a fist")
        print("for ~1s to trigger FIST_HELD (danger), or wave rapidly side-to-side")
        print("for DISTRESS_WAVE (danger). Press 'q' to quit (or Ctrl+C if no preview window appears).")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                event, landmarks = recognizer.process(rgb)
                if event:
                    tag = " *** DANGER ***" if event.is_danger else ""
                    print(event.gesture.value, round(event.confidence, 2), tag)
                if display_available:
                    try:
                        cv2.imshow("gesture self-test", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except cv2.error:
                        display_available = False
                        print(
                            "(No GUI support in this OpenCV build -- continuing "
                            "without a preview window. Recognized gestures still "
                            "print above. Press Ctrl+C to stop, or "
                            "'pip install opencv-python' for a live preview.)"
                        )
        except KeyboardInterrupt:
            print("Stopped.")
        cap.release()
        if display_available:
            cv2.destroyAllWindows()
    recognizer.close()
