"""
Complementary robustness metric: track-ID stability.

The alert-level comparison in robustness_harness.py turned out to be
saturated -- the threat engine's current scoring weights put almost every
tracked, moving person at HIGH within ~3-4 frames even in the clean
baseline (see finding below), so "extra alert frames vs. baseline" is ~0%
everywhere and tells us nothing about environmental robustness specifically.

A more meaningful signal for "does bad weather cause false alarms": does
degradation cause the TRACKER to lose and re-acquire the same real person
as a brand new track ID? Every new ID starts its own alert-escalation
sequence from zero, so tracker instability under rain/fog/noise is a
genuine, practical false-alarm mechanism (one real person logged as
several separate "intrusion" events) -- independent of the scoring-weight
issue above.
"""
import sys
import cv2

sys.path.insert(0, ".")
from modules.human_detection import HumanDetector

MAX_FRAMES = 300


def run(video_path, token):
    cap = cv2.VideoCapture(video_path)
    det = HumanDetector()
    ids = set()
    confidences = []
    n = 0
    while n < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        for d in det.detect_and_track(frame, source_token=token):
            ids.add(d.track_id)
            confidences.append(d.confidence)
        n += 1
    cap.release()
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return len(ids), avg_conf, len(confidences)


def main():
    base_ids, base_conf, base_n = run("footage/vtest.avi", "base")
    print(f"baseline: {base_ids} distinct track IDs over 300 frames, avg conf {base_conf:.3f}, {base_n} detection-events")
    for cond in ["rain", "fog", "low_light", "shadow", "noise"]:
        ids, conf, n = run(f"footage/degraded/{cond}.mp4", cond)
        extra_ids_pct = 100.0 * (ids - base_ids) / base_ids if base_ids else float("nan")
        print(f"{cond:<10}: {ids} IDs ({extra_ids_pct:+.1f}% vs baseline), avg conf {conf:.3f} ({conf - base_conf:+.3f}), {n} events")


if __name__ == "__main__":
    main()
