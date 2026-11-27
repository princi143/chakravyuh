# CHAKRAVYUH — AI Border Surveillance Prototype

A real (not simulated) backend: YOLOv8n person detection, ByteTrack persistent
tracking, frame-diff + optical-flow background-motion analysis, an explainable
threat-alert engine, Blind-Spot Intelligence (per-region coverage-confidence
mapping), officer/commander auth with software-tamper escalation, a 16-gesture
defense hand-signal vocabulary, multi-zone management, verified offline
operation, and measured environmental-robustness results — served via FastAPI
with a built-in web UI (graphite / ivory / copper / olive / steel theme).

## What this is, honestly

This was built and tested in a cloud sandbox with **no webcam and a
restricted network** (only package registries + GitHub reachable). That
shaped a few things you should know before a demo:

1. **Live webcam + gesture recognition have not been run against a real
   camera or a real hand.** The gesture *classification logic* is real and
   unit-tested against synthetic hand-landmark coordinates (every one of the
   16 gestures, plus the fist-hold escalation and motion-wave detection —
   see `tests/test_gesture_classification.py`), but MediaPipe's real
   landmark output on an actual hand has not been checked against it. The
   `hand_landmarker.task` model also couldn't be downloaded here (this
   sandbox's network blocks `storage.googleapis.com`) — it downloads
   automatically the first time this runs on a machine with normal internet.
   **Run `python -m modules.gesture_recognition` on your laptop and
   physically test each gesture before the demo.**
2. Everything else — upload-video detection, tracking, movement
   classification, threat alerts, blind-spot mapping, auth, tamper
   detection, zones, reports, offline operation, and the live-webcam *video
   path* (not the gesture path) — has been run end-to-end against real
   footage through the actual HTTP/WebSocket API in this sandbox, not just
   unit-tested in isolation.

## Setup

```powershell
pip install -r requirements.txt
python app.py
```

Then open http://localhost:8000 — you'll see a login screen first (see
**Login** below). First run downloads `yolov8n.pt` (~6MB, from GitHub) and,
the first time a gesture feature is used, `hand_landmarker.task` (~8MB, from
Google). After that, **no internet connection is required** — see
"Offline operation" below for how that was actually verified, not just
assumed.

## Login

| Username | Password | Role |
|---|---|---|
| `officer1` | `officer123` | officer — screens live feeds, sees alerts |
| `commander` | `commander123` | commander — everything an officer sees, plus the Security Log (tamper/config-change alerts) |

**Change these before any real use** — they're seeded defaults in
`modules/auth.py`. If anyone edits `config.py`, `app.py`, or
`modules/threat_assessment.py` on disk while the server is running, a
background integrity check (SHA-256 hash comparison, runs every few seconds)
detects it and raises a security-log entry visible to the commander role —
this is the "alert goes to the higher authority if changes are made"
requirement.

## Feature-by-feature status

| Feature | Status |
|---|---|
| YOLOv8n person detection (real inference, no fake outputs) | **Tested** against OpenCV's own pedestrian benchmark clip, bounding boxes visually confirmed |
| Persistent tracking IDs (ByteTrack) | **Tested** — isolated per zone, no cross-zone corruption |
| Movement vs. background classification | **Tested** — synthetic foliage/static clips produced zero false person-alerts |
| Threat alerts (LOW/MEDIUM/HIGH, explainable, not a calibrated probability) | **Tested and recalibrated** — see "The HIGH-alert bug" below |
| **Blind-Spot Intelligence** (per-cell coverage-confidence grid) | **Tested** against a synthetic clip with a deliberately darkened/occluded region and a glare region — both correctly flagged LOW/MEDIUM with the right reasons; a clean well-lit video correctly shows all-HIGH (verified this wasn't a miscalibration — see "Blind-spot calibration check" below) |
| Officer/commander login + role-gated endpoints | **Tested** — session cookies, wrong-password rejection, commander-only Security Log |
| Software/config tamper detection → commander alert | **Tested** — modified `config.py` on disk while server running, confirmed detection + security-log entry within one check cycle |
| **Offline operation** | **Tested** — full server (auth, upload, detection, tracking, alerts, report generation) run end-to-end with network access forcibly blocked; Ultralytics' default telemetry/sync explicitly disabled so no outbound attempt is made at all, not just failed fast |
| **Environmental robustness** (rain/fog/low-light/shadow/noise) | **Measured, not claimed** — see "Environmental robustness results" below |
| Gesture recognition (16 poses/motions, incl. 2 danger signals) | **Classification logic unit-tested only** (synthetic landmarks) — needs real webcam verification, see above |
| Multi-zone isolation | **Tested** — two zones processed concurrently, independent correct reports |
| Video upload end-to-end (API) | **Tested** — upload → background job → poll → CSV + annotated MP4 |
| Report CSV / annotated video export | **Tested** |

## Blind-Spot Intelligence

A 6×8 grid over each camera's frame, continuously scored on texture
(Laplacian variance — flags featureless/occluded patches), exposure (mean
brightness — flags underexposed/overexposed regions), and historical
detection-confidence (EMA — flags regions that consistently produce weak
detections). Each cell is HIGH/MEDIUM/LOW reliability with a plain-language
reason. `GET /api/zones/{zone_id}/blind-spots` returns the full grid;
`show_blind_spots: true` on the live WebSocket overlays it on the video.

**Blind-spot calibration check:** the first full-video test showed *every*
cell at HIGH reliability with zero MEDIUM/LOW, which is exactly the shape of
bug this project caught once before (a threshold that never fires — see the
optical-flow bug below). Rather than accept that, I built a synthetic test
with a deliberately darkened quadrant, an overexposed quadrant, and a
featureless quadrant, confirmed each was correctly flagged LOW/MEDIUM with
the right reason, then re-ran on degraded footage (see next section) where
real occlusion/glare regions were also correctly flagged. The all-HIGH
result on the clean benchmark video was genuine — that scene has no actual
blind spots — not a calibration miss.

## Environmental robustness results

Per the explicit requirement to measure false alarms rather than claim
accuracy: 5 degraded clips (rain, fog, low-light, shadow, sensor noise) were
generated from the *same* real pedestrian footage used throughout testing
(`tests/gen_degraded_clips.py`), so any change in behavior is attributable to
the degradation, not to different content. Run through the real detection +
tracking pipeline (`tests/robustness_harness.py`,
`tests/track_stability_check.py`):

| Condition | Detection-count change vs. clean | Track-ID fragmentation vs. clean |
|---|---|---|
| Rain | −1.4% | **+16.7%** |
| Fog | −1.0% | **+16.7%** |
| Low light | +4.6% (more detections — see note) | **+33.3%** |
| Shadow occlusion | +0.2% | +5.6% |
| Sensor noise | −0.7% | **+27.8%** |

**Reading this honestly:** raw detection count barely moves under any
condition — YOLOv8n keeps finding people. The real weakness is **tracker
stability**: under rain/fog/low-light/noise, the same real person is more
often lost and re-acquired as a brand-new track ID. That's a genuine
false-alarm mechanism (one person logged as several separate "new" track
events) and the actual, measured cost of these conditions — not detection
failure. Low-light showing *more* detections than baseline is flagged, not
hidden: it's consistent with spurious detections on noise/texture in
near-dark frames and would need further investigation before trusting
low-light alert volume. Sample size note: the clean baseline has only 18
unique tracks over the test window, so these percentages are small counts
(e.g. "+16.7%" is 3 extra tracks) — real, but not large-sample statistics.

A natural next step (not yet built): raising ByteTrack's track buffer and/or
gating alert escalation on sustained presence (now that
`ALERT_REVIEW_CRITERIA_FRAMES` is actually wired in — see below) should
reduce fragmentation-driven false alarms; that would be worth measuring
before and after if there's time.

## Offline operation

Verified by running the full server — login, upload, detection, tracking,
alerting, report generation — with network access forcibly broken
(`HTTPS_PROXY` pointed at a closed port, so any real network attempt fails
immediately rather than silently succeeding through an unblocked path). All
of it worked. Additionally, Ultralytics ships with telemetry/HUB sync
enabled by default; this is now explicitly disabled in `config.py` so the
app never even *attempts* an outbound call, rather than relying on one
failing fast. The only genuine one-time network dependencies are the initial
`yolov8n.pt` and `hand_landmarker.task` downloads, both cached locally after
first use.

## The HIGH-alert bug (found by measurement, not assumed away)

`config.py` declared `ALERT_REVIEW_CRITERIA_FRAMES = 20` with a comment
implying HIGH alerts should require ~20 frames of sustained movement — but
nothing in `threat_assessment.py` actually referenced it. The real gate was
purely additive scoring, which reached the HIGH threshold within 2-3 frames
of *any* person being detected and moving, regardless of how briefly. On the
real benchmark video this meant **every single frame raised a MEDIUM or HIGH
alert** — a system that flags everyone as a high threat flags no one
meaningfully. Fixed by actually wiring the sustained-frame count into the
HIGH decision (MEDIUM still fires promptly for any detected person, which is
reasonable — HIGH now requires real sustained presence). Measured before/after
on the same 300 frames: HIGH-level alerts dropped from the un-gated rate to
153 alerts (requiring sustained tracks), while MEDIUM stayed high as
expected for routine detections.

## Gesture recognition — 16-gesture defense hand-signal set

Real field units already use standardized silent hand signals when radio
isn't an option; this maps a subset of that vocabulary to a single camera
view of one hand (MediaPipe HandLandmarker, 21 landmarks):

**Static poses:** open palm, closed fist, thumbs up/down, index point, peace
sign, three fingers, four fingers, OK sign (pinch), call sign ("shaka").
**Motion:** swipe left/right/up/down.
**Danger signals** (wired to raise a real HIGH alert via
`ThreatEngine.raise_manual_alert()`, never just a silent UI action):
- **Fist held** ≥ ~1s (`GESTURE_DANGER_HOLD_FRAMES`) — matches the real
  military "danger/enemy in sight" signal (a held, raised fist).
- **Distress wave** — rapid side-to-side hand motion with ≥3 direction
  reversals in under 1.2s, the real "attract attention" distress motion.

All 10 static poses, the fist-hold escalation, and all 4 motion gestures +
the distress-wave reversal-counter are unit-tested with synthetic landmark
data (`tests/test_gesture_classification.py`) — 10/10 static-pose tests and
all motion tests pass. **None of this has been tested against a real hand**;
in particular, re-check the OK-sign pinch-distance threshold and the
fist-hold frame count against your laptop's actual camera and frame rate.

## Known limitations / bugs found and fixed while testing

- Ultralytics' tracker needed `lapx` as an extra dependency — added to
  `requirements.txt`.
- The background-motion optical-flow threshold was originally mis-calibrated
  (too high to ever fire) — retuned against a measured noise floor and a
  measured real-motion sample; documented inline in `config.py`.
- A `numpy.float32` value was leaking into track history and crashed the
  live WebSocket on a session's second frame — fixed by casting at the
  source.
- Originally shared one YOLO model instance across all zones; this silently
  wiped tracking history every time two zones alternated frames. Each zone
  now gets its own model instance.
- `mediapipe` on this Python version no longer ships the old
  `mediapipe.solutions.hands` API — rewritten against the current
  `mediapipe.tasks.python.vision.HandLandmarker` API.
- `ALERT_REVIEW_CRITERIA_FRAMES` was declared but dead code — see "The
  HIGH-alert bug" above.

## Honest scope note

This is a visible-light, single-camera-type video analytics layer — it does
**not** include thermal/IR, radar, seismic/acoustic sensors, or sensor
fusion, which real deployed border systems (towers, smart fences) rely on
heavily. It's best framed as a coverage-assurance and alerting layer that
could sit on top of existing CCTV, not a complete border-security system.
The genuinely differentiated idea here is Blind-Spot Intelligence — a
runtime, per-region reliability map — which addresses a real, documented
failure mode of deployed systems (towers seeing far less than their
advertised coverage, and attackers deliberately blinding sensors) that
plain person-detection demos don't address at all.

## Project structure

```
CHAKRAVYUH/
    app.py                     # FastAPI app: REST + WebSocket endpoints, auth-gated
    config.py                  # all tunable thresholds, documented, offline-hardened
    requirements.txt
    static/index.html          # built-in web UI (graphite/ivory/copper/olive/steel theme)
    modules/
        human_detection.py       # YOLO detection + tracking
        object_tracking.py       # IoU bookkeeping for stillness detection
        movement_analysis.py     # human vs background movement classification
        threat_assessment.py     # explainable alert engine + manual (gesture) alerts
        blind_spot.py            # coverage-confidence grid
        gesture_recognition.py   # 16-gesture defense hand-signal recognizer
        auth.py                  # login, sessions, software-integrity monitoring
        zone_manager.py          # multi-zone bookkeeping
        report_generator.py      # CSV / run reports
        video_input.py           # shared pipeline (upload + live)
    tests/
        gen_degraded_clips.py          # synthetic rain/fog/low-light/shadow/noise generator
        robustness_harness.py          # alert-rate comparison, clean vs degraded
        track_stability_check.py       # track-ID fragmentation comparison
        test_gesture_classification.py # synthetic-landmark unit tests for all 16 gestures
    footage/, processed/, reports/, models/
```

## First run on your laptop (to actually verify webcam + gestures)

```powershell
python -m modules.gesture_recognition
```

This downloads the hand-landmarker model, opens your webcam, and prints
recognized gestures live (danger signals are marked). Test every pose in the
module's docstring, and confirm the fist-hold and distress-wave danger
signals trigger reliably, before relying on `/ws/gestures` for a demo.

## Frontend note

The polished `chakravyuh-d9tepngd.manus.space` site is a separate,
fully client-side simulated demo with no backend hook and no available
source. `static/index.html` here is a new UI, in the requested
graphite/ivory/copper/olive/steel theme, wired to this real backend.
