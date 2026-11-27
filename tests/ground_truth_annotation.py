"""
Ground-truth annotation scaffold for measuring REAL precision/recall/F1 of
HumanDetector -- not the environmental-robustness harness's false-alarm-rate
PROXY (tests/robustness_harness.py), which compares degraded footage against
itself and never needed ground truth. This is the real thing: "did the
detector find the people that were actually there, and nothing else."

Honesty note (per the project's standing rule: never invent accuracy
numbers): NOTHING in this file or tests/score_against_ground_truth.py
produces a precision/recall/F1 figure on its own. No frames have been
hand-labeled in this environment -- doing so requires a person looking at
each sampled frame and drawing/approving boxes, which this sandbox cannot
do faithfully by guessing pixel coordinates from a video it hasn't had a
human review. What IS real: the sampling, the JSON schema, the IoU-matching
scorer, and the fact that both have been smoke-tested against a trivial
synthetic case (see score_against_ground_truth.py's __main__ self-test).
Precision/recall/F1 for this project's actual footage are PENDING REAL
ANNOTATION -- see README's "Known limitations" section.

--------------------------------------------------------------------------
WORKFLOW
--------------------------------------------------------------------------
1. Generate a template + the sampled frame images for a video:
     python3 tests/ground_truth_annotation.py footage/vtest.avi --every-n 10

   This writes:
     tests/ground_truth/vtest/frames/frame_000010.jpg, frame_000020.jpg, ...
     tests/ground_truth/vtest/annotations.json   (template, boxes empty)

2. A human opens each frame image and fills in "boxes" for that frame index
   in annotations.json: a list of [x1, y1, x2, y2] pixel rectangles, one per
   real person visible in that frame (empty list if no one is visible).
   "person_count" can be left as null -- the scorer derives it from len(boxes)
   when boxes are present, and only falls back to a cruder count-only score
   when a frame has person_count set but boxes is still empty (meaning "I
   counted them but didn't draw boxes" -- a faster, coarser annotation mode).

3. Run the scorer against the filled-in file:
     python3 tests/score_against_ground_truth.py tests/ground_truth/vtest/annotations.json

--------------------------------------------------------------------------
JSON SCHEMA  (tests/ground_truth/<name>/annotations.json)
--------------------------------------------------------------------------
{
  "video": "footage/vtest.avi",          # path relative to repo root
  "every_n": 10,                         # sampling stride used to pick frames
  "frames": {
    "10": {"person_count": null, "boxes": []},     # not yet annotated
    "20": {"person_count": 2,    "boxes": [[134, 88, 210, 310], [400, 100, 470, 300]]},
    "30": {"person_count": 0,    "boxes": []}      # confirmed empty frame
  }
}

Frame keys are the 1-indexed frame number within the video (matches
HumanDetector's natural frame count), matching how process_uploaded_video
counts frames. Boxes are [x1, y1, x2, y2] in the ORIGINAL video's pixel
coordinates (same coordinate system OpenCV reads the frame in -- the frame
images this script saves are unresized, so pixel coordinates read off them
in an image viewer line up directly).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2


def build_template(video_path: Path, every_n: int, out_dir: Path) -> Path:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frames = {}
    idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % every_n != 0:
            continue
        img_path = frames_dir / f"frame_{idx:06d}.jpg"
        cv2.imwrite(str(img_path), frame)
        frames[str(idx)] = {"person_count": None, "boxes": []}
        saved += 1
    cap.release()

    annotations = {
        "video": str(video_path),
        "every_n": every_n,
        "frames": frames,
    }
    out_path = out_dir / "annotations.json"
    out_path.write_text(json.dumps(annotations, indent=2))
    print(f"Saved {saved} sampled frame images to {frames_dir}/")
    print(f"Wrote annotation template to {out_path}")
    print(f"NOT labeled yet -- open each frame image and fill in \"boxes\" "
          f"(or at least \"person_count\") per frame, then run "
          f"tests/score_against_ground_truth.py against this file.")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("---")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path, help="Path to the source video to sample frames from")
    parser.add_argument("--every-n", type=int, default=10, help="Save every Nth frame for annotation (default: 10)")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: tests/ground_truth/<video stem>)")
    args = parser.parse_args()

    if not args.video.exists():
        print(f"Video not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    out_dir = args.out or (Path(__file__).parent / "ground_truth" / args.video.stem)
    build_template(args.video, args.every_n, out_dir)


if __name__ == "__main__":
    main()
