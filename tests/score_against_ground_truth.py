"""
Scores HumanDetector's REAL detections against a human-labeled ground-truth
file (see ground_truth_annotation.py for how to create one) and reports
precision, recall, and F1 -- the genuine metrics, computed from actual
labeled frames, not a false-alarm-rate proxy and not an invented number.

Matching: for frames with real bounding boxes annotated, each detection is
greedily matched to the ground-truth box with the highest IoU, counted as a
true positive if that IoU clears IOU_MATCH_THRESHOLD. Unmatched detections
are false positives; unmatched ground-truth boxes are false negatives.

For frames annotated with only a person_count (no boxes drawn -- the faster,
coarser annotation mode), there's no spatial information to do IoU matching,
so that frame falls back to a count-only comparison: TP = min(detected,
truth), FP = max(0, detected - truth), FN = max(0, truth - detected). This
is explicitly a cruder signal (a detector that finds the right NUMBER of
people in the wrong places would score perfectly under count-only scoring)
and the report says so per-frame-mode so results aren't silently blended
without the caveat.

Honesty note: this script refuses to print precision/recall/F1 for a file
with zero annotated frames (person_count still null AND boxes still empty
for every frame) -- it reports that explicitly instead of a fabricated or
silently-skipped metric. See README's "Known limitations" section for the
project's current annotation status.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.human_detection import HumanDetector

IOU_MATCH_THRESHOLD = 0.3


def iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_boxes(detected_boxes: list, truth_boxes: list) -> tuple[int, int, int]:
    """Greedy IoU matching. Returns (tp, fp, fn)."""
    unmatched_truth = list(range(len(truth_boxes)))
    tp = 0
    for db in detected_boxes:
        best_j, best_iou = None, 0.0
        for j in unmatched_truth:
            score = iou(db, truth_boxes[j])
            if score > best_iou:
                best_iou, best_j = score, j
        if best_j is not None and best_iou >= IOU_MATCH_THRESHOLD:
            tp += 1
            unmatched_truth.remove(best_j)
    fp = len(detected_boxes) - tp
    fn = len(unmatched_truth)
    return tp, fp, fn


def score(annotations_path: Path) -> None:
    data = json.loads(annotations_path.read_text())
    video_path = Path(data["video"])
    frames_gt = data["frames"]

    annotated_frames = {
        int(k): v for k, v in frames_gt.items()
        if v.get("boxes") or v.get("person_count") is not None
    }
    if not annotated_frames:
        print(f"No annotated frames in {annotations_path} -- every frame still has "
              f"person_count=null and boxes=[]. Label at least a few frames "
              f"(see ground_truth_annotation.py's docstring) before scoring. "
              f"Refusing to print a precision/recall/F1 figure with zero ground truth.")
        return

    if not video_path.exists():
        print(f"Video referenced by {annotations_path} not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    detector = HumanDetector()
    cap = cv2.VideoCapture(str(video_path))

    bbox_tp = bbox_fp = bbox_fn = 0
    count_tp = count_fp = count_fn = 0
    n_bbox_frames = n_count_frames = 0
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx not in annotated_frames:
            continue

        gt = annotated_frames[frame_idx]
        detections = detector.detect_and_track(frame, source_token="gt-scoring")
        detected_boxes = [d.bbox for d in detections]

        if gt.get("boxes"):
            tp, fp, fn = match_boxes(detected_boxes, gt["boxes"])
            bbox_tp += tp
            bbox_fp += fp
            bbox_fn += fn
            n_bbox_frames += 1
        elif gt.get("person_count") is not None:
            truth_n = gt["person_count"]
            detected_n = len(detected_boxes)
            count_tp += min(detected_n, truth_n)
            count_fp += max(0, detected_n - truth_n)
            count_fn += max(0, truth_n - detected_n)
            n_count_frames += 1

    cap.release()

    def prf(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and (precision + recall) > 0 else None)
        return precision, recall, f1

    print(f"Scored {len(annotated_frames)} annotated frame(s) from {video_path} "
          f"against {annotations_path}\n")

    if n_bbox_frames:
        p, r, f1 = prf(bbox_tp, bbox_fp, bbox_fn)
        print(f"Bounding-box IoU matching ({n_bbox_frames} frames, IoU>={IOU_MATCH_THRESHOLD}):")
        print(f"  TP={bbox_tp} FP={bbox_fp} FN={bbox_fn}")
        print(f"  precision={p:.3f}  recall={r:.3f}  F1={f1:.3f}" if p is not None
              else "  (no detections or ground-truth boxes to compute precision/recall)")
    if n_count_frames:
        p, r, f1 = prf(count_tp, count_fp, count_fn)
        print(f"\nCount-only matching ({n_count_frames} frames -- COARSE: no spatial check, "
              f"a detector finding the right count in the wrong place scores perfectly here):")
        print(f"  TP={count_tp} FP={count_fp} FN={count_fn}")
        print(f"  precision={p:.3f}  recall={r:.3f}  F1={f1:.3f}" if p is not None
              else "  (no detections or ground truth to compute precision/recall)")
    if not n_bbox_frames and not n_count_frames:
        print("No frame had usable ground truth after filtering -- nothing scored.")


def _self_test():
    """
    Smoke-tests match_boxes()/iou() against trivial synthetic cases -- NOT a
    claim about real detector accuracy, just confirms the matching logic
    itself isn't broken (e.g. doesn't double-count, handles 0 overlap).
    Run: python3 tests/score_against_ground_truth.py --self-test
    """
    # Perfect match.
    tp, fp, fn = match_boxes([[0, 0, 10, 10]], [[0, 0, 10, 10]])
    assert (tp, fp, fn) == (1, 0, 0), (tp, fp, fn)

    # No overlap at all -> one FP, one FN, not a match.
    tp, fp, fn = match_boxes([[0, 0, 10, 10]], [[100, 100, 110, 110]])
    assert (tp, fp, fn) == (0, 1, 1), (tp, fp, fn)

    # Extra detection with nothing to match -> pure FP.
    tp, fp, fn = match_boxes([[0, 0, 10, 10], [200, 200, 210, 210]], [[0, 0, 10, 10]])
    assert (tp, fp, fn) == (1, 1, 0), (tp, fp, fn)

    # Missed person -> pure FN.
    tp, fp, fn = match_boxes([], [[0, 0, 10, 10]])
    assert (tp, fp, fn) == (0, 0, 1), (tp, fp, fn)

    # Partial overlap below threshold should NOT count as a match.
    tp, fp, fn = match_boxes([[0, 0, 10, 10]], [[9, 9, 19, 19]])  # tiny corner overlap
    assert (tp, fp, fn) == (0, 1, 1), (tp, fp, fn)

    print("PASS: match_boxes()/iou() self-test (synthetic cases only -- "
          "not a measurement of real detector accuracy).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, nargs="?", help="Path to a filled-in annotations.json")
    parser.add_argument("--self-test", action="store_true", help="Run the matching-logic smoke test instead of scoring a real file")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
    elif args.annotations:
        score(args.annotations)
    else:
        parser.print_help()
