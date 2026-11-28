"""
Shared video processing pipeline used by BOTH the upload path and the live
webcam path (same HumanDetector + MovementAnalyzer + ThreatEngine instances
per zone) so there are not two divergent implementations.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config
from modules.human_detection import HumanDetector
from modules.movement_analysis import MovementAnalyzer
from modules.threat_assessment import ThreatEngine
from modules.report_generator import ReportBuilder, RunReport
from modules.blind_spot import BlindSpotAnalyzer
from modules.input_classifier import InputClassifier, OperatorInputMode, resolve_pipeline


COLORS = {
    "moving": (0, 220, 120),       # green-cyan
    "stationary": (0, 180, 220),   # cyan
    "untracked": (0, 140, 255),
}


@dataclass
class PipelineResult:
    frame_index: int
    timestamp: float
    category: str
    reason: str
    person_count: int
    per_person: list[dict]
    alerts: list[dict]
    annotated_frame: Optional[np.ndarray] = None
    blind_spot_transition: Optional[dict] = None
    input_classification: Optional[dict] = None


class ZonePipeline:
    """
    One of these per zone/source -- with its OWN HumanDetector instance (own
    YOLO model object + its own tracker state), own MovementAnalyzer and own
    ThreatEngine, so multiple zones can never cross-contaminate track IDs or
    alert counts.

    Earlier version shared one HumanDetector across all zones, keyed by a
    per-pipeline source_token passed into detect_and_track(). That was a real
    bug: HumanDetector.reset_tracker() wipes its whole track-history dict the
    moment the incoming source_token differs from the last call's -- so with
    one shared detector, zone A and zone B calling detect_and_track() in
    alternation would wipe each other's tracking history on *every* frame.
    Giving each zone its own HumanDetector removes the failure mode entirely
    (at the cost of one extra small YOLOv8n instance per zone, which is cheap).
    """

    def __init__(self, zone_id: str, detector: Optional[HumanDetector] = None):
        self.zone_id = zone_id
        self.detector = detector or HumanDetector()
        self.movement_analyzer = MovementAnalyzer()
        self.threat_engine = ThreatEngine()
        self.blind_spot_analyzer = BlindSpotAnalyzer()
        self.input_classifier = InputClassifier()
        self.operator_input_mode = OperatorInputMode.AUTO
        self.frame_index = 0
        self.source_token = f"{zone_id}:{uuid.uuid4().hex[:8]}"

    def set_input_mode(self, mode: Optional[str]) -> None:
        """Operator override for what this feed actually is (see
        modules/input_classifier.py). Safe to call every frame -- it's just a
        string comparison, not a pipeline rebuild."""
        self.operator_input_mode = OperatorInputMode.from_str(mode)

    def process_frame(self, frame: np.ndarray, draw: bool = True, show_blind_spots: bool = False) -> tuple[PipelineResult, object]:
        if self.frame_index % config.INPUT_CLASSIFIER_SAMPLE_EVERY_N_FRAMES == 0:
            self.input_classifier.classify(frame)
        detected_type = self.input_classifier.smoothed_type()
        pipeline_info = resolve_pipeline(self.operator_input_mode, detected_type)
        last_classification = self.input_classifier.last_result

        detections = self.detector.detect_and_track(frame, source_token=self.source_token)
        analysis = self.movement_analyzer.analyze_frame(frame, detections, self.detector)
        alerts = self.threat_engine.evaluate(analysis, self.zone_id)
        self.blind_spot_analyzer.update(frame, detections)
        blind_spot_transition = self.blind_spot_analyzer.check_coverage_alert(config.BLIND_SPOT_ALERT_THRESHOLD)

        input_classification = {
            "selected_mode": self.operator_input_mode.value,
            "detected_type": detected_type.value if detected_type else None,
            "detected_confidence": last_classification.confidence if last_classification else None,
            "pipeline": pipeline_info["pipeline"],
            "pipeline_supported": pipeline_info["supported"],
            "message": pipeline_info["message"],
            "detail": pipeline_info["detail"],
        }

        annotated = frame
        if draw:
            annotated = frame.copy()
            det_by_track = {d.track_id: d for d in detections}
            for p in analysis.per_person:
                tid = p.get("track_id")
                det = det_by_track.get(tid)
                if det is None:
                    continue
                x1, y1, x2, y2 = det.bbox
                color = COLORS.get(p.get("status", "untracked"), COLORS["untracked"])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = f"ID {tid} {det.confidence:.2f} {p.get('status','?')}"
                if p.get("direction"):
                    label += f" {p['direction']}"
                cv2.putText(annotated, label, (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            cv2.putText(annotated, f"[{self.zone_id}] {analysis.category.value}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            if show_blind_spots:
                annotated = self.blind_spot_analyzer.draw_overlay(annotated)
            if not pipeline_info["supported"]:
                # Burned into the annotated/recorded output too, not just the
                # JSON -- a saved clip or screenshot must carry the same
                # "don't trust this" caveat as the live UI, per the project
                # brief's rule against silently presenting an unsupported
                # pipeline's output as reliable.
                h, w = annotated.shape[:2]
                cv2.rectangle(annotated, (0, h - 28), (w, h), (0, 0, 180), -1)
                cv2.putText(annotated, pipeline_info["message"], (8, h - 9),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            elif detected_type is not None:
                cv2.putText(annotated, f"input: {detected_type.value}", (10, 44),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

        self.frame_index += 1
        return PipelineResult(
            frame_index=self.frame_index,
            timestamp=time.time(),
            category=analysis.category.value,
            reason=analysis.reason,
            person_count=analysis.person_count,
            per_person=analysis.per_person,
            alerts=[{
                "id": a.id, "level": a.level.value, "track_id": a.track_id,
                "confidence": a.confidence, "direction": a.direction,
                "reason": a.reason, "score": a.score, "state": a.state.value,
            } for a in alerts],
            annotated_frame=annotated,
            blind_spot_transition=blind_spot_transition,
            input_classification=input_classification,
        ), analysis


def process_uploaded_video(video_path: Path, pipeline: ZonePipeline, output_path: Path,
                            every_n: int = config.PROCESS_EVERY_N_FRAMES, max_frames: Optional[int] = None):
    """
    Generator: processes a real uploaded video frame-by-frame through the
    SAME pipeline used for live frames, writes an annotated copy, and yields
    progress dicts. The caller is responsible for building the final
    RunReport from a ReportBuilder it feeds alongside this generator.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                break
            if every_n > 1 and frame_idx % every_n != 0:
                continue

            result, analysis = pipeline.process_frame(frame, draw=True)
            writer.write(result.annotated_frame)

            yield {
                "frame_idx": frame_idx,
                "total_frames": total_frames,
                "result": result,
                "analysis": analysis,
            }
    finally:
        cap.release()
        writer.release()
