"""
Analysis report generation from actual processed-run data (no invented stats).
"""
from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import config


@dataclass
class RunReport:
    video_name: str
    duration_s: float
    frames_processed: int
    fps_achieved: float
    person_detection_events: int
    movement_events: int
    category_counts: dict
    alert_counts_by_level: dict
    track_summaries: list[dict]  # per track_id: first_seen, last_seen, total frames, avg confidence
    input_type_counts: dict = field(default_factory=dict)  # detected_type -> number of classified samples
    generated_at: float = field(default_factory=time.time)

    def to_csv(self, path: Path) -> Path:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["field", "value"])
            writer.writerow(["video_name", self.video_name])
            writer.writerow(["duration_s", self.duration_s])
            writer.writerow(["frames_processed", self.frames_processed])
            writer.writerow(["fps_achieved", self.fps_achieved])
            writer.writerow(["person_detection_events", self.person_detection_events])
            writer.writerow(["movement_events", self.movement_events])
            writer.writerow([])
            writer.writerow(["category", "count"])
            for k, v in self.category_counts.items():
                writer.writerow([k, v])
            writer.writerow([])
            writer.writerow(["alert_level", "count"])
            for k, v in self.alert_counts_by_level.items():
                writer.writerow([k, v])
            writer.writerow([])
            writer.writerow(["detected_input_type", "classified_sample_count"])
            for k, v in self.input_type_counts.items():
                writer.writerow([k, v])
            writer.writerow([])
            writer.writerow(["track_id", "first_seen_s", "last_seen_s", "frames_seen", "avg_confidence"])
            for t in self.track_summaries:
                writer.writerow([t["track_id"], t["first_seen_s"], t["last_seen_s"], t["frames_seen"], t["avg_confidence"]])
        return path


class ReportBuilder:
    """Accumulates per-frame results during a processing run, then emits a RunReport."""

    def __init__(self, video_name: str):
        self.video_name = video_name
        self.start_time = time.time()
        self.frames_processed = 0
        self.category_counts: dict[str, int] = {}
        self.alert_counts_by_level: dict[str, int] = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
        self._track_frames: dict[int, dict] = {}
        self.person_detection_events = 0
        self.movement_events = 0
        self.input_type_counts: dict[str, int] = {}

    def record_frame(self, analysis, alerts: list[dict], input_classification: Optional[dict] = None) -> None:
        """alerts: list of plain dicts as produced by ZonePipeline.process_frame
        (each has a "level" key with value "LOW"/"MEDIUM"/"HIGH"), not Alert objects.
        input_classification: the dict ZonePipeline.process_frame attaches to
        PipelineResult.input_classification. Its detected_type is the
        majority-vote SMOOTHED label (see InputClassifier.smoothed_type()),
        carried forward between actual classification samples -- so this
        counts frames by their current smoothed input type, i.e. a
        time-weighted distribution, not a count of raw classification calls."""
        self.frames_processed += 1
        if input_classification and input_classification.get("detected_type"):
            dt = input_classification["detected_type"]
            self.input_type_counts[dt] = self.input_type_counts.get(dt, 0) + 1
        cat = analysis.category.value
        self.category_counts[cat] = self.category_counts.get(cat, 0) + 1

        if analysis.person_count > 0:
            self.person_detection_events += 1

        for p in analysis.per_person:
            if p.get("status") == "moving":
                self.movement_events += 1
            tid = p.get("track_id")
            if tid is None:
                continue
            rec = self._track_frames.setdefault(tid, {
                "first_seen_s": time.time() - self.start_time,
                "last_seen_s": 0.0,
                "frames_seen": 0,
                "conf_sum": 0.0,
            })
            rec["last_seen_s"] = time.time() - self.start_time
            rec["frames_seen"] += 1
            rec["conf_sum"] += p.get("confidence", 0.0)

        for a in alerts:
            level = a["level"]
            self.alert_counts_by_level[level] = self.alert_counts_by_level.get(level, 0) + 1

    def build(self) -> RunReport:
        duration = time.time() - self.start_time
        fps = self.frames_processed / duration if duration > 0 else 0.0
        track_summaries = [
            {
                "track_id": tid,
                "first_seen_s": round(rec["first_seen_s"], 2),
                "last_seen_s": round(rec["last_seen_s"], 2),
                "frames_seen": rec["frames_seen"],
                "avg_confidence": round(rec["conf_sum"] / rec["frames_seen"], 3) if rec["frames_seen"] else 0.0,
            }
            for tid, rec in self._track_frames.items()
        ]
        return RunReport(
            video_name=self.video_name,
            duration_s=round(duration, 2),
            frames_processed=self.frames_processed,
            fps_achieved=round(fps, 2),
            person_detection_events=self.person_detection_events,
            movement_events=self.movement_events,
            category_counts=self.category_counts,
            alert_counts_by_level=self.alert_counts_by_level,
            track_summaries=track_summaries,
            input_type_counts=self.input_type_counts,
        )
