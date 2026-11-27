"""
Explainable threat-level alert engine.

Every Alert is generated from the actual FrameAnalysis/Detection objects
produced upstream (never a random score). Scoring weights live in config.py
so the operator can see and change them; the resulting score is explicitly
NOT presented as a calibrated real-world threat probability.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum

import config
from modules.movement_analysis import FrameAnalysis, MovementCategory

_alert_id_counter = itertools.count(1)


class ThreatLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class AlertState(str, Enum):
    NEW = "new"
    CONFIRMED = "confirmed"
    DISMISSED = "dismissed"
    REVIEW = "review"


@dataclass
class Alert:
    id: int
    timestamp: float
    zone_id: str
    track_id: int | None
    confidence: float
    direction: str
    duration_s: float
    reason: str
    category: str
    score: int
    level: ThreatLevel
    state: AlertState = AlertState.NEW


class ThreatEngine:
    def __init__(self):
        self.alerts: dict[int, Alert] = {}
        self._sustained_counts: dict[int, int] = {}  # track_id -> consecutive moving frames

    def _score_frame(self, analysis: FrameAnalysis) -> list[tuple[dict, int, int]]:
        """
        Returns (per_person_info, score, sustained_raw_frames) triples for every
        person worth alerting on. sustained_raw_frames is the UNCAPPED consecutive
        moving-frame count for that track, used by evaluate() to gate HIGH alerts
        behind real sustained observation (see ALERT_REVIEW_CRITERIA_FRAMES).
        """
        scored = []
        multiple_people = analysis.person_count > 1

        for p in analysis.per_person:
            if p.get("status") not in ("moving", "stationary"):
                continue

            score = config.THREAT_WEIGHTS["human_confirmed"]

            if p.get("confidence", 0) > 0.7:
                score += config.THREAT_WEIGHTS["high_confidence_detection"]

            if multiple_people:
                score += config.THREAT_WEIGHTS["multiple_people"]

            tid = p.get("track_id")
            sustained_raw = 0
            if p.get("status") == "moving" and tid is not None:
                self._sustained_counts[tid] = self._sustained_counts.get(tid, 0) + 1
                sustained_raw = self._sustained_counts[tid]
                sustained = min(sustained_raw, config.THREAT_SUSTAINED_FRAMES_CAP)
                score += sustained * config.THREAT_WEIGHTS["sustained_movement_frames"]
            elif tid is not None:
                self._sustained_counts[tid] = 0

            scored.append((p, score, sustained_raw))

        return scored

    def evaluate(self, analysis: FrameAnalysis, zone_id: str) -> list[Alert]:
        """
        Run on every processed frame. Only emits an Alert object when there is
        an actual person observation to attach it to (background-only motion
        is logged by the caller as an event, not promoted to a threat alert).
        """
        new_alerts: list[Alert] = []
        if analysis.category not in (MovementCategory.HUMAN_MOVEMENT, MovementCategory.HUMAN_STATIONARY):
            return new_alerts

        for person, score, sustained_raw in self._score_frame(analysis):
            # ALERT_REVIEW_CRITERIA_FRAMES was declared in config but never
            # actually wired to anything -- found by measurement: HIGH was
            # firing within ~2-3 frames of any person being tracked, because
            # the only thing gating HIGH was the additive score, and the
            # sustained-movement term reaches the HIGH threshold almost
            # immediately on its own. That made HIGH meaningless (nearly
            # every person in frame reached it within a few frames,
            # regardless of actual loitering/sustained behavior) and would
            # flood an operator with HIGH alerts for ordinary foot traffic.
            # Fix: HIGH now additionally requires real sustained observation
            # (uncapped consecutive moving-frame count >= the configured
            # threshold), matching what the config comment always implied.
            high_eligible = sustained_raw >= config.ALERT_REVIEW_CRITERIA_FRAMES
            if score >= config.THREAT_HIGH_SCORE and high_eligible:
                level = ThreatLevel.HIGH
            elif score >= config.THREAT_MEDIUM_SCORE:
                level = ThreatLevel.MEDIUM
            else:
                level = ThreatLevel.LOW

            alert = Alert(
                id=next(_alert_id_counter),
                timestamp=time.time(),
                zone_id=zone_id,
                track_id=person.get("track_id"),
                confidence=person.get("confidence", 0.0),
                direction=person.get("direction", "unknown"),
                duration_s=person.get("duration_s", 0.0),
                reason=analysis.reason,
                category=analysis.category.value,
                score=score,
                level=level,
            )
            self.alerts[alert.id] = alert
            new_alerts.append(alert)

        return new_alerts

    def raise_manual_alert(self, zone_id: str, reason: str, level: ThreatLevel = ThreatLevel.HIGH,
                            track_id: int | None = None, confidence: float = 1.0) -> Alert:
        """
        For alerts NOT derived from the per-frame detection/movement pipeline --
        currently used for danger hand-signals recognized by GestureRecognizer
        (see modules/gesture_recognition.py). Kept separate from evaluate() so
        a manual/operator-triggered alert is never confused with -- or silently
        mixed into -- the statistics evaluate() produces from real detections.
        """
        alert = Alert(
            id=next(_alert_id_counter),
            timestamp=time.time(),
            zone_id=zone_id,
            track_id=track_id,
            confidence=confidence,
            direction="unknown",
            duration_s=0.0,
            reason=reason,
            category="manual_gesture_signal",
            score=0,
            level=level,
        )
        self.alerts[alert.id] = alert
        return alert

    def confirm(self, alert_id: int) -> bool:
        if alert_id in self.alerts:
            self.alerts[alert_id].state = AlertState.CONFIRMED
            return True
        return False

    def dismiss(self, alert_id: int) -> bool:
        if alert_id in self.alerts:
            self.alerts[alert_id].state = AlertState.DISMISSED
            return True
        return False

    def mark_review(self, alert_id: int) -> bool:
        if alert_id in self.alerts:
            self.alerts[alert_id].state = AlertState.REVIEW
            return True
        return False

    def history(self, zone_id: str | None = None) -> list[Alert]:
        vals = list(self.alerts.values())
        if zone_id:
            vals = [a for a in vals if a.zone_id == zone_id]
        return sorted(vals, key=lambda a: a.timestamp, reverse=True)
