"""
Multi-zone surveillance bookkeeping.

A "zone" here is an operator-defined label assigned to a video source
(an uploaded file or a live stream). If only one camera/video source is
connected, only one zone can genuinely be "live" at a time -- this module
tracks and reports that honestly rather than implying three simultaneous
live cameras when there is one.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import config


@dataclass
class Zone:
    id: str
    name: str
    source_type: str | None = None   # "upload" | "webcam" | None
    source_label: str | None = None  # filename or device label
    status: str = "idle"             # idle | active | finished | error
    last_updated: float = field(default_factory=time.time)
    roi_polygon: list[tuple[int, int]] | None = None  # optional region of interest


class ZoneManager:
    def __init__(self):
        self.zones: dict[str, Zone] = {
            name: Zone(id=name, name=name) for name in config.DEFAULT_ZONES
        }
        self.active_zone_id: str | None = None

    def list_zones(self) -> list[Zone]:
        return list(self.zones.values())

    def assign_source(self, zone_id: str, source_type: str, source_label: str) -> Zone:
        if zone_id not in self.zones:
            self.zones[zone_id] = Zone(id=zone_id, name=zone_id)
        zone = self.zones[zone_id]
        zone.source_type = source_type
        zone.source_label = source_label
        zone.status = "active"
        zone.last_updated = time.time()
        self.active_zone_id = zone_id
        return zone

    def set_status(self, zone_id: str, status: str) -> None:
        if zone_id in self.zones:
            self.zones[zone_id].status = status
            self.zones[zone_id].last_updated = time.time()

    def set_roi(self, zone_id: str, polygon: list[tuple[int, int]]) -> None:
        if zone_id in self.zones:
            self.zones[zone_id].roi_polygon = polygon

    def switch_active(self, zone_id: str) -> Zone | None:
        if zone_id in self.zones:
            self.active_zone_id = zone_id
            return self.zones[zone_id]
        return None

    def live_camera_count(self) -> int:
        """How many zones are genuinely fed by a live (not uploaded) source right now."""
        return sum(1 for z in self.zones.values() if z.status == "active" and z.source_type == "webcam")
