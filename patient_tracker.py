"""Patient tracking with a presence state machine.

States:
  PATIENT_PRESENT          - patient detected in bed region
  PATIENT_TEMPORARILY_OCCLUDED - patient was present, briefly lost
  PATIENT_ABSENT           - patient not in bed region
  NO_CAMERA_SIGNAL         - camera disconnected or no frames
  DETECTION_UNCERTAIN      - conflicting/weak detections

Tracking uses centroid matching across frames. Anonymous track IDs only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config import AppConfig

PATIENT_PRESENT = "PATIENT_PRESENT"
PATIENT_TEMPORARILY_OCCLUDED = "PATIENT_TEMPORARILY_OCCLUDED"
PATIENT_ABSENT = "PATIENT_ABSENT"
NO_CAMERA_SIGNAL = "NO_CAMERA_SIGNAL"
DETECTION_UNCERTAIN = "DETECTION_UNCERTAIN"

ALL_STATES = {
    PATIENT_PRESENT,
    PATIENT_TEMPORARILY_OCCLUDED,
    PATIENT_ABSENT,
    NO_CAMERA_SIGNAL,
    DETECTION_UNCERTAIN,
}

OCCLUSION_FRAMES = 10  # frames before declaring temporary occlusion
ABSENT_FRAMES = 30     # frames before declaring patient absent


@dataclass
class TrackedPerson:
    track_id: int
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    age: int = 0
    missing_since: int = 0


class PatientTracker:
    """Tracks detected people and maintains patient presence state."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._tracks: dict[int, TrackedPerson] = {}
        self._next_id = 1
        self._state = NO_CAMERA_SIGNAL
        self._frames_in_state = 0
        self._last_seen_frame = 0
        self._frame_count = 0

    def update(
        self,
        detections: list[dict],
        camera_ok: bool,
        bed_region: Optional[tuple[int, int, int, int]] = None,
    ) -> dict:
        """Update tracker with new detections. Returns status dict."""
        self._frame_count += 1

        if not camera_ok:
            self._state = NO_CAMERA_SIGNAL
            self._frames_in_state += 1
            return self._status()

        if not detections:
            # No human detected at all
            self._age_tracks()
            self._resolve_state(bed_region)
            return self._status()

        # Match detections to existing tracks by centroid proximity
        matched_track_ids: set[int] = set()
        for det in detections:
            det_center = det["center"]
            best_track_id: Optional[int] = None
            best_dist = float("inf")
            for tid, track in self._tracks.items():
                if tid in matched_track_ids:
                    continue
                dx = det_center[0] - track.center[0]
                dy = det_center[1] - track.center[1]
                dist = (dx * dx + dy * dy) ** 0.5
                if dist < best_dist and dist < 100:  # max association distance
                    best_dist = dist
                    best_track_id = tid

            if best_track_id is not None:
                track = self._tracks[best_track_id]
                track.bbox = det["bbox"]
                track.center = det["center"]
                track.age += 1
                track.missing_since = 0
                matched_track_ids.add(best_track_id)
            else:
                # New track
                new_id = self._next_id
                self._tracks[new_id] = TrackedPerson(
                    track_id=new_id,
                    bbox=det["bbox"],
                    center=det["center"],
                )
                self._next_id += 1
                matched_track_ids.add(new_id)

        # Age unmatched tracks
        for tid, track in self._tracks.items():
            if tid not in matched_track_ids:
                track.missing_since += 1

        # Remove old lost tracks
        lost = [tid for tid, t in self._tracks.items() if t.missing_since > ABSENT_FRAMES]
        for tid in lost:
            del self._tracks[tid]

        self._resolve_state(bed_region)
        return self._status()

    def _age_tracks(self) -> None:
        for track in self._tracks.values():
            track.missing_since += 1

    def _resolve_state(self, bed_region: Optional[tuple[int, int, int, int]]) -> None:
        active_tracks = [t for t in self._tracks.values() if t.missing_since == 0]

        if not active_tracks:
            # No currently visible person
            if self._last_seen_frame > 0 and (
                self._frame_count - self._last_seen_frame <= OCCLUSION_FRAMES
            ):
                self._state = PATIENT_TEMPORARILY_OCCLUDED
            else:
                self._state = PATIENT_ABSENT
            self._frames_in_state += 1
            return

        # At least one person visible — check if any is in bed region
        patient_in_bed = False
        for track in active_tracks:
            if bed_region is not None and self._in_bed_region(track, bed_region):
                patient_in_bed = True
                break

        if patient_in_bed:
            if self._state != PATIENT_PRESENT:
                self._state = PATIENT_PRESENT
                self._frames_in_state = 0
            else:
                self._frames_in_state += 1
            self._last_seen_frame = self._frame_count
        else:
            # Person visible but not in bed region — could be nurse/visitor
            self._state = DETECTION_UNCERTAIN
            self._frames_in_state += 1

    def _in_bed_region(
        self, track: TrackedPerson, bed_region: tuple[int, int, int, int]
    ) -> bool:
        bx, by, bw, bh = bed_region
        cx, cy = track.center
        return bx <= cx <= bx + bw and by <= cy <= by + bh

    def _status(self) -> dict:
        return {
            "state": self._state,
            "frames_in_state": self._frames_in_state,
            "track_count": len(self._tracks),
            "active_tracks": [
                {"track_id": t.track_id, "bbox": t.bbox, "center": t.center}
                for t in self._tracks.values()
            ],
            "frame_count": self._frame_count,
        }

    def state(self) -> str:
        return self._state
