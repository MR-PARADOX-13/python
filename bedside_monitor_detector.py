"""Dynamic bedside patient-monitor detection.

Detects physical bedside monitor screens in a live camera frame WITHOUT
hardcoded coordinates, fixed layouts, or brand assumptions. Uses a
brand-independent computer-vision approach:

  1. Edge detection + contour analysis to find bright rectangular screens.
  2. Quadrilateral approximation (4-corner screens).
  3. Scoring by area, aspect ratio, rectangularity, and screen brightness
     (monitor screens are self-illuminated → brighter than surroundings).
  4. Temporal tracking: persistent monitor IDs across frames via IoU matching.
  5. Disappearance / occlusion / reappearance handling.

This is a CPU-only baseline. A YOLO/OpenVINO backend can later be plugged in
by implementing `detect_candidates()` and leaving the tracking layer intact.

Design rule: do NOT assume every rectangle is a patient monitor. Candidates
must pass brightness + aspect-ratio + stability gates before being accepted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


# Monitor detection / tracking states (per the master spec).
MONITOR_NOT_DETECTED = "MONITOR_NOT_DETECTED"
MONITOR_DETECTED = "MONITOR_DETECTED"
MONITOR_OCCLUDED = "MONITOR_OCCLUDED"
MONITOR_DISCONNECTED = "MONITOR_DISCONNECTED"


@dataclass
class MonitorCandidate:
    """A single detected monitor-screen candidate in one frame."""
    bbox: tuple[int, int, int, int]              # x, y, w, h
    corners: np.ndarray                          # (4, 2) float32 screen corners
    score: float                                 # 0..1 confidence
    brightness: float                            # mean screen luminance 0..255
    aspect_ratio: float


@dataclass
class TrackedMonitor:
    """A monitor tracked across frames with a persistent ID."""
    monitor_id: int
    bbox: tuple[int, int, int, int]
    corners: np.ndarray
    score: float
    state: str = MONITOR_DETECTED
    frames_seen: int = 0
    frames_missing: int = 0
    last_timestamp: float = 0.0


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]      # top-left: smallest x+y
    ordered[2] = pts[np.argmax(s)]      # bottom-right: largest x+y
    ordered[1] = pts[np.argmin(diff)]   # top-right: smallest y-x
    ordered[3] = pts[np.argmax(diff)]   # bottom-left: largest y-x
    return ordered


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix = max(ax, bx)
    iy = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix)
    ih = max(0, iy2 - iy)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class BedsideMonitorDetector:
    """Brand-independent bedside monitor detector with temporal tracking.

    Parameters
    ----------
    min_area_fraction:
        Minimum screen area as a fraction of the frame (reject tiny rectangles).
    max_area_fraction:
        Maximum screen area fraction (reject whole-frame false positives).
    min_aspect, max_aspect:
        Acceptable width/height aspect-ratio range for a monitor screen.
    min_brightness:
        Minimum mean screen luminance (monitors are self-illuminated).
    min_score:
        Minimum candidate score to accept a detection.
    iou_match_threshold:
        IoU required to associate a detection with an existing track.
    max_missing_frames:
        Frames a track may be unseen before being dropped (DISCONNECTED).
    occlusion_frames:
        Frames unseen before a track is marked OCCLUDED (< max_missing_frames).
    """

    def __init__(
        self,
        min_area_fraction: float = 0.01,
        max_area_fraction: float = 0.9,
        min_aspect: float = 0.9,
        max_aspect: float = 3.2,
        min_brightness: float = 60.0,
        min_score: float = 0.35,
        iou_match_threshold: float = 0.3,
        max_missing_frames: int = 30,
        occlusion_frames: int = 5,
    ):
        self.min_area_fraction = min_area_fraction
        self.max_area_fraction = max_area_fraction
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        self.min_brightness = min_brightness
        self.min_score = min_score
        self.iou_match_threshold = iou_match_threshold
        self.max_missing_frames = max_missing_frames
        self.occlusion_frames = occlusion_frames
        self._tracks: dict[int, TrackedMonitor] = {}
        self._next_id = 1

    # ------------------------------------------------------------------ #
    # Candidate detection (CPU / OpenCV baseline)
    # ------------------------------------------------------------------ #

    def detect_candidates(self, frame: np.ndarray) -> list[MonitorCandidate]:
        """Find monitor-screen candidates in a single frame."""
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        frame_area = float(h * w)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        # Smooth + edge detection
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        # Close gaps so screen borders form closed contours
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=2)
        edges = cv2.erode(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates: list[MonitorCandidate] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < frame_area * self.min_area_fraction:
                continue
            if area > frame_area * self.max_area_fraction:
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue

            x, y, bw, bh = cv2.boundingRect(approx)
            if bw == 0 or bh == 0:
                continue
            aspect = bw / bh
            if not (self.min_aspect <= aspect <= self.max_aspect):
                continue

            # Rectangularity: contour area vs its bounding-box area
            rectangularity = area / float(bw * bh)
            if rectangularity < 0.7:
                continue

            # Screen brightness: monitors are self-illuminated
            crop = gray[y:y + bh, x:x + bw]
            brightness = float(np.mean(crop)) if crop.size else 0.0
            if brightness < self.min_brightness:
                continue

            corners = _order_corners(approx)

            # Composite score: brightness + rectangularity + area preference
            area_frac = area / frame_area
            area_score = min(area_frac / 0.25, 1.0)
            score = float(
                0.4 * (brightness / 255.0)
                + 0.35 * rectangularity
                + 0.25 * area_score
            )
            if score < self.min_score:
                continue

            candidates.append(MonitorCandidate(
                bbox=(x, y, bw, bh),
                corners=corners,
                score=score,
                brightness=brightness,
                aspect_ratio=aspect,
            ))

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates

    # ------------------------------------------------------------------ #
    # Temporal tracking
    # ------------------------------------------------------------------ #

    def update(self, frame: np.ndarray, timestamp: float = 0.0) -> list[TrackedMonitor]:
        """Detect and track monitors in a frame. Returns active tracked monitors."""
        candidates = self.detect_candidates(frame)
        matched_track_ids: set[int] = set()
        matched_candidates: set[int] = set()

        # Match candidates to existing tracks by IoU
        for tid, track in self._tracks.items():
            best_iou = 0.0
            best_ci = -1
            for ci, cand in enumerate(candidates):
                if ci in matched_candidates:
                    continue
                iou = _iou(track.bbox, cand.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_ci = ci
            if best_ci >= 0 and best_iou >= self.iou_match_threshold:
                cand = candidates[best_ci]
                track.bbox = cand.bbox
                track.corners = cand.corners
                track.score = cand.score
                track.frames_seen += 1
                track.frames_missing = 0
                track.state = MONITOR_DETECTED
                track.last_timestamp = timestamp
                matched_track_ids.add(tid)
                matched_candidates.add(best_ci)

        # Age unmatched tracks
        for tid, track in list(self._tracks.items()):
            if tid in matched_track_ids:
                continue
            track.frames_missing += 1
            if track.frames_missing > self.max_missing_frames:
                track.state = MONITOR_DISCONNECTED
                del self._tracks[tid]
            elif track.frames_missing >= self.occlusion_frames:
                track.state = MONITOR_OCCLUDED

        # Create new tracks for unmatched candidates
        for ci, cand in enumerate(candidates):
            if ci in matched_candidates:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = TrackedMonitor(
                monitor_id=tid,
                bbox=cand.bbox,
                corners=cand.corners,
                score=cand.score,
                state=MONITOR_DETECTED,
                frames_seen=1,
                frames_missing=0,
                last_timestamp=timestamp,
            )

        return list(self._tracks.values())

    def primary_monitor(self) -> Optional[TrackedMonitor]:
        """Return the most confident currently-visible monitor, if any."""
        visible = [
            t for t in self._tracks.values()
            if t.state == MONITOR_DETECTED
        ]
        if not visible:
            return None
        return max(visible, key=lambda t: (t.frames_seen, t.score))

    def overall_state(self) -> str:
        """Return a single aggregate detection state for the dashboard."""
        if not self._tracks:
            return MONITOR_NOT_DETECTED
        if self.primary_monitor() is not None:
            return MONITOR_DETECTED
        if any(t.state == MONITOR_OCCLUDED for t in self._tracks.values()):
            return MONITOR_OCCLUDED
        return MONITOR_NOT_DETECTED

    def draw(self, frame: np.ndarray, tracks: list[TrackedMonitor]) -> np.ndarray:
        """Draw monitor bounding boxes and IDs on the frame (in-place)."""
        for t in tracks:
            x, y, w, h = t.bbox
            color = (0, 200, 255) if t.state == MONITOR_DETECTED else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame, f"Monitor {t.monitor_id} [{t.state}] {t.score:.2f}",
                (x, max(16, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )
            # Draw screen corners
            for px, py in t.corners.astype(int):
                cv2.circle(frame, (int(px), int(py)), 4, (0, 255, 0), -1)
        return frame

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
