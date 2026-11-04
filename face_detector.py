"""Face detection and anonymous tracking using MediaPipe Face Landmarker.

Detects faces in each frame, returns bounding boxes and landmark-based
forehead/cheek regions. Track IDs are anonymous (no facial recognition).
Handles multiple faces, occlusion, and reappearance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import AppConfig


# Approximate MediaPipe face landmark indices for skin ROI regions.
FOREHEAD_INDICES = [10, 67, 69, 104, 108, 297, 299, 332, 337]
LEFT_CHEEK_INDICES = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148]
RIGHT_CHEEK_INDICES = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377]


@dataclass
class FaceRegion:
    """A detected face with skin-region sub-boxes."""
    track_id: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    confidence: float
    center: tuple[int, int]
    forehead: Optional[tuple[int, int, int, int]] = None
    left_cheek: Optional[tuple[int, int, int, int]] = None
    right_cheek: Optional[tuple[int, int, int, int]] = None


@dataclass
class FaceDetectionResult:
    """Result of face detection on a single frame."""
    faces: list[FaceRegion] = field(default_factory=list)
    timestamp: float = 0.0


class FaceDetector:
    """MediaPipe-based face detector with anonymous tracking.

    Parameters
    ----------
    config:
        Application configuration.
    model_path:
        Path to the MediaPipe face_landmarker.task model bundle.
    max_faces:
        Maximum number of faces to track simultaneously.
    min_detection_confidence:
        Minimum confidence for face detection.
    """

    def __init__(
        self,
        config: AppConfig,
        model_path: str = "models/face_landmarker.task",
        max_faces: int = 5,
        min_detection_confidence: float = 0.4,
    ):
        self.config = config
        self.model_path = model_path
        self.max_faces = max_faces
        self.min_detection_confidence = min_detection_confidence
        self._landmarker: Optional[vision.FaceLandmarker] = None
        self._next_track_id = 1
        self._tracks: dict[int, FaceRegion] = {}
        self._initialized = False

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        try:
            options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=self.model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=self.max_faces,
                min_face_detection_confidence=self.min_detection_confidence,
                min_face_presence_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_detection_confidence,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception:
            self._landmarker = None
        self._initialized = True

    def is_available(self) -> bool:
        """Return True if the face landmarker model loaded successfully."""
        self._ensure_initialized()
        return self._landmarker is not None

    def _box_from_indices(
        self,
        landmarks: list,
        indices: list[int],
        width: int,
        height: int,
        margin: float = 0.15,
    ) -> Optional[tuple[int, int, int, int]]:
        """Compute a conservative bounding box from landmark indices."""
        pts = [
            landmarks[i]
            for i in indices
            if i < len(landmarks)
        ]
        if not pts:
            return None
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        x1 = max(0, int(min(xs) * width))
        x2 = min(width, int(max(xs) * width))
        y1 = max(0, int(min(ys) * height))
        y2 = min(height, int(max(ys) * height))
        if x2 <= x1 or y2 <= y1:
            return None
        # Shrink by margin to avoid edge contamination
        mw = int((x2 - x1) * margin)
        mh = int((y2 - y1) * margin)
        xa = x1 + mw
        xb = x2 - mw
        ya = y1 + mh
        yb = y2 - mh
        if xb <= xa or yb <= ya:
            return None
        return (xa, ya, xb - xa, yb - ya)

    def _face_bbox(
        self,
        landmarks: list,
        width: int,
        height: int,
    ) -> Optional[tuple[int, int, int, int]]:
        xs = [p.x for p in landmarks]
        ys = [p.y for p in landmarks]
        x1 = max(0, int(min(xs) * width))
        x2 = min(width, int(max(xs) * width))
        y1 = max(0, int(min(ys) * height))
        y2 = min(height, int(max(ys) * height))
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2 - x1, y2 - y1)

    def _match_track(
        self,
        center: tuple[int, int],
        matched: set[int],
    ) -> Optional[int]:
        """Match a detection center to an existing track by proximity."""
        best_id: Optional[int] = None
        best_dist = float("inf")
        for tid, track in self._tracks.items():
            if tid in matched:
                continue
            dx = center[0] - track.center[0]
            dy = center[1] - track.center[1]
            dist = (dx * dx + dy * dy) ** 0.5
            if dist < best_dist and dist < 120:
                best_dist = dist
                best_id = tid
        return best_id

    def detect(self, frame: "cv2.Mat", timestamp_ms: int) -> FaceDetectionResult:
        """Detect faces in a frame.

        Parameters
        ----------
        frame:
            BGR image from the camera.
        timestamp_ms:
            Monotonic timestamp in milliseconds (required by MediaPipe VIDEO mode).

        Returns
        -------
        FaceDetectionResult with detected faces and their skin regions.
        """
        result = FaceDetectionResult(timestamp=timestamp_ms / 1000.0)
        self._ensure_initialized()
        if self._landmarker is None or frame is None:
            return result

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        try:
            mp_result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception:
            return result

        landmarks_list = mp_result.face_landmarks or []
        matched: set[int] = set()

        # Age existing tracks (mark as missing)
        for track in self._tracks.values():
            track.confidence *= 0.9  # decay confidence when not updated

        for landmarks in landmarks_list:
            face_box = self._face_bbox(landmarks, w, h)
            if face_box is None:
                continue

            fx, fy, fw, fh = face_box
            center = (fx + fw // 2, fy + fh // 2)

            # Match to existing track or create new
            tid = self._match_track(center, matched)
            if tid is None:
                tid = self._next_track_id
                self._next_track_id += 1

            matched.add(tid)

            forehead = self._box_from_indices(
                landmarks, FOREHEAD_INDICES, w, h
            )
            left_cheek = self._box_from_indices(
                landmarks, LEFT_CHEEK_INDICES, w, h
            )
            right_cheek = self._box_from_indices(
                landmarks, RIGHT_CHEEK_INDICES, w, h
            )

            face_region = FaceRegion(
                track_id=tid,
                bbox=face_box,
                confidence=1.0,
                center=center,
                forehead=forehead,
                left_cheek=left_cheek,
                right_cheek=right_cheek,
            )
            self._tracks[tid] = face_region
            result.faces.append(face_region)

        # Remove stale tracks
        stale = [tid for tid in self._tracks if tid not in matched]
        for tid in stale:
            del self._tracks[tid]

        return result

    def draw(self, frame: "cv2.Mat", result: FaceDetectionResult) -> "cv2.Mat":
        """Draw face boxes and skin ROI regions on the frame (in-place)."""
        for face in result.faces:
            x, y, w, h = face.bbox
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Face {face.track_id}",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
            # Forehead in blue
            if face.forehead:
                fx, fy, fw, fh = face.forehead
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 0, 0), 1)
            # Cheeks in cyan
            for cheek, color in (
                (face.left_cheek, (255, 255, 0)),
                (face.right_cheek, (255, 255, 0)),
            ):
                if cheek:
                    cx, cy, cw, ch = cheek
                    cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), color, 1)
        return frame

    def close(self) -> None:
        """Release the landmarker."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
