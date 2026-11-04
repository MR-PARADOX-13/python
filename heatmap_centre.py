"""Heatmap Analysis Centre — separate dashboard panel for all visualisations.

Manages per-person visualisation groups, person selection, near/far focus
modes, non-blocking updates, saving with metadata JSON, and heatmap gallery.

Heatmaps from different people are never combined into one physiological
measurement. Anonymous tracking IDs are used throughout.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import DATA_DIR, CAMERA_MODE_NEAR_FOCUS, CAMERA_MODE_FAR_FOCUS
from face_detector import FaceDetectionResult, FaceRegion
from signal_quality import PatchQualityMetrics
from roi_extractor import Patch, ROIDetectionResult
from visualisation import VisualisationModule, VisualisationOutput


@dataclass
class PersonVisualisationState:
    """State for visualising a single tracked person."""
    person_id: int
    last_detection_timestamp: float = 0.0
    selected: bool = False
    face_result: Optional[FaceDetectionResult] = None
    roi_result: Optional[ROIDetectionResult] = None
    patch_metrics: dict[str, PatchQualityMetrics] = None
    chest_bbox: Optional[tuple[int, int, int, int]] = None
    chest_visible: bool = False
    respiratory_motion: float = 0.0
    ocr_boxes: list = None
    selected_patch_ids: set = None

    def __post_init__(self):
        if self.patch_metrics is None:
            self.patch_metrics = {}
        if self.ocr_boxes is None:
            self.ocr_boxes = []
        if self.selected_patch_ids is None:
            self.selected_patch_ids = set()


class HeatmapAnalysisCentre:
    """Separate dashboard panel for all heatmap visualisations.

    Parameters
    ----------
    viz:
        VisualisationModule instance for generating images.
    session_dir:
        Directory to save heatmap images and metadata.
    max_history:
        Maximum number of frames to keep in history per person.
    """

    def __init__(
        self,
        viz: VisualisationModule,
        session_dir: Path | None = None,
        max_history: int = 100,
    ):
        self.viz = viz
        self.session_dir = session_dir or (DATA_DIR / "heatmap_centre")
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.max_history = max_history
        self._lock = threading.Lock()

        # Per-person state
        self._people: dict[int, PersonVisualisationState] = {}
        self._selected_person_id: Optional[int] = None
        self._user_selected: bool = False
        self._next_selection_index = 0

        # Camera mode
        self._camera_mode = CAMERA_MODE_NEAR_FOCUS

        # Gallery of saved images
        self._gallery: list[dict] = []

        # History per person (for non-blocking replay)
        self._history: dict[int, deque] = {}

    # ------------------------------------------------------------------ #
    # Camera mode
    # ------------------------------------------------------------------ #
    def set_camera_mode(self, mode: str) -> None:
        self._camera_mode = mode

    def camera_mode(self) -> str:
        return self._camera_mode

    # ------------------------------------------------------------------ #
    # Person selection
    # ------------------------------------------------------------------ #
    def select_person(self, person_id: Optional[int]) -> None:
        """Select a person to inspect. None means show all/primary."""
        self._selected_person_id = person_id
        self._user_selected = person_id is not None
        # Update selection flags
        for pid, state in self._people.items():
            state.selected = (pid == person_id)

    def selected_person(self) -> Optional[int]:
        return self._selected_person_id

    def person_ids(self) -> list[int]:
        return sorted(self._people.keys())

    def next_person(self) -> Optional[int]:
        """Cycle to the next person (for keyboard navigation)."""
        ids = self.person_ids()
        if not ids:
            return None
        if self._selected_person_id is None:
            self._selected_person_id = ids[0]
        else:
            idx = ids.index(self._selected_person_id) if self._selected_person_id in ids else -1
            self._selected_person_id = ids[(idx + 1) % len(ids)]
        self._user_selected = True
        self.select_person(self._selected_person_id)
        return self._selected_person_id

    def previous_person(self) -> Optional[int]:
        """Cycle to the previous person."""
        ids = self.person_ids()
        if not ids:
            return None
        if self._selected_person_id is None:
            self._selected_person_id = ids[-1]
        else:
            idx = ids.index(self._selected_person_id) if self._selected_person_id in ids else -1
            self._selected_person_id = ids[(idx - 1) % len(ids)]
        self._user_selected = True
        self.select_person(self._selected_person_id)
        return self._selected_person_id

    # ------------------------------------------------------------------ #
    # Update state from pipeline (thread-safe)
    # ------------------------------------------------------------------ #
    def update_person(
        self,
        person_id: int,
        face_result: Optional[FaceDetectionResult] = None,
        roi_result: Optional[ROIDetectionResult] = None,
        patch_metrics: Optional[dict[str, PatchQualityMetrics]] = None,
        chest_bbox: Optional[tuple[int, int, int, int]] = None,
        chest_visible: bool = False,
        respiratory_motion: float = 0.0,
        ocr_boxes: Optional[list] = None,
        selected_patch_ids: Optional[set] = None,
        timestamp: float = 0.0,
    ) -> None:
        """Update visualisation state for a tracked person."""
        with self._lock:
            if person_id not in self._people:
                self._people[person_id] = PersonVisualisationState(person_id=person_id)
                self._history[person_id] = deque(maxlen=self.max_history)
                # Auto-select first person
                if self._selected_person_id is None:
                    self._selected_person_id = person_id
                    self._people[person_id].selected = True

            state = self._people[person_id]
            state.last_detection_timestamp = timestamp
            state.face_result = face_result
            state.roi_result = roi_result
            state.patch_metrics = patch_metrics or {}
            state.chest_bbox = chest_bbox
            state.chest_visible = chest_visible
            state.respiratory_motion = respiratory_motion
            state.ocr_boxes = ocr_boxes or []
            state.selected_patch_ids = selected_patch_ids or set()

            # Store in history
            snapshot = {
                "timestamp": timestamp,
                "person_id": person_id,
                "has_face": face_result is not None and len(face_result.faces) > 0,
                "has_roi": roi_result is not None,
                "patch_count": len(roi_result.selected_patches) if roi_result else 0,
                "chest_visible": chest_visible,
            }
            self._history[person_id].append(snapshot)

    def remove_person(self, person_id: int) -> None:
        """Remove a person from tracking (when they leave the scene)."""
        with self._lock:
            self._people.pop(person_id, None)
            self._history.pop(person_id, None)
            if self._selected_person_id == person_id:
                self._selected_person_id = None
                ids = self.person_ids()
                if ids:
                    self._selected_person_id = ids[0]
                    self._people[ids[0]].selected = True

    # ------------------------------------------------------------------ #
    # Generate visualisations (called on UI thread)
    # ------------------------------------------------------------------ #
    def generate_all_visualisations(
        self,
        frame: "cv2.Mat",
        detections: list[dict],
        ocr_boxes: Optional[list] = None,
        timestamp: float = 0.0,
    ) -> list[VisualisationOutput]:
        """Generate all visualisation outputs for current state.

        Returns a list of VisualisationOutput, grouped per person.
        Expensive heatmap calculations are done here; callers should not
        block the UI thread on this.
        """
        outputs: list[VisualisationOutput] = []

        # Original frame (shared)
        outputs.append(
            self.viz.original_frame(frame, timestamp, person_id=None)
        )

        # Human detection overlay (shared)
        outputs.append(
            self.viz.human_detection_overlay(
                frame, detections, timestamp, person_id=None
            )
        )

        # Per-person visualisations
        with self._lock:
            people_snapshot = {
                pid: state for pid, state in self._people.items()
            }
            selected_id = self._selected_person_id
            camera_mode = self._camera_mode

        # Determine which persons to visualise
        if self._user_selected and selected_id is not None and selected_id in people_snapshot:
            person_ids_to_show = [selected_id]
        else:
            person_ids_to_show = sorted(people_snapshot.keys())

        for person_id in person_ids_to_show:
            state = people_snapshot[person_id]
            person_outputs = self._generate_person_visualisations(
                frame, detections, person_id, state, ocr_boxes,
                timestamp, camera_mode,
            )
            outputs.extend(person_outputs)

        return outputs

    def _generate_person_visualisations(
        self,
        frame: "cv2.Mat",
        detections: list[dict],
        person_id: int,
        state: PersonVisualisationState,
        ocr_boxes: Optional[list],
        timestamp: float,
        camera_mode: str,
    ) -> list[VisualisationOutput]:
        """Generate all visualisations for a single person."""
        outputs: list[VisualisationOutput] = []

        # Face detection overlay
        if state.face_result is not None:
            outputs.append(
                self.viz.face_detection_overlay(
                    frame, state.face_result.faces, timestamp, person_id
                )
            )

        # Patient localisation heatmap
        person_detections = [
            d for d in detections if d.get("track_id") == person_id
        ]
        if person_detections:
            outputs.append(
                self.viz.patient_localisation_heatmap(
                    frame.shape, person_detections, timestamp, person_id
                )
            )

        # ROI and heatmaps (near-focus mode prioritises face/skin/PPG)
        if state.roi_result is not None:
            patches = state.roi_result.selected_patches
            selected_ids = state.selected_patch_ids

            # Skin ROI heatmap (near-focus)
            if camera_mode == CAMERA_MODE_NEAR_FOCUS:
                outputs.append(
                    self.viz.skin_roi_heatmap(
                        frame.shape, patches, timestamp, person_id
                    )
                )

            # Patch-level SNR heatmap (near-focus)
            if state.patch_metrics and camera_mode == CAMERA_MODE_NEAR_FOCUS:
                outputs.append(
                    self.viz.patch_snr_heatmap(
                        frame.shape, patches, state.patch_metrics,
                        timestamp, person_id,
                    )
                )

            # PPG signal-quality heatmap (near-focus)
            if state.patch_metrics and camera_mode == CAMERA_MODE_NEAR_FOCUS:
                outputs.append(
                    self.viz.ppg_signal_quality_heatmap(
                        frame.shape, patches, state.patch_metrics,
                        timestamp, person_id,
                    )
                )

            # Motion contamination heatmap (both modes)
            if state.patch_metrics:
                outputs.append(
                    self.viz.motion_contamination_heatmap(
                        frame.shape, patches, state.patch_metrics,
                        timestamp, person_id,
                    )
                )

            # Selected valid ROI overlay
            outputs.append(
                self.viz.selected_roi_overlay(
                    frame, patches, selected_ids, timestamp, person_id
                )
            )

        # Respiratory movement heatmap (far-focus mode)
        if camera_mode == CAMERA_MODE_FAR_FOCUS:
            outputs.append(
                self.viz.respiratory_motion_heatmap(
                    frame.shape,
                    state.chest_bbox,
                    state.respiratory_motion,
                    timestamp,
                    person_id,
                    chest_visible=state.chest_visible,
                )
            )

        # OCR visualisations (both modes)
        if ocr_boxes:
            outputs.append(
                self.viz.monitor_ocr_overlay(
                    frame, ocr_boxes, timestamp, person_id
                )
            )
            outputs.append(
                self.viz.ocr_confidence_heatmap(
                    frame.shape, ocr_boxes, timestamp, person_id
                )
            )

        return outputs

    def generate_composite_panel(
        self,
        outputs: list[VisualisationOutput],
        timestamp: float = 0.0,
    ) -> VisualisationOutput:
        """Combine outputs into a composite dashboard panel."""
        return self.viz.composite_panel(
            outputs, columns=3, panel_name="heatmap_centre",
            timestamp=timestamp,
        )

    # ------------------------------------------------------------------ #
    # Saving and export
    # ------------------------------------------------------------------ #
    def save_outputs(
        self,
        outputs: list[VisualisationOutput],
        timestamp: float,
        save_all: bool = False,
    ) -> list[dict]:
        """Save visualisation outputs with metadata JSON.

        Returns a list of saved file records.
        """
        saved: list[dict] = []
        with self._lock:
            for output in outputs:
                # Only save heatmaps and key overlays, not every frame
                if not save_all and output.name in (
                    "original_frame", "human_detection"
                ):
                    continue

                # Build metadata
                metadata: dict = {
                    "person_id": output.person_id,
                    "camera_mode": self._camera_mode,
                    "quality_score": 0.0,
                    "validity_status": "unknown",
                }

                # Extract quality info from person state if available
                if output.person_id is not None:
                    state = self._people.get(output.person_id)
                    if state:
                        if output.name == "ppg_snr_heatmap" and state.patch_metrics:
                            # Average SNR across patches
                            snrs = [
                                m.snr for m in state.patch_metrics.values()
                            ]
                            if snrs:
                                metadata["quality_score"] = float(np.mean(snrs))
                                metadata["validity_status"] = (
                                    "valid" if np.mean(snrs) > 0.1 else "low"
                                )
                        elif output.name == "ppg_signal_quality_heatmap" and state.patch_metrics:
                            qualities = [
                                m.overall_quality for m in state.patch_metrics.values()
                            ]
                            if qualities:
                                metadata["quality_score"] = float(np.mean(qualities))
                                metadata["validity_status"] = (
                                    "valid" if np.mean(qualities) > 0.5 else "low"
                                )
                        elif output.name == "motion_contamination_heatmap" and state.patch_metrics:
                            motions = [
                                m.motion_contamination for m in state.patch_metrics.values()
                            ]
                            if motions:
                                metadata["quality_score"] = float(np.mean(motions))
                                metadata["validity_status"] = (
                                    "valid" if np.mean(motions) < 0.5 else "high_motion"
                                )
                        elif output.name == "respiratory_motion_heatmap":
                            metadata["quality_score"] = float(state.respiratory_motion)
                            metadata["validity_status"] = (
                                "valid" if state.chest_visible else "chest_not_visible"
                            )

                img_path, meta_path = self.viz.save(
                    output, self.session_dir, metadata=metadata
                )

                record = {
                    "image": str(img_path),
                    "metadata": str(meta_path) if meta_path else None,
                    "heatmap_type": output.name,
                    "person_id": output.person_id,
                    "timestamp": output.timestamp,
                    "camera_mode": self._camera_mode,
                }
                saved.append(record)
                self._gallery.append(record)

        return saved

    def save_session_metadata(self) -> Path:
        """Save a session-level metadata JSON describing all saved heatmaps."""
        session_meta = {
            "session_dir": str(self.session_dir),
            "camera_mode": self._camera_mode,
            "selected_person_id": self._selected_person_id,
            "person_ids": self.person_ids(),
            "saved_files": self._gallery,
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        }
        path = self.session_dir / "session_metadata.json"
        path.write_text(json.dumps(session_meta, indent=2))
        return path

    def gallery(self) -> list[dict]:
        """Return the list of saved gallery records."""
        return list(self._gallery)

    # ------------------------------------------------------------------ #
    # History / replay
    # ------------------------------------------------------------------ #
    def get_history(self, person_id: int) -> list[dict]:
        """Return recent history snapshots for a person."""
        with self._lock:
            return list(self._history.get(person_id, deque()))
