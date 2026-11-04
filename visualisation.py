"""Visualisation module for generating separate image outputs and heatmaps.

Produces 10 visualisation types per tracked person:
1. Original camera frame
2. Human detection bounding boxes
3. Patient localisation heatmap
4. Face detection and facial landmarks visualisation
5. Skin ROI heatmap
6. Patch-level PPG SNR heatmap
7. PPG signal-quality heatmap
8. Motion contamination heatmap
9. Selected valid ROI overlay
10. Monitor OCR bounding-box visualisation
11. OCR confidence heatmap

Still images: human detection, face/skin localisation, monitor OCR, OCR
visualisation are allowed. No temporal PPG/HR/RR from a single still image.

Each visualisation is generated per tracked person (anonymous track ID) and
heatmaps from different people are never combined into one measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import DATA_DIR
from roi_extractor import Patch
from signal_quality import PatchQualityMetrics


@dataclass
class VisualisationOutput:
    """A single generated visualisation image."""
    name: str
    image: "cv2.Mat"  # type: ignore[name-defined]
    timestamp: float
    person_id: Optional[int] = None
    is_still_image: bool = False
    metadata: dict = field(default_factory=dict)


@dataclass
class PersonVisualisationGroup:
    """All visualisations for a single tracked person."""
    person_id: int
    outputs: list[VisualisationOutput] = field(default_factory=list)
    timestamp: float = 0.0


class VisualisationModule:
    """Generates separate visualisation images for the monitoring pipeline.

    Parameters
    ----------
    output_dir:
        Directory to save visualisation images.
    """

    def __init__(self, output_dir: Path | None = None):
        from config import DATA_DIR
        self.output_dir = output_dir or (DATA_DIR / "visualisations")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Base visualisations (person-agnostic)
    # ------------------------------------------------------------------ #
    def original_frame(
        self,
        frame: "cv2.Mat",
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Return a copy of the original camera frame."""
        return VisualisationOutput(
            name="original_frame",
            image=frame.copy(),
            timestamp=timestamp,
            person_id=person_id,
        )

    def human_detection_overlay(
        self,
        frame: "cv2.Mat",
        detections: list[dict],
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Draw human detection bounding boxes on a copy of the frame."""
        img = frame.copy()
        for det in detections:
            x, y, w, h = det["bbox"]
            conf = det.get("confidence", 0.0)
            tid = det.get("track_id", None)
            label = f"person {conf:.2f}" + (f" [id={tid}]" if tid is not None else "")
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                img,
                label,
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
        return VisualisationOutput(
            name="human_detection",
            image=img,
            timestamp=timestamp,
            person_id=person_id,
        )

    def face_detection_overlay(
        self,
        frame: "cv2.Mat",
        faces,
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Draw face boxes, landmarks, and skin ROI regions on a copy."""
        img = frame.copy()
        for face in faces:
            if person_id is not None and face.track_id != person_id:
                continue
            x, y, w, h = face.bbox
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                img,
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
                cv2.rectangle(img, (fx, fy), (fx + fw, fy + fh), (255, 0, 0), 1)
                cv2.putText(
                    img, "forehead", (fx, max(10, fy - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1,
                )
            # Cheeks in cyan
            for cheek_name, cheek in (
                ("L-cheek", face.left_cheek),
                ("R-cheek", face.right_cheek),
            ):
                if cheek:
                    cx, cy, cw, ch = cheek
                    cv2.rectangle(img, (cx, cy), (cx + cw, cy + ch), (255, 255, 0), 1)
                    cv2.putText(
                        img, cheek_name, (cx, max(10, cy - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1,
                    )
        return VisualisationOutput(
            name="face_detection",
            image=img,
            timestamp=timestamp,
            person_id=person_id,
        )

    # ------------------------------------------------------------------ #
    # Heatmaps (per-person)
    # ------------------------------------------------------------------ #
    def patient_localisation_heatmap(
        self,
        frame_shape: tuple[int, int],
        detections: list[dict],
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Generate a patient localisation heatmap from detection boxes."""
        h, w = frame_shape[:2]
        heat = np.zeros((h, w), dtype=np.float32)
        for det in detections:
            if person_id is not None and det.get("track_id") != person_id:
                continue
            x, y, dw, dh = det["bbox"]
            conf = det.get("confidence", 1.0)
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            dw = max(1, min(dw, w - x))
            dh = max(1, min(dh, h - y))
            heat[y:y + dh, x:x + dw] += conf
        heat = np.clip(heat, 0.0, 1.0)
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return VisualisationOutput(
            name="patient_localisation_heatmap",
            image=color,
            timestamp=timestamp,
            person_id=person_id,
        )

    def skin_roi_heatmap(
        self,
        frame_shape: tuple[int, int],
        patches: list[Patch],
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Generate a skin ROI heatmap showing all candidate patches."""
        h, w = frame_shape[:2]
        heat = np.zeros((h, w), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)
        for patch in patches:
            if person_id is not None:
                # Patch IDs contain the track ID, e.g. "face3_forehead_1"
                pid_prefix = f"face{person_id}_"
                if not patch.patch_id.startswith(pid_prefix):
                    continue
            x, y, pw, ph = patch.bbox
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            pw = max(1, min(pw, w - x))
            ph = max(1, min(ph, h - y))
            heat[y:y + ph, x:x + pw] += 1.0
            count[y:y + ph, x:x + pw] += 1.0
        count = np.maximum(count, 1.0)
        heat = heat / count
        heat = np.clip(heat, 0.0, 1.0)
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return VisualisationOutput(
            name="skin_roi_heatmap",
            image=color,
            timestamp=timestamp,
            person_id=person_id,
        )

    def patch_snr_heatmap(
        self,
        frame_shape: tuple[int, int],
        patches: list[Patch],
        metrics_by_id: dict[str, PatchQualityMetrics],
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Generate a patch-level PPG SNR heatmap."""
        h, w = frame_shape[:2]
        heat = np.zeros((h, w), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)
        for patch in patches:
            if person_id is not None:
                pid_prefix = f"face{person_id}_"
                if not patch.patch_id.startswith(pid_prefix):
                    continue
            m = metrics_by_id.get(patch.patch_id)
            snr = m.snr if m else 0.0
            snr = min(snr, 1.0)  # cap for visualisation
            x, y, pw, ph = patch.bbox
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            pw = max(1, min(pw, w - x))
            ph = max(1, min(ph, h - y))
            heat[y:y + ph, x:x + pw] += snr
            count[y:y + ph, x:x + pw] += 1.0
        count = np.maximum(count, 1.0)
        heat = heat / count
        heat = np.nan_to_num(heat, nan=0.0)
        heat = np.clip(heat, 0.0, 1.0)
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return VisualisationOutput(
            name="ppg_snr_heatmap",
            image=color,
            timestamp=timestamp,
            person_id=person_id,
        )

    def ppg_signal_quality_heatmap(
        self,
        frame_shape: tuple[int, int],
        patches: list[Patch],
        metrics_by_id: dict[str, PatchQualityMetrics],
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Generate a PPG signal-quality heatmap (overall quality metric).

        Distinct from the SNR heatmap; this uses the combined quality score
        that includes SNR, periodicity, stability, and motion.
        """
        h, w = frame_shape[:2]
        heat = np.zeros((h, w), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)
        for patch in patches:
            if person_id is not None:
                pid_prefix = f"face{person_id}_"
                if not patch.patch_id.startswith(pid_prefix):
                    continue
            m = metrics_by_id.get(patch.patch_id)
            quality = m.overall_quality if m else 0.0
            x, y, pw, ph = patch.bbox
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            pw = max(1, min(pw, w - x))
            ph = max(1, min(ph, h - y))
            heat[y:y + ph, x:x + pw] += quality
            count[y:y + ph, x:x + pw] += 1.0
        count = np.maximum(count, 1.0)
        heat = heat / count
        heat = np.nan_to_num(heat, nan=0.0)
        heat = np.clip(heat, 0.0, 1.0)
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return VisualisationOutput(
            name="ppg_signal_quality_heatmap",
            image=color,
            timestamp=timestamp,
            person_id=person_id,
        )

    def motion_contamination_heatmap(
        self,
        frame_shape: tuple[int, int],
        patches: list[Patch],
        metrics_by_id: dict[str, PatchQualityMetrics],
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Generate a motion-contamination heatmap.

        Shows where motion is corrupting the PPG signal (red = high motion).
        """
        h, w = frame_shape[:2]
        heat = np.zeros((h, w), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)
        for patch in patches:
            if person_id is not None:
                pid_prefix = f"face{person_id}_"
                if not patch.patch_id.startswith(pid_prefix):
                    continue
            m = metrics_by_id.get(patch.patch_id)
            motion = m.motion_contamination if m else 0.0
            x, y, pw, ph = patch.bbox
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            pw = max(1, min(pw, w - x))
            ph = max(1, min(ph, h - y))
            heat[y:y + ph, x:x + pw] += motion
            count[y:y + ph, x:x + pw] += 1.0
        count = np.maximum(count, 1.0)
        heat = heat / count
        heat = np.nan_to_num(heat, nan=0.0)
        heat = np.clip(heat, 0.0, 1.0)
        # Invert colormap so red = high motion (more visible)
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return VisualisationOutput(
            name="motion_contamination_heatmap",
            image=color,
            timestamp=timestamp,
            person_id=person_id,
        )

    def respiratory_motion_heatmap(
        self,
        frame_shape: tuple[int, int],
        chest_bbox: Optional[tuple[int, int, int, int]],
        motion_value: float,
        timestamp: float,
        person_id: Optional[int] = None,
        chest_visible: bool = False,
    ) -> VisualisationOutput:
        """Generate a respiratory-motion heatmap over the chest/abdomen region.

        If chest_visible is False, returns a blank heatmap with a "not visible"
        annotation instead of inventing a value.
        """
        h, w = frame_shape[:2]
        heat = np.zeros((h, w), dtype=np.float32)
        color = np.zeros((h, w, 3), dtype=np.uint8)
        if chest_visible and chest_bbox is not None:
            x, y, cw, ch = chest_bbox
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            cw = max(1, min(cw, w - x))
            ch = max(1, min(ch, h - y))
            heat[y:y + ch, x:x + cw] = min(abs(motion_value), 1.0)
            color = cv2.applyColorMap(
                (heat * 255).astype(np.uint8), cv2.COLORMAP_JET
            )
            cv2.putText(
                color,
                "chest visible",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
            )
        else:
            cv2.putText(
                color,
                "chest/abdomen not visible",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
            )
        return VisualisationOutput(
            name="respiratory_motion_heatmap",
            image=color,
            timestamp=timestamp,
            person_id=person_id,
        )

    def selected_roi_overlay(
        self,
        frame: "cv2.Mat",
        patches: list[Patch],
        selected_ids: set[str],
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Draw selected (valid) ROI boxes in green, others in gray."""
        img = frame.copy()
        for patch in patches:
            if person_id is not None:
                pid_prefix = f"face{person_id}_"
                if not patch.patch_id.startswith(pid_prefix):
                    continue
            x, y, w, h = patch.bbox
            is_selected = patch.patch_id in selected_ids
            color = (0, 255, 0) if is_selected else (128, 128, 128)
            thickness = 2 if is_selected else 1
            cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
            cv2.putText(
                img,
                patch.region_type[:4],
                (x, max(12, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
            )
        return VisualisationOutput(
            name="selected_roi",
            image=img,
            timestamp=timestamp,
            person_id=person_id,
        )

    def monitor_ocr_overlay(
        self,
        frame: "cv2.Mat",
        ocr_boxes: list[dict],
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Draw OCR bounding boxes on a copy of the frame."""
        img = frame.copy()
        for box in ocr_boxes:
            x, y, w, h = box["bbox"]
            text = box.get("text", "")
            conf = box.get("confidence", 0.0)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(
                img,
                f"{text} ({conf:.0f}%)",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
            )
        return VisualisationOutput(
            name="monitor_ocr_overlay",
            image=img,
            timestamp=timestamp,
            person_id=person_id,
        )

    def ocr_confidence_heatmap(
        self,
        frame_shape: tuple[int, int],
        ocr_boxes: list[dict],
        timestamp: float,
        person_id: Optional[int] = None,
    ) -> VisualisationOutput:
        """Generate an OCR confidence heatmap."""
        h, w = frame_shape[:2]
        heat = np.zeros((h, w), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)
        for box in ocr_boxes:
            x, y, ow, oh = box["bbox"]
            conf = box.get("confidence", 0.0) / 100.0
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            ow = max(1, min(ow, w - x))
            oh = max(1, min(oh, h - y))
            heat[y:y + oh, x:x + ow] += conf
            count[y:y + oh, x:x + ow] += 1.0
        count = np.maximum(count, 1.0)
        heat = heat / count
        heat = np.clip(heat, 0.0, 1.0)
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return VisualisationOutput(
            name="ocr_confidence_heatmap",
            image=color,
            timestamp=timestamp,
            person_id=person_id,
        )

    # ------------------------------------------------------------------ #
    # Composite dashboard panel
    # ------------------------------------------------------------------ #
    def composite_panel(
        self,
        outputs: list[VisualisationOutput],
        columns: int = 3,
        panel_name: str = "heatmap_centre",
        timestamp: float = 0.0,
    ) -> VisualisationOutput:
        """Combine multiple visualisation outputs into a single dashboard panel.

        Arranges images in a grid with labels. Used for the Heatmap Analysis
        Centre display.
        """
        if not outputs:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            return VisualisationOutput(
                name=panel_name,
                image=blank,
                timestamp=timestamp,
            )

        # Determine cell size from the largest image
        max_h = max(o.image.shape[0] for o in outputs)
        max_w = max(o.image.shape[1] for o in outputs)
        cell_h = max_h + 60  # extra space for label
        cell_w = max_w + 20

        rows = (len(outputs) + columns - 1) // columns
        panel = np.zeros((rows * cell_h, columns * cell_w, 3), dtype=np.uint8)

        for idx, output in enumerate(outputs):
            r = idx // columns
            c = idx % columns
            y0 = r * cell_h
            x0 = c * cell_w
            img = output.image
            h, w = img.shape[:2]
            # Place image in cell
            panel[y0:y0 + h, x0:x0 + w] = img
            # Add label
            label = output.name
            if output.person_id is not None:
                label += f" [id={output.person_id}]"
            cv2.putText(
                panel,
                label,
                (x0 + 5, y0 + h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )

        return VisualisationOutput(
            name=panel_name,
            image=panel,
            timestamp=timestamp,
        )

    # ------------------------------------------------------------------ #
    # Saving and metadata
    # ------------------------------------------------------------------ #
    def save(
        self,
        output: VisualisationOutput,
        session_dir: Path,
        metadata: Optional[dict] = None,
    ) -> tuple[Path, Optional[Path]]:
        """Save a visualisation image with a timestamped filename and metadata.

        Returns (image_path, metadata_path_or_None).
        """
        ts = datetime.fromtimestamp(output.timestamp, tz=timezone.utc).strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        person_tag = f"_id{output.person_id}" if output.person_id is not None else ""
        img_name = f"{output.name}{person_tag}_{ts}.png"
        img_path = session_dir / img_name
        cv2.imwrite(str(img_path), output.image)

        meta_path = None
        if metadata is not None:
            meta_name = f"{output.name}{person_tag}_{ts}.json"
            meta_path = session_dir / meta_name
            full_meta = {
                "heatmap_type": output.name,
                "person_id": output.person_id,
                "timestamp": output.timestamp,
                "timestamp_iso": datetime.fromtimestamp(
                    output.timestamp, tz=timezone.utc
                ).isoformat(),
                "source": "camera",
                **metadata,
            }
            meta_path.write_text(
                __import__("json").dumps(full_meta, indent=2)
            )

        return img_path, meta_path
