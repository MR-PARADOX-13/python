"""Multi-region skin ROI extraction and patch management.

Divides eligible face/skin regions into spatial patches, scores each patch
for suitability, tracks usable patches over time, and selects the best
patches dynamically for PPG signal extraction.

Does NOT treat clothing, background, shadows, or non-skin areas as valid
PPG regions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from face_detector import FaceRegion


@dataclass
class Patch:
    """A single spatial patch with quality tracking."""
    patch_id: str
    bbox: tuple[int, int, int, int]  # x, y, w, h
    region_type: str  # "forehead", "left_cheek", "right_cheek", "skin"
    quality: float = 0.0
    snr: float = 0.0
    frames_valid: int = 0
    frames_invalid: int = 0
    last_valid_timestamp: Optional[float] = None
    active: bool = True

    @property
    def validity_ratio(self) -> float:
        total = self.frames_valid + self.frames_invalid
        if total == 0:
            return 0.0
        return self.frames_valid / total

    def update_quality(self, quality: float, snr: float, valid: bool, timestamp: float) -> None:
        self.quality = 0.7 * self.quality + 0.3 * quality
        self.snr = 0.7 * self.snr + 0.3 * snr
        if valid:
            self.frames_valid += 1
            self.last_valid_timestamp = timestamp
        else:
            self.frames_invalid += 1


@dataclass
class ROIDetectionResult:
    """Result of ROI extraction on a single frame."""
    patches: list[Patch] = field(default_factory=list)
    selected_patches: list[Patch] = field(default_factory=list)
    face_mask: Optional["cv2.Mat"] = None
    skin_mask: Optional["cv2.Mat"] = None
    timestamp: float = 0.0


class ROIDefector:
    """Patch-based skin ROI extractor.

    Parameters
    ----------
    min_patch_size:
        Minimum width/height in pixels for a patch to be considered.
    max_patches:
        Maximum number of patches to track simultaneously.
    min_quality:
        Minimum quality score for a patch to be selected.
    patch_grid:
        (rows, cols) for dividing each face region into patches.
    """

    def __init__(
        self,
        min_patch_size: int = 20,
        max_patches: int = 12,
        min_quality: float = 0.3,
        patch_grid: tuple[int, int] = (3, 3),
    ):
        self.min_patch_size = min_patch_size
        self.max_patches = max_patches
        self.min_quality = min_quality
        self.patch_grid = patch_grid
        self._patches: dict[str, Patch] = {}
        self._next_patch_id = 1

    def _region_to_patches(
        self,
        region: Optional[tuple[int, int, int, int]],
        region_type: str,
        frame_shape: tuple[int, int],
        prefix: str,
    ) -> list[Patch]:
        """Divide a region into a grid of patches."""
        if region is None:
            return []
        x, y, w, h = region
        if w < self.min_patch_size or h < self.min_patch_size:
            return []

        rows, cols = self.patch_grid
        patch_w = w // cols
        patch_h = h // rows
        if patch_w < self.min_patch_size or patch_h < self.min_patch_size:
            # Region too small for grid; use whole region as one patch
            return [Patch(
                patch_id=f"{prefix}_{self._next_patch_id}",
                bbox=region,
                region_type=region_type,
            )]

        patches: list[Patch] = []
        for r in range(rows):
            for c in range(cols):
                px = x + c * patch_w
                py = y + r * patch_h
                pw = patch_w if c < cols - 1 else w - c * patch_w
                ph = patch_h if r < rows - 1 else h - r * patch_h
                if pw < self.min_patch_size or ph < self.min_patch_size:
                    continue
                patches.append(Patch(
                    patch_id=f"{prefix}_{self._next_patch_id}",
                    bbox=(px, py, pw, ph),
                    region_type=region_type,
                ))
                self._next_patch_id += 1
        return patches

    def _is_valid_skin_crop(
        self,
        frame: "cv2.Mat",
        bbox: tuple[int, int, int, int],
    ) -> bool:
        """Check if a crop contains plausible skin (not too dark, not saturated)."""
        x, y, w, h = bbox
        h_img, w_img = frame.shape[:2]
        x = max(0, min(x, w_img - 1))
        y = max(0, min(y, h_img - 1))
        w = max(1, min(w, w_img - x))
        h = max(1, min(h, h_img - y))
        if w < self.min_patch_size or h < self.min_patch_size:
            return False

        crop = frame[y:y + h, x:x + w]
        if crop.size == 0:
            return False

        pixels = crop.reshape(-1, 3).astype(float)
        # Reject very dark or nearly saturated pixels
        valid = (pixels.min(axis=1) > 15) & (pixels.max(axis=1) < 240)
        if valid.sum() < 20:
            return False

        # Basic skin-tone heuristic: R > G > B in normalized space
        b, g, r = pixels[:, 0], pixels[:, 1], pixels[:, 2]
        mx = pixels.max(axis=1)
        mn = pixels.min(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rg = np.where(mx > 0, r / np.maximum(mx, 1), 0)
            gb = np.where(mx > 0, g / np.maximum(mx, 1), 0)
        skin_like = (rg > gb) & (rg > 0.35) & (gb < 0.85)
        return bool(skin_like.sum() > max(10, valid.sum() * 0.15))

    def extract(
        self,
        frame: "cv2.Mat",
        face_result,
        timestamp: float,
    ) -> ROIDetectionResult:
        """Extract patches from face regions and update patch tracking.

        Parameters
        ----------
        frame:
            BGR image.
        face_result:
            Result from FaceDetector.detect().
        timestamp:
            Current timestamp in seconds.

        Returns
        -------
        ROIDetectionResult with all patches and selected (high-quality) patches.
        """
        result = ROIDetectionResult(timestamp=timestamp)
        h_img, w_img = frame.shape[:2]

        # Collect candidate patches from all detected faces
        candidate_patches: list[Patch] = []
        for face in face_result.faces:
            # Forehead
            candidate_patches.extend(
                self._region_to_patches(
                    face.forehead, "forehead", (h_img, w_img),
                    f"face{face.track_id}_forehead",
                )
            )
            # Left cheek
            candidate_patches.extend(
                self._region_to_patches(
                    face.left_cheek, "left_cheek", (h_img, w_img),
                    f"face{face.track_id}_left_cheek",
                )
            )
            # Right cheek
            candidate_patches.extend(
                self._region_to_patches(
                    face.right_cheek, "right_cheek", (h_img, w_img),
                    f"face{face.track_id}_right_cheek",
                )
            )

        # Validate each candidate against skin heuristic
        valid_patches: list[Patch] = []
        for patch in candidate_patches:
            if self._is_valid_skin_crop(frame, patch.bbox):
                valid_patches.append(patch)

        # Update existing patches or create new ones
        seen_ids: set[str] = set()
        for patch in valid_patches:
            seen_ids.add(patch.patch_id)
            if patch.patch_id in self._patches:
                existing = self._patches[patch.patch_id]
                existing.bbox = patch.bbox
                existing.region_type = patch.region_type
                existing.active = True
                result.patches.append(existing)
            else:
                self._patches[patch.patch_id] = patch
                result.patches.append(patch)

        # Mark patches not seen this frame as potentially stale
        for pid, patch in self._patches.items():
            if pid not in seen_ids:
                patch.frames_invalid += 1
                patch.active = False

        # Select best patches by quality
        active_patches = [p for p in result.patches if p.active]
        active_patches.sort(key=lambda p: p.quality, reverse=True)
        result.selected_patches = active_patches[: self.max_patches]

        result.patches = result.selected_patches
        return result

    def update_patch_quality(
        self,
        patch_id: str,
        quality: float,
        snr: float,
        valid: bool,
        timestamp: float,
    ) -> None:
        """Update quality metrics for a specific patch."""
        if patch_id in self._patches:
            self._patches[patch_id].update_quality(
                quality, snr, valid, timestamp
            )

    def get_all_patches(self) -> list[Patch]:
        """Return all tracked patches (active and stale)."""
        return list(self._patches.values())

    def draw(self, frame: "cv2.Mat", result: ROIDetectionResult) -> "cv2.Mat":
        """Draw patch boxes on the frame (in-place). Selected patches in green,
        others in gray."""
        for patch in result.selected_patches:
            x, y, w, h = patch.bbox
            color = (0, 255, 0) if patch.quality >= self.min_quality else (0, 255, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)
            cv2.putText(
                frame,
                f"Q{patch.quality:.2f}",
                (x, max(12, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
            )
        return frame
