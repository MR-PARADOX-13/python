"""Multi-scale dense patch segmentation as described in the IEEE 2024 paper.

Generates overlapping spatial patches at four scales:
  28×28, 48×48, 70×70, 100×100 pixels
with stride = patch_size // 2 (50% overlap between adjacent patches).

Each patch is validated against a skin-tone heuristic before being accepted
as a candidate PPG region. Patches failing the skin check are discarded.

Paper reference:
  Wang et al., "Contactless Patient Care Using Hospital IoT", IEEE IoT 2024.
  Section III-B: Multi-scale overlapping patch segmentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


PATCH_SIZES: tuple[int, ...] = (28, 48, 70, 100)


@dataclass
class MultiScalePatch:
    """A single patch from the multi-scale grid."""
    patch_id: str
    bbox: tuple[int, int, int, int]   # x, y, w, h
    scale: int                         # patch side length in pixels
    source_region: str                 # "face", "chest", or "frame"
    quality: float = 0.0
    snr: float = 0.0
    active: bool = True
    frames_valid: int = 0
    frames_invalid: int = 0

    @property
    def validity_ratio(self) -> float:
        total = self.frames_valid + self.frames_invalid
        return self.frames_valid / total if total > 0 else 0.0


@dataclass
class MultiScalePatchResult:
    """Result of multi-scale patch extraction on a single frame."""
    patches: list[MultiScalePatch] = field(default_factory=list)
    selected_patches: list[MultiScalePatch] = field(default_factory=list)
    timestamp: float = 0.0
    total_candidates: int = 0
    rejected_dark: int = 0
    rejected_saturated: int = 0
    rejected_no_skin: int = 0


class MultiScalePatcher:
    """Dense multi-scale overlapping patch segmentation.

    Parameters
    ----------
    patch_sizes:
        Patch side lengths in pixels. Paper uses (28, 48, 70, 100).
    max_patches:
        Maximum patches to track (memory/CPU budget). Excess patches are
        ranked by quality and the top N are kept.
    min_skin_fraction:
        Fraction of patch pixels that must pass the skin heuristic.
    min_patch_quality:
        Minimum quality score for a patch to be in selected_patches.
    """

    def __init__(
        self,
        patch_sizes: tuple[int, ...] = PATCH_SIZES,
        max_patches: int = 64,
        min_skin_fraction: float = 0.15,
        min_patch_quality: float = 0.1,
    ):
        self.patch_sizes = patch_sizes
        self.max_patches = max_patches
        self.min_skin_fraction = min_skin_fraction
        self.min_patch_quality = min_patch_quality
        self._patches: dict[str, MultiScalePatch] = {}

    # ------------------------------------------------------------------ #
    # Skin validation
    # ------------------------------------------------------------------ #

    def _is_valid_skin(self, crop: np.ndarray) -> bool:
        """Return True if the crop contains a plausible skin region."""
        if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            return False

        pixels = crop.reshape(-1, 3).astype(float)

        # Reject very dark (< 15) or clipped (> 240)
        valid_mask = (pixels.min(axis=1) > 15) & (pixels.max(axis=1) < 240)
        if valid_mask.sum() < 10:
            return False

        b, g, r = pixels[:, 0], pixels[:, 1], pixels[:, 2]
        mx = pixels.max(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rg = np.where(mx > 0, r / np.maximum(mx, 1.0), 0.0)
            gb = np.where(mx > 0, g / np.maximum(mx, 1.0), 0.0)

        # Skin: R-dominant, not too green, not too blue
        skin_mask = (rg > gb) & (rg > 0.35) & (gb < 0.85)
        return bool(skin_mask.sum() >= max(5, valid_mask.sum() * self.min_skin_fraction))

    # ------------------------------------------------------------------ #
    # Patch generation
    # ------------------------------------------------------------------ #

    def _generate_for_roi(
        self,
        roi_bbox: tuple[int, int, int, int],
        frame: np.ndarray,
        source_region: str,
        scale: int,
    ) -> list[MultiScalePatch]:
        """Generate overlapping patches of `scale×scale` within `roi_bbox`."""
        x0, y0, rw, rh = roi_bbox
        h_img, w_img = frame.shape[:2]

        # Clamp to frame
        x0 = max(0, min(x0, w_img - 1))
        y0 = max(0, min(y0, h_img - 1))
        rw = max(1, min(rw, w_img - x0))
        rh = max(1, min(rh, h_img - y0))

        if rw < scale or rh < scale:
            return []

        stride = scale // 2
        patches: list[MultiScalePatch] = []

        y = y0
        grid_r = 0
        while y + scale <= y0 + rh:
            x = x0
            grid_c = 0
            while x + scale <= x0 + rw:
                crop = frame[y:y + scale, x:x + scale]
                if self._is_valid_skin(crop):
                    pid = f"ms_{source_region}_{scale}_{grid_r}_{grid_c}"
                    patches.append(MultiScalePatch(
                        patch_id=pid,
                        bbox=(x, y, scale, scale),
                        scale=scale,
                        source_region=source_region,
                    ))
                x += stride
                grid_c += 1
            y += stride
            grid_r += 1

        return patches

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def extract(
        self,
        frame: np.ndarray,
        face_bboxes: Optional[list[tuple[int, int, int, int]]] = None,
        chest_bbox: Optional[tuple[int, int, int, int]] = None,
        timestamp: float = 0.0,
    ) -> MultiScalePatchResult:
        """Extract multi-scale patches from face and/or chest regions.

        Parameters
        ----------
        frame:
            BGR frame.
        face_bboxes:
            List of (x, y, w, h) face bounding boxes. Each face generates
            patches at all four scales.
        chest_bbox:
            (x, y, w, h) chest/abdomen region for respiratory patches.
        timestamp:
            Current frame timestamp in seconds.

        Returns
        -------
        MultiScalePatchResult with all valid patches and the top-quality
        selected subset.
        """
        result = MultiScalePatchResult(timestamp=timestamp)
        candidates: list[MultiScalePatch] = []

        for scale in self.patch_sizes:
            if face_bboxes:
                for i, fb in enumerate(face_bboxes):
                    candidates.extend(
                        self._generate_for_roi(fb, frame, f"face{i}", scale)
                    )
            if chest_bbox is not None:
                candidates.extend(
                    self._generate_for_roi(chest_bbox, frame, "chest", scale)
                )

        result.total_candidates = len(candidates)

        # Update persistent patch registry
        seen: set[str] = set()
        for patch in candidates:
            seen.add(patch.patch_id)
            if patch.patch_id in self._patches:
                existing = self._patches[patch.patch_id]
                existing.bbox = patch.bbox
                existing.active = True
                result.patches.append(existing)
            else:
                self._patches[patch.patch_id] = patch
                result.patches.append(patch)

        # Mark unseen patches inactive
        for pid, patch in self._patches.items():
            if pid not in seen:
                patch.frames_invalid += 1
                patch.active = False

        # Select up to max_patches highest-quality active patches
        active = [p for p in result.patches if p.active]
        active.sort(key=lambda p: p.quality, reverse=True)
        result.selected_patches = active[: self.max_patches]

        return result

    def update_patch_quality(
        self,
        patch_id: str,
        quality: float,
        snr: float,
        valid: bool,
    ) -> None:
        """Update running quality estimate for a patch (exponential smoothing)."""
        patch = self._patches.get(patch_id)
        if patch is None:
            return
        patch.quality = 0.7 * patch.quality + 0.3 * quality
        patch.snr = 0.7 * patch.snr + 0.3 * snr
        if valid:
            patch.frames_valid += 1
        else:
            patch.frames_invalid += 1

    def draw(
        self,
        frame: np.ndarray,
        result: MultiScalePatchResult,
        show_all_scales: bool = False,
    ) -> np.ndarray:
        """Draw selected patches on the frame (in-place).

        Color-codes by scale: 28=yellow, 48=cyan, 70=green, 100=magenta.
        """
        scale_colors = {
            28: (0, 255, 255),
            48: (255, 255, 0),
            70: (0, 255, 0),
            100: (255, 0, 255),
        }
        patches = result.patches if show_all_scales else result.selected_patches
        for patch in patches:
            color = scale_colors.get(patch.scale, (200, 200, 200))
            x, y, w, h = patch.bbox
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)
        return frame

    def reset(self) -> None:
        self._patches.clear()
