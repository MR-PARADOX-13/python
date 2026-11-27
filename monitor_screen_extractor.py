"""Dynamic monitor-screen extraction and rectification.

Given detected screen corners (from BedsideMonitorDetector), this module:

  1. Applies a perspective transform to rectify the screen into a
     front-facing rectangular image (NO fixed pixel coordinates).
  2. Enhances contrast and brightness adaptively (CLAHE + auto-gamma).
  3. Reduces glare where possible.
  4. Produces an OCR-ready grayscale image.

All sizing is derived from the detected corner geometry, so different monitor
brands, sizes, distances, and viewing angles are handled dynamically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class ExtractedScreen:
    """A rectified, OCR-ready monitor screen image."""
    rectified_bgr: np.ndarray        # perspective-corrected color image
    ocr_ready: np.ndarray            # enhanced grayscale for OCR
    width: int
    height: int
    valid: bool = True


def _corner_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


class MonitorScreenExtractor:
    """Perspective-correct and enhance a detected monitor screen.

    Parameters
    ----------
    min_output_width:
        Minimum width of the rectified output (upscales small/distant screens).
    clahe_clip:
        CLAHE clip limit for adaptive contrast enhancement.
    glare_threshold:
        Luminance above which a pixel is treated as glare/specular highlight.
    """

    def __init__(
        self,
        min_output_width: int = 480,
        clahe_clip: float = 2.5,
        glare_threshold: int = 245,
    ):
        self.min_output_width = min_output_width
        self.clahe_clip = clahe_clip
        self.glare_threshold = glare_threshold
        self._clahe = cv2.createCLAHE(
            clipLimit=clahe_clip, tileGridSize=(8, 8)
        )

    def extract(
        self,
        frame: np.ndarray,
        corners: np.ndarray,
    ) -> Optional[ExtractedScreen]:
        """Rectify and enhance the screen bounded by `corners`.

        Parameters
        ----------
        frame:
            Full BGR camera frame.
        corners:
            (4, 2) ordered corners [TL, TR, BR, BL] from the detector.

        Returns
        -------
        ExtractedScreen, or None if the geometry is degenerate.
        """
        if frame is None or corners is None or len(corners) != 4:
            return None

        corners = corners.astype(np.float32)
        tl, tr, br, bl = corners

        # Output size from detected geometry (dynamic, no hardcoding)
        width_top = _corner_distance(tr, tl)
        width_bottom = _corner_distance(br, bl)
        height_left = _corner_distance(bl, tl)
        height_right = _corner_distance(br, tr)
        out_w = int(max(width_top, width_bottom))
        out_h = int(max(height_left, height_right))

        if out_w < 10 or out_h < 10:
            return None

        # Upscale small/distant screens for better OCR
        if out_w < self.min_output_width:
            scale = self.min_output_width / out_w
            out_w = int(out_w * scale)
            out_h = int(out_h * scale)

        dst = np.array([
            [0, 0],
            [out_w - 1, 0],
            [out_w - 1, out_h - 1],
            [0, out_h - 1],
        ], dtype=np.float32)

        try:
            matrix = cv2.getPerspectiveTransform(corners, dst)
            rectified = cv2.warpPerspective(frame, matrix, (out_w, out_h))
        except cv2.error:
            return None

        ocr_ready = self._enhance_for_ocr(rectified)

        return ExtractedScreen(
            rectified_bgr=rectified,
            ocr_ready=ocr_ready,
            width=out_w,
            height=out_h,
            valid=True,
        )

    def _enhance_for_ocr(self, bgr: np.ndarray) -> np.ndarray:
        """Adaptive contrast + glare reduction → OCR-ready grayscale."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Glare reduction: inpaint specular highlights
        glare_mask = (gray >= self.glare_threshold).astype(np.uint8) * 255
        if np.count_nonzero(glare_mask) > 0:
            try:
                gray = cv2.inpaint(gray, glare_mask, 3, cv2.INPAINT_TELEA)
            except cv2.error:
                pass

        # Adaptive contrast
        enhanced = self._clahe.apply(gray)

        # Auto-gamma to normalise brightness across monitor themes
        mean = float(np.mean(enhanced))
        if mean > 1:
            gamma = np.log(0.5) / np.log(mean / 255.0 + 1e-6)
            gamma = float(np.clip(gamma, 0.4, 2.5))
            lut = np.array([
                ((i / 255.0) ** gamma) * 255 for i in range(256)
            ], dtype=np.uint8)
            enhanced = cv2.LUT(enhanced, lut)

        # Mild sharpening
        blur = cv2.GaussianBlur(enhanced, (0, 0), 3)
        enhanced = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)

        return enhanced
