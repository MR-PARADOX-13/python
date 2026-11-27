"""Dense optical flow for motion signal extraction.

Implements Farneback dense optical flow for:
- Respiratory motion (vertical flow in chest/abdomen region)
- Per-patch motion vectors for DIS signal extraction
- Frame-level motion intensity for quality rejection

Used by:
- REstimator (chest vertical motion → RR)
- process_dis() (per-patch motion vectors → motion subtraction)
- SignalQualityAnalyzer (frame-level motion → quality gate)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


@dataclass
class MotionResult:
    """Dense optical flow result for one frame transition."""
    vertical_motion: float = 0.0        # mean dy over region (pixels/frame)
    horizontal_motion: float = 0.0      # mean dx over region
    motion_magnitude: float = 0.0       # mean |flow| over region
    motion_std: float = 0.0             # std of |flow| (non-uniformity)
    flow_field: Optional[np.ndarray] = None  # (H, W, 2) full flow if requested
    valid: bool = False


@dataclass
class PatchMotionResult:
    """Motion summary for a single spatial patch."""
    patch_id: str
    vertical_motion: float = 0.0
    horizontal_motion: float = 0.0
    temporal_derivative: float = 0.0    # mean frame difference in patch
    motion_magnitude: float = 0.0
    valid: bool = False


class MotionExtractor:
    """Dense optical flow extractor using Farneback algorithm.

    Parameters
    ----------
    pyr_scale:
        Pyramid scale factor (<1). 0.5 = classic pyramid.
    levels:
        Number of pyramid levels.
    winsize:
        Averaging window size. Larger = more robust, less detail.
    iterations:
        Iterations at each pyramid level.
    poly_n:
        Polynomial expansion neighborhood size (5 or 7).
    poly_sigma:
        Gaussian std for polynomial expansion.
    return_flow_field:
        If True, include the full (H, W, 2) flow array in results.
    """

    def __init__(
        self,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.1,
        return_flow_field: bool = False,
    ):
        self.pyr_scale = pyr_scale
        self.levels = levels
        self.winsize = winsize
        self.iterations = iterations
        self.poly_n = poly_n
        self.poly_sigma = poly_sigma
        self.return_flow_field = return_flow_field
        self._prev_gray: Optional[np.ndarray] = None

    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def _flow_in_region(
        self,
        flow: np.ndarray,
        bbox: Optional[tuple[int, int, int, int]],
        frame_shape: tuple[int, int],
    ) -> tuple[float, float, float, float]:
        """Extract mean dx, dy, magnitude, std over a bounding-box region."""
        h, w = frame_shape
        if bbox is not None:
            x, y, bw, bh = bbox
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            bw = max(1, min(bw, w - x))
            bh = max(1, min(bh, h - y))
            region = flow[y:y + bh, x:x + bw]
        else:
            region = flow

        if region.size == 0:
            return 0.0, 0.0, 0.0, 0.0

        dx = float(np.mean(region[:, :, 0]))
        dy = float(np.mean(region[:, :, 1]))
        mag = float(np.mean(np.sqrt(region[:, :, 0] ** 2 + region[:, :, 1] ** 2)))
        std = float(np.std(np.sqrt(region[:, :, 0] ** 2 + region[:, :, 1] ** 2)))
        return dx, dy, mag, std

    def update(
        self,
        frame: np.ndarray,
        region_bbox: Optional[tuple[int, int, int, int]] = None,
    ) -> MotionResult:
        """Compute optical flow from the previous frame to this frame.

        Call once per captured frame. The first call returns invalid (no
        previous frame). Subsequent calls return valid flow.

        Parameters
        ----------
        frame:
            Current BGR (or grayscale) frame.
        region_bbox:
            (x, y, w, h) region to summarize flow over. None = whole frame.

        Returns
        -------
        MotionResult with vertical/horizontal motion and magnitude.
        """
        gray = self._to_gray(frame)
        h, w = gray.shape

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray.copy()
            return MotionResult(valid=False)

        try:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray, gray, None,
                self.pyr_scale, self.levels, self.winsize,
                self.iterations, self.poly_n, self.poly_sigma,
                0,
            )
        except cv2.error:
            self._prev_gray = gray.copy()
            return MotionResult(valid=False)

        self._prev_gray = gray.copy()

        dx, dy, mag, std = self._flow_in_region(flow, region_bbox, (h, w))

        return MotionResult(
            vertical_motion=dy,
            horizontal_motion=dx,
            motion_magnitude=mag,
            motion_std=std,
            flow_field=flow if self.return_flow_field else None,
            valid=True,
        )

    def extract_patch_motion(
        self,
        flow: np.ndarray,
        patch_id: str,
        bbox: tuple[int, int, int, int],
        prev_frame: Optional[np.ndarray],
        curr_frame: Optional[np.ndarray],
        frame_shape: tuple[int, int],
    ) -> PatchMotionResult:
        """Extract motion summary for a single patch from an already-computed flow."""
        x, y, pw, ph = bbox
        h, w = frame_shape
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        pw = max(1, min(pw, w - x))
        ph = max(1, min(ph, h - y))

        dx, dy, mag, _ = self._flow_in_region(flow, (x, y, pw, ph), (h, w))

        # Temporal derivative: mean absolute frame difference in patch
        temporal_deriv = 0.0
        if prev_frame is not None and curr_frame is not None:
            try:
                p_prev = self._to_gray(prev_frame)[y:y + ph, x:x + pw]
                p_curr = self._to_gray(curr_frame)[y:y + ph, x:x + pw]
                if p_prev.shape == p_curr.shape and p_prev.size > 0:
                    temporal_deriv = float(np.mean(np.abs(p_curr.astype(float) - p_prev.astype(float)))) / 255.0
            except Exception:
                pass

        return PatchMotionResult(
            patch_id=patch_id,
            vertical_motion=dy,
            horizontal_motion=dx,
            temporal_derivative=temporal_deriv,
            motion_magnitude=mag,
            valid=True,
        )

    def reset(self) -> None:
        """Clear the previous frame buffer (call on session start/stop)."""
        self._prev_gray = None

    def frame_motion_intensity(self, flow: np.ndarray) -> float:
        """Return overall frame motion intensity (mean flow magnitude).

        Used for 2σ motion-rejection criterion: reject measurements when
        motion_intensity > mean + 2*std of the session's motion history.
        """
        if flow is None or flow.size == 0:
            return 0.0
        return float(np.mean(np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)))
