"""Research evaluation framework for camera-based vital-sign estimation.

Provides MAE, RMSE, MAPE, Bland–Altman analysis, correlation analysis,
and reference-data comparison. All metrics are computed from synchronised
camera estimates and reference measurements (e.g. from a medical monitor).

Never uses OCR-extracted values from the same monitor as independent ground
truth for validating camera estimates without documenting that limitation.
Does not claim the paper's reported accuracy; paper results are comparison
targets only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ComparisonResult:
    """Result of comparing camera estimates against reference data."""
    vital: str
    n_pairs: int
    mae: Optional[float] = None
    rmse: Optional[float] = None
    mape: Optional[float] = None
    correlation: Optional[float] = None
    bland_altman_mean_diff: Optional[float] = None
    bland_altman_std_diff: Optional[float] = None
    bland_altman_loa_lower: Optional[float] = None
    bland_altman_loa_upper: Optional[float] = None
    valid_percentage: float = 0.0
    camera_valid_count: int = 0
    reference_valid_count: int = 0


def _valid_pairs(
    camera: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pairs where both camera and reference are finite and non-None."""
    cam = np.asarray(camera, dtype=float)
    ref = np.asarray(reference, dtype=float)
    mask = np.isfinite(cam) & np.isfinite(ref)
    return cam[mask], ref[mask]


def mae(camera: np.ndarray, reference: np.ndarray) -> Optional[float]:
    """Mean Absolute Error."""
    cam, ref = _valid_pairs(camera, reference)
    if len(cam) == 0:
        return None
    return float(np.mean(np.abs(cam - ref)))


def rmse(camera: np.ndarray, reference: np.ndarray) -> Optional[float]:
    """Root Mean Square Error."""
    cam, ref = _valid_pairs(camera, reference)
    if len(cam) == 0:
        return None
    return float(np.sqrt(np.mean((cam - ref) ** 2)))


def mape(camera: np.ndarray, reference: np.ndarray) -> Optional[float]:
    """Mean Absolute Percentage Error (reference must be non-zero)."""
    cam, ref = _valid_pairs(camera, reference)
    mask = ref != 0
    cam = cam[mask]
    ref = ref[mask]
    if len(cam) == 0:
        return None
    return float(np.mean(np.abs((cam - ref) / ref)) * 100.0)


def correlation(camera: np.ndarray, reference: np.ndarray) -> Optional[float]:
    """Pearson correlation coefficient."""
    cam, ref = _valid_pairs(camera, reference)
    if len(cam) < 2:
        return None
    c_std = np.std(cam)
    r_std = np.std(ref)
    if c_std == 0 or r_std == 0:
        return None
    return float(np.corrcoef(cam, ref)[0, 1])


def bland_altman(
    camera: np.ndarray,
    reference: np.ndarray,
) -> dict[str, Optional[float]]:
    """Bland–Altman analysis: mean difference, SD, limits of agreement.

    Returns dict with keys: mean_diff, std_diff, loa_lower, loa_upper.
    """
    cam, ref = _valid_pairs(camera, reference)
    result = {
        "mean_diff": None,
        "std_diff": None,
        "loa_lower": None,
        "loa_upper": None,
    }
    if len(cam) == 0:
        return result
    diff = cam - ref
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff))
    result["mean_diff"] = mean_diff
    result["std_diff"] = std_diff
    result["loa_lower"] = float(mean_diff - 1.96 * std_diff)
    result["loa_upper"] = float(mean_diff + 1.96 * std_diff)
    return result


def compare_vital(
    vital: str,
    camera_values: list[Optional[float]],
    reference_values: list[Optional[float]],
) -> ComparisonResult:
    """Compare camera estimates against reference values for one vital.

    Parameters
    ----------
    vital:
        Name of the vital sign ("HR", "RR", etc.).
    camera_values:
        Camera-derived estimates (None for invalid/missing).
    reference_values:
        Reference measurements (None for missing).

    Returns
    -------
    ComparisonResult with MAE, RMSE, MAPE, correlation, Bland–Altman.
    """
    cam = np.asarray([v if v is not None else np.nan for v in camera_values],
                     dtype=float)
    ref = np.asarray([v if v is not None else np.nan for v in reference_values],
                     dtype=float)

    cam_valid = int(np.count_nonzero(np.isfinite(cam)))
    ref_valid = int(np.count_nonzero(np.isfinite(ref)))
    n_pairs = int(np.count_nonzero(np.isfinite(cam) & np.isfinite(ref)))
    valid_pct = (n_pairs / len(cam) * 100.0) if len(cam) > 0 else 0.0

    ba = bland_altman(cam, ref)

    return ComparisonResult(
        vital=vital,
        n_pairs=n_pairs,
        mae=mae(cam, ref),
        rmse=rmse(cam, ref),
        mape=mape(cam, ref),
        correlation=correlation(cam, ref),
        bland_altman_mean_diff=ba["mean_diff"],
        bland_altman_std_diff=ba["std_diff"],
        bland_altman_loa_lower=ba["loa_lower"],
        bland_altman_loa_upper=ba["loa_upper"],
        valid_percentage=valid_pct,
        camera_valid_count=cam_valid,
        reference_valid_count=ref_valid,
    )


def compare_all(
    camera: dict[str, list[Optional[float]]],
    reference: dict[str, list[Optional[float]]],
    vitals: Optional[list[str]] = None,
) -> list[ComparisonResult]:
    """Compare multiple vitals at once.

    Parameters
    ----------
    camera:
        {vital: [camera estimates]}.
    reference:
        {vital: [reference values]}.
    vitals:
        List of vital names to compare. Defaults to HR and RR.

    Returns
    -------
    List of ComparisonResult, one per vital.
    """
    if vitals is None:
        vitals = ["HR", "RR"]
    results = []
    for vital in vitals:
        cam_vals = camera.get(vital, [])
        ref_vals = reference.get(vital, [])
        results.append(compare_vital(vital, cam_vals, ref_vals))
    return results


def paper_comparison_targets() -> dict[str, dict[str, float]]:
    """Return the IEEE paper's reported MAE targets (comparison only).

    These are paper-reported results, NOT acceptance claims for this system.
    """
    return {
        "HR": {
            "far_focus_mae_bpm": 1.3,
            "near_focus_mae_bpm": 1.0,
        },
        "RR": {
            "far_focus_mae_brpm": 0.7,
            "near_focus_mae_brpm": 1.8,
        },
    }
