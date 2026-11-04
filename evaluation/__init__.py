"""Research evaluation framework for camera-based vital-sign estimation."""

from evaluation.metrics import (
    ComparisonResult,
    compare_vital,
    compare_all,
    mae,
    rmse,
    mape,
    correlation,
    bland_altman,
    paper_comparison_targets,
)

__all__ = [
    "ComparisonResult",
    "compare_vital",
    "compare_all",
    "mae",
    "rmse",
    "mape",
    "correlation",
    "bland_altman",
    "paper_comparison_targets",
]
