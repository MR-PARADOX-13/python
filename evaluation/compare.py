"""Reproducible evaluation script: compare camera estimates vs reference data.

Usage:
    python -m evaluation.compare --camera csv_file --reference csv_file

Reads two CSV files with columns: timestamp, HR, RR (and optionally SPO2,
TEMP_C, BP_SYS, BP_DIA). Camera values may be None/empty for invalid reads.
Writes a JSON report with MAE, RMSE, MAPE, correlation, Bland–Altman.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from evaluation.metrics import compare_all, paper_comparison_targets


def _load_csv(path: Path) -> dict[str, list]:
    """Load a CSV with columns timestamp, HR, RR, ... Returns {vital: [values]}."""
    data: dict[str, list] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for col in reader.fieldnames or []:
                if col == "timestamp":
                    continue
                val = row.get(col, "").strip()
                if val == "" or val.lower() in ("none", "nan", "null"):
                    data.setdefault(col, []).append(None)
                else:
                    try:
                        data.setdefault(col, []).append(float(val))
                    except ValueError:
                        data.setdefault(col, []).append(None)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare camera estimates vs reference vital signs.")
    parser.add_argument("--camera", required=True,
                        help="CSV file with camera estimates")
    parser.add_argument("--reference", required=True,
                        help="CSV file with reference measurements")
    parser.add_argument("--output", default="evaluation_report.json",
                        help="Output JSON report path")
    parser.add_argument("--vitals", default="HR,RR",
                        help="Comma-separated vital names to compare")
    args = parser.parse_args()

    camera = _load_csv(Path(args.camera))
    reference = _load_csv(Path(args.reference))
    vitals = [v.strip() for v in args.vitals.split(",")]

    results = compare_all(camera, reference, vitals=vitals)
    targets = paper_comparison_targets()

    report = {
        "camera_file": args.camera,
        "reference_file": args.reference,
        "paper_targets_note": (
            "Paper-reported MAE targets are comparison targets only, "
            "not acceptance claims for this system."
        ),
        "paper_targets": targets,
        "results": [],
    }

    for r in results:
        entry = {
            "vital": r.vital,
            "n_pairs": r.n_pairs,
            "mae": r.mae,
            "rmse": r.rmse,
            "mape": r.mape,
            "correlation": r.correlation,
            "bland_altman": {
                "mean_diff": r.bland_altman_mean_diff,
                "std_diff": r.bland_altman_std_diff,
                "loa_lower": r.bland_altman_loa_lower,
                "loa_upper": r.bland_altman_loa_upper,
            },
            "valid_percentage": r.valid_percentage,
            "camera_valid_count": r.camera_valid_count,
            "reference_valid_count": r.reference_valid_count,
        }
        # Compare against paper targets if available
        if r.vital in targets:
            target = targets[r.vital]
            if r.mae is not None:
                # Find nearest target
                for key, val in target.items():
                    entry[f"paper_target_{key}"] = val
                    entry[f"vs_paper_target_{key}"] = (
                        f"{r.mae:.2f} vs {val:.2f} (paper)"
                    )
        report["results"].append(entry)

    output_path = Path(args.output)
    output_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
