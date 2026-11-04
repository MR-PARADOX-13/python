"""Automatic graph generation for vital-sign monitoring.

Generates per-vital sign history graphs and a combined monitoring graph.
Abnormal periods are shown in red, normal in blue, with critical thresholds
as dashed lines. Unreliable signal periods are highlighted.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from config import CRITICAL_THRESHOLDS, GRAPH_DIR, VITAL_UNITS


class GraphGenerator:
    """Generates and saves vital-sign monitoring graphs."""

    def __init__(self, output_dir: Path = GRAPH_DIR):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _plot_vital(
        self,
        ax,
        timestamps: list[datetime],
        values: list[float | None],
        vital: str,
        abnormal_mask: Optional[list[bool]] = None,
        unreliable_mask: Optional[list[bool]] = None,
    ) -> None:
        thr = CRITICAL_THRESHOLDS.get(vital, {})
        unit = VITAL_UNITS.get(vital, "")

        valid = [(t, v) for t, v in zip(timestamps, values) if v is not None]
        if not valid:
            ax.set_title(f"{vital} — no data")
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                    ha="center", va="center")
            return

        ts, vals = zip(*valid)
        ax.plot(ts, vals, color="blue", linewidth=1.5, label=f"{vital} ({unit})", alpha=0.8)

        if abnormal_mask is not None:
            abn_ts = [t for t, a in zip(timestamps, abnormal_mask) if a]
            abn_vals = [v for t, v, a in zip(timestamps, values, abnormal_mask) if a and v is not None]
            if abn_vals:
                ax.scatter(abn_ts, abn_vals, color="red", s=30, zorder=5, label="Abnormal")

        if unreliable_mask is not None:
            unrel_ts = [t for t, u in zip(timestamps, unreliable_mask) if u]
            ax.axvspan(min(unrel_ts) if unrel_ts else ts[0],
                       max(unrel_ts) if unrel_ts else ts[-1],
                       color="yellow", alpha=0.2, label="Unreliable signal")

        # Threshold lines
        low = thr.get("low")
        high = thr.get("high")
        if low is not None:
            ax.axhline(low, color="red", linestyle="--", alpha=0.6,
                       label=f"Low threshold ({low})")
        if high is not None:
            ax.axhline(high, color="red", linestyle="--", alpha=0.6,
                       label=f"High threshold ({high})")

        ax.set_ylabel(f"{vital} ({unit})")
        ax.set_xlabel("Time")
        ax.set_title(f"{vital} History")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        ax.tick_params(axis="x", rotation=45)

    def generate_vital_graph(
        self,
        patient_id: str,
        timestamps: list[datetime],
        values: list[float | None],
        vital: str,
        abnormal_mask: Optional[list[bool]] = None,
        unreliable_mask: Optional[list[bool]] = None,
    ) -> Path:
        """Generate a single vital-sign history graph."""
        fig, ax = plt.subplots(figsize=(10, 4))
        self._plot_vital(ax, timestamps, values, vital, abnormal_mask, unreliable_mask)
        fig.suptitle(f"Patient {patient_id} — {vital} Monitoring", fontsize=12)
        fig.tight_layout()

        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"{patient_id}_{vital.lower()}_{ts_str}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def generate_combined_graph(
        self,
        patient_id: str,
        sessions: dict[str, dict],
    ) -> Path:
        """Generate a combined 2x3 vital-sign graph.

        sessions: {vital_name: {"timestamps": [...], "values": [...],
          "abnormal_mask": [...], "unreliable_mask": [...]}}
        """
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        axes = axes.flatten()

        vitals = ["HR", "SPO2", "RR", "TEMP_C", "BP_SYS", "BP_DIA"]
        for idx, vital in enumerate(vitals):
            ax = axes[idx]
            data = sessions.get(vital, {})
            ts = data.get("timestamps", [])
            vals = data.get("values", [])
            abn = data.get("abnormal_mask")
            unrel = data.get("unreliable_mask")
            self._plot_vital(ax, ts, vals, vital, abn, unrel)

        # Remove unused 6th subplot if only 5 vitals
        if len(vitals) < 6:
            fig.delaxes(axes[5])

        fig.suptitle(f"Patient {patient_id} — Combined Vital Signs Monitoring", fontsize=14)
        fig.tight_layout()

        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"{patient_id}_combined_{ts_str}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def generate_event_timeline(
        self,
        patient_id: str,
        events: list[dict],
    ) -> Path:
        """Generate an abnormal-event timeline graph."""
        fig, ax = plt.subplots(figsize=(10, 3))

        if not events:
            ax.text(0.5, 0.5, "No abnormal events", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_title("Abnormal Event Timeline")
        else:
            times = [e["timestamp"] for e in events]
            levels = [e.get("level", 1) for e in events]
            labels = [f"{e.get('vital', '?')}: {e.get('value', '?')}" for e in events]

            ax.scatter(times, levels, c="red", s=50, zorder=5)
            for t, lvl, lbl in zip(times, levels, labels):
                ax.annotate(lbl, (t, lvl), xytext=(0, 8),
                            textcoords="offset points", ha="center",
                            fontsize=7, rotation=45)

            ax.set_yticks([])
            ax.set_xlabel("Time")
            ax.set_title("Abnormal Event Timeline")
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

        fig.tight_layout()
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"{patient_id}_events_{ts_str}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path
