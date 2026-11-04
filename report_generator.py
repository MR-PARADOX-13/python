"""PDF monitoring report generation using matplotlib (no extra dependency)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

from config import REPORT_DIR


class ReportGenerator:
    """Generates a comprehensive PDF monitoring report."""

    def __init__(self, output_dir: Path = REPORT_DIR):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(
        self,
        patient_id: str,
        session_id: str,
        summary: dict,
        graph_paths: list[Path],
    ) -> Path:
        """Build a multi-page PDF report."""
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        pdf_path = self.output_dir / f"report_{patient_id}_{session_id}_{ts_str}.pdf"

        with PdfPages(pdf_path) as pdf:
            # Page 1: Summary
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.5, 0.95, f"ICU Monitoring Report — Patient {patient_id}",
                     ha="center", fontsize=16, fontweight="bold")
            fig.text(0.5, 0.90, f"Session: {session_id}", ha="center", fontsize=12)
            fig.text(0.5, 0.87,
                     f"Generated: {datetime.now(timezone.utc).isoformat()}",
                     ha="center", fontsize=10)

            y = 0.82
            lines = [
                ("Monitoring duration:", summary.get("duration", "N/A")),
                ("Total readings:", str(summary.get("total_readings", 0))),
                ("Start time:", summary.get("start_time", "N/A")),
                ("End time:", summary.get("end_time", "N/A")),
                ("", ""),
                ("Vital sign summaries:", ""),
            ]
            for label, val in lines:
                fig.text(0.08, y, f"{label} {val}", fontsize=10,
                         fontweight="bold" if val == "" else "normal")
                y -= 0.04

            # Vital sign min/max/avg
            vs_summaries = summary.get("vital_summaries", [])
            if vs_summaries:
                fig.text(0.08, y, "Vital Sign | Min | Max | Avg", fontsize=10,
                         fontweight="bold")
                y -= 0.035
                for vs in vs_summaries:
                    fig.text(0.08, y,
                             f"{vs.get('vital','?')} | {vs.get('min','?')} | {vs.get('max','?')} | {vs.get('avg','?')}",
                             fontsize=9)
                    y -= 0.03

            y -= 0.02
            fig.text(0.08, y, "Abnormal Events:", fontsize=10, fontweight="bold")
            y -= 0.03
            events = summary.get("abnormal_events", [])
            if events:
                for ev in events:
                    fig.text(0.08, y,
                             f"{ev.get('vital_name','?')}: {ev.get('value','?')} "
                             f"({ev.get('threshold_type','?')} {ev.get('severity','?')})",
                             fontsize=9)
                    y -= 0.025
            else:
                fig.text(0.08, y, "  None recorded", fontsize=9)
                y -= 0.025

            y -= 0.02
            fig.text(0.08, y, "Email Alerts:", fontsize=10, fontweight="bold")
            y -= 0.03
            email_stats = summary.get("email_stats", {})
            fig.text(0.08, y,
                     f"Total: {email_stats.get('total_emails', 0)}, "
                     f"Delivered: {email_stats.get('delivered', 0)}",
                     fontsize=9)

            fig.text(0.08, 0.05,
                     "Research/demo use only. Not for clinical decisions. "
                     "Verify all readings with qualified medical personnel.",
                     fontsize=8, style="italic", color="gray")
            pdf.savefig(fig)
            plt.close(fig)

            # Pages 2+: Graphs
            for graph_path in graph_paths:
                if graph_path.exists():
                    fig = plt.figure(figsize=(8.5, 11))
                    img = plt.imread(str(graph_path))
                    plt.imshow(img)
                    plt.axis("off")
                    pdf.savefig(fig)
                    plt.close(fig)

        return pdf_path
