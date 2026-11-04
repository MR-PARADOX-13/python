"""Centralized timestamped data recording using SQLite."""

from __future__ import annotations

import csv
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DB_PATH, DATA_DIR, ensure_dirs


class PatientDataManager:
    """Append-only recording of monitoring data and events."""

    def __init__(self, db_path: Path = DB_PATH, csv_dir: Path = DATA_DIR):
        ensure_dirs()
        self.db_path = db_path
        self.csv_dir = csv_dir
        self.csv_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._session_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vital_signs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    hr REAL, spo2 REAL, rr REAL, temp_c REAL,
                    bp_sys REAL, bp_dia REAL,
                    signal_quality REAL,
                    patient_presence TEXT,
                    camera_status TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS abnormal_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    vital_name TEXT NOT NULL,
                    value REAL,
                    threshold_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    acknowledged INTEGER DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS email_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    delivered INTEGER NOT NULL,
                    error_message TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS camera_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details TEXT
                )
                """
            )
            conn.commit()

    @property
    def session_id(self) -> str:
        return self._session_id

    def record_vital(
        self,
        patient_id: str,
        readings: dict[str, float | None],
        signal_quality: float,
        patient_presence: str,
        camera_status: str,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO vital_signs
                (timestamp, session_id, patient_id, hr, spo2, rr, temp_c,
                 bp_sys, bp_dia, signal_quality, patient_presence, camera_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    self._session_id,
                    patient_id,
                    readings.get("HR"),
                    readings.get("SPO2"),
                    readings.get("RR"),
                    readings.get("TEMP_C"),
                    readings.get("BP_SYS"),
                    readings.get("BP_DIA"),
                    signal_quality,
                    patient_presence,
                    camera_status,
                ),
            )
            conn.commit()
        # Also append to CSV for portability
        csv_path = self.csv_dir / f"vitals_{self._session_id}.csv"
        header = [
            "timestamp", "session_id", "patient_id", "hr", "spo2", "rr", "temp_c",
            "bp_sys", "bp_dia", "signal_quality", "patient_presence", "camera_status",
        ]
        row = [
            ts, self._session_id, patient_id,
            readings.get("HR"), readings.get("SPO2"), readings.get("RR"),
            readings.get("TEMP_C"), readings.get("BP_SYS"), readings.get("BP_DIA"),
            signal_quality, patient_presence, camera_status,
        ]
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(header)
            writer.writerow(row)

    def record_abnormal_event(
        self,
        patient_id: str,
        vital_name: str,
        value: float | None,
        threshold_type: str,
        severity: str,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO abnormal_events
                (timestamp, session_id, patient_id, vital_name, value,
                 threshold_type, severity)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, self._session_id, patient_id, vital_name, value,
                 threshold_type, severity),
            )
            conn.commit()

    def record_email_alert(
        self,
        patient_id: str,
        subject: str,
        delivered: bool,
        error_message: str | None = None,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO email_alerts
                (timestamp, session_id, patient_id, subject, delivered, error_message)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, self._session_id, patient_id, subject,
                 int(delivered), error_message),
            )
            conn.commit()

    def record_camera_event(self, event_type: str, details: str | None = None) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO camera_events (timestamp, session_id, event_type, details)
                VALUES (?, ?, ?, ?)
                """,
                (ts, self._session_id, event_type, details),
            )
            conn.commit()

    def get_session_summary(self) -> dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                """
                SELECT COUNT(*) as total_readings,
                       MIN(timestamp) as start_time,
                       MAX(timestamp) as end_time
                FROM vital_signs WHERE session_id = ?
                """, (self._session_id,))
            row = cur.fetchone()
            summary = dict(row) if row else {}

            cur = conn.execute(
                """
                SELECT vital_name, COUNT(*) as count, MIN(value) as min_val,
                       MAX(value) as max_val, AVG(value) as avg_val
                FROM abnormal_events WHERE session_id = ?
                GROUP BY vital_name
                """, (self._session_id,))
            summary["abnormal_events"] = [dict(r) for r in cur.fetchall()]

            cur = conn.execute(
                """
                SELECT COUNT(*) as total_emails, SUM(delivered) as delivered
                FROM email_alerts WHERE session_id = ?
                """, (self._session_id,))
            row = cur.fetchone()
            summary["email_stats"] = dict(row) if row else {}

            cur = conn.execute(
                """
                SELECT event_type, COUNT(*) as count
                FROM camera_events WHERE session_id = ?
                GROUP BY event_type
                """, (self._session_id,))
            summary["camera_events"] = [dict(r) for r in cur.fetchall()]

        return summary
