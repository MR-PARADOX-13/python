"""Email alert system with SMTP, cooldown, retry, and test mode."""

from __future__ import annotations

import hashlib
import json
import os
import smtplib
import ssl
import time
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

from config import (
    ALERT_COOLDOWN_SECONDS,
    SENT_ALERTS_FILE,
    AppConfig,
    CRITICAL_THRESHOLDS,
)


class EmailAlertManager:
    """Sends critical-alert emails via SMTP with cooldown and retry."""

    def __init__(self, config: AppConfig, test_mode: bool = False):
        self.config = config
        self.test_mode = test_mode
        self._sent_keys: set[str] = set()
        self._last_sent: dict[str, float] = {}
        self._load_sent_keys()

    def _load_sent_keys(self) -> None:
        sent_path = Path(SENT_ALERTS_FILE)
        if sent_path.exists():
            try:
                self._sent_keys = set(json.loads(sent_path.read_text()))
            except (OSError, json.JSONDecodeError):
                self._sent_keys = set()

    def _save_sent_keys(self) -> None:
        sent_path = Path(SENT_ALERTS_FILE)
        sent_path.write_text(
            json.dumps(sorted(self._sent_keys), indent=2)
        )

    def _alert_key(self, patient_id: str, alerts: list[dict]) -> str:
        data = {"patient": patient_id, "alerts": sorted(
            (a.get("vital", ""), a.get("severity", "")) for a in alerts
        )}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def _cooldown_ok(self, key: str) -> bool:
        now = time.time()
        last = self._last_sent.get(key, 0)
        return (now - last) >= self.config.alert_cooldown_seconds

    def send_critical_alert(
        self,
        patient_id: str,
        abnormal_readings: list[dict],
        expected_ranges: dict,
        patient_presence: str,
        signal_quality: str,
        graph_paths: list[str] | None = None,
        report_path: str | None = None,
        recipient: str | None = None,
        force: bool = False,
    ) -> dict:
        """Send a critical alert email. Returns delivery result dict."""
        key = self._alert_key(patient_id, abnormal_readings)

        # Duplicate prevention
        if key in self._sent_keys and not force:
            return {"delivered": False, "reason": "duplicate_alert"}

        # Cooldown
        if not self._cooldown_ok(key) and not force:
            return {"delivered": False, "reason": "cooldown"}

        to_addr = recipient or self.config.email_recipient

        # Build email content
        subject = f"ICU CRITICAL ALERT - Patient {patient_id}"
        body = self._build_email_body(
            patient_id, abnormal_readings, expected_ranges,
            patient_presence, signal_quality,
        )

        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = self.config.email_sender
        message["To"] = to_addr
        message.set_content(body)

        delivered = False
        error_message: Optional[str] = None

        if self.test_mode:
            print(f"[TEST MODE] Would send email: {subject}")
            print(f"  To: {to_addr}")
            print(f"  Alerts: {[a.get('vital') for a in abnormal_readings]}")
            delivered = True
        else:
            delivered, error_message = self._smtp_send(message)

        if delivered:
            self._sent_keys.add(key)
            self._save_sent_keys()
            self._last_sent[key] = time.time()
        else:
            # Retry once
            time.sleep(2)
            delivered, error_message = self._smtp_send(message)
            if delivered:
                self._sent_keys.add(key)
                self._save_sent_keys()
                self._last_sent[key] = time.time()

        return {
            "delivered": delivered,
            "subject": subject,
            "error": error_message,
            "key": key,
        }

    def _smtp_send(self, message: EmailMessage) -> tuple[bool, Optional[str]]:
        if not self.config.email_sender or not self.config.email_recipient or not self.config.email_app_password:
            return False, "Missing SMTP credentials"

        try:
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL(
                self.config.email_smtp_host,
                self.config.email_smtp_port,
                timeout=20,
                context=context,
            ) as smtp:
                smtp.login(self.config.email_sender, self.config.email_app_password)
                smtp.send_message(message)
            return True, None
        except smtplib.SMTPAuthenticationError as exc:
            return False, f"SMTP authentication failed: {exc}"
        except smtplib.SMTPRecipientsRefused as exc:
            return False, f"Recipient refused: {exc}"
        except (smtplib.SMTPException, OSError, ssl.SSLError) as exc:
            return False, f"Email failed: {type(exc).__name__}: {exc}"

    def _build_email_body(
        self,
        patient_id: str,
        abnormal_readings: list[dict],
        expected_ranges: dict,
        patient_presence: str,
        signal_quality: str,
    ) -> str:
        from datetime import datetime, timezone

        lines = [
            "ICU CRITICAL ALERT",
            "RESEARCH/DEMO USE ONLY — NOT FOR CLINICAL DECISIONS",
            "Verify all readings with qualified medical personnel.",
            "",
            f"Patient ID: {patient_id}",
            f"Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}",
            f"Patient presence: {patient_presence}",
            f"Signal quality: {signal_quality}",
            "",
            "ABNORMAL VITAL SIGNS:",
        ]

        for reading in abnormal_readings:
            vital = reading.get("vital", "?")
            value = reading.get("value")
            threshold_type = reading.get("threshold_type", "?")
            threshold_value = reading.get("threshold_value", "?")
            severity = reading.get("severity", "?")
            unit = CRITICAL_THRESHOLDS.get(vital, {}).get("unit", "")
            expected = expected_ranges.get(vital, "N/A")
            lines.append(
                f"  {vital}: {value} {unit} ({threshold_type} {threshold_value} {unit}) "
                f"- Severity: {severity} - Expected: {expected}"
            )

        lines.extend([
            "",
            "Expected configured ranges:",
        ])
        for vital, rng in expected_ranges.items():
            unit = CRITICAL_THRESHOLDS.get(vital, {}).get("unit", "")
            lines.append(f"  {vital}: {rng} {unit}")

        lines.extend([
            "",
            "This is an automated alert from the ICU monitoring system.",
            "Human review is required before any clinical action.",
        ])

        return "\n".join(lines)

    def test_connection(self) -> dict:
        """Test SMTP connection without sending an alert."""
        if self.test_mode:
            return {"success": True, "message": "Test mode — SMTP not contacted"}

        if not self.config.email_sender or not self.config.email_app_password:
            return {"success": False, "message": "Missing SMTP credentials"}

        try:
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL(
                self.config.email_smtp_host,
                self.config.email_smtp_port,
                timeout=20,
                context=context,
            ) as smtp:
                smtp.login(self.config.email_sender, self.config.email_app_password)
            return {"success": True, "message": "SMTP connection successful"}
        except Exception as exc:
            return {"success": False, "message": str(exc)}
