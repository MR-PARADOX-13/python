"""Centralized configuration for the ICU monitoring system."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"
OUT_DIR = PROJECT_DIR / "monitor_output"
GRAPH_DIR = OUT_DIR / "graphs"
REPORT_DIR = OUT_DIR / "reports"
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"

DB_PATH = OUT_DIR / "icu_monitor.db"
SENT_ALERTS_FILE = OUT_DIR / ".sent_alerts.json"

DEFAULT_PATIENT_ID = "PATIENT-001"
DEFAULT_BED_ID = "BED-1"

# Critical thresholds from the reference paper (Section V.C)
CRITICAL_THRESHOLDS = {
    "HR": {"low": 50.0, "high": 120.0, "unit": "bpm"},
    "RR": {"low": 8.0, "high": 30.0, "unit": "breaths/min"},
    "SPO2": {"low": 92.0, "high": None, "unit": "%"},
    "TEMP_C": {"low": 35.0, "high": 39.0, "unit": "°C"},
    "BP_SYS": {"low": None, "high": 180.0, "unit": "mmHg"},
    "BP_DIA": {"low": None, "high": 120.0, "unit": "mmHg"},
}

# Technical plausibility limits (reject impossible OCR/camera values)
TECHNICAL_LIMITS = {
    "HR": (1.0, 300.0),
    "SPO2": (1.0, 100.0),
    "TEMP_C": (25.0, 45.0),
    "RR": (1.0, 100.0),
    "BP_SYS": (1.0, 300.0),
    "BP_DIA": (1.0, 200.0),
}

REQUIRED_VITALS = ("HR", "SPO2", "RR", "TEMP_C", "BP_SYS", "BP_DIA")

VITAL_UNITS = {
    "HR": "bpm",
    "SPO2": "%",
    "RR": "breaths/min",
    "TEMP_C": "°C",
    "BP_SYS": "mmHg",
    "BP_DIA": "mmHg",
}

# Alert persistence: how many consecutive abnormal readings before alert
PERSISTENCE_FRAMES = {
    "HR": 3,
    "RR": 3,
    "SPO2": 3,
    "TEMP_C": 3,
    "BP_SYS": 3,
    "BP_DIA": 3,
}

# Alert cooldown in seconds (avoid duplicate emails)
ALERT_COOLDOWN_SECONDS = 60

# Signal quality thresholds
MIN_SIGNAL_QUALITY = 0.5
MAX_MOTION_INTENSITY = 2.0  # std dev multiplier for outlier rejection

# Camera acquisition settings
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# Camera operating modes (paper-inspired)
CAMERA_MODE_NEAR_FOCUS = "near_focus"
CAMERA_MODE_FAR_FOCUS = "far_focus"
DEFAULT_CAMERA_MODE = CAMERA_MODE_NEAR_FOCUS

# Logging
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"


def setup_logging(level: str | None = None) -> None:
    """Configure root logging for the application."""
    log_level = getattr(logging, (level or LOG_LEVEL), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format=LOG_FORMAT,
    )


def load_env() -> None:
    """Load KEY=VALUE settings from .env into os.environ."""
    if not ENV_FILE.exists():
        return
    for raw_line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class AppConfig:
    patient_id: str = DEFAULT_PATIENT_ID
    bed_id: str = DEFAULT_BED_ID
    camera_index: int = 0
    enable_email: bool = False
    email_smtp_host: str = "smtp.gmail.com"
    email_smtp_port: int = 465
    email_sender: str = ""
    email_recipient: str = ""
    email_app_password: str = ""
    bed_region: tuple[int, int, int, int] | None = None  # x, y, w, h
    min_signal_quality: float = MIN_SIGNAL_QUALITY
    alert_cooldown_seconds: int = ALERT_COOLDOWN_SECONDS
    persistence_frames: dict = field(default_factory=lambda: dict(PERSISTENCE_FRAMES))
    camera_width: int = CAMERA_WIDTH
    camera_height: int = CAMERA_HEIGHT
    camera_fps: int = CAMERA_FPS
    camera_mode: str = DEFAULT_CAMERA_MODE
    startup_recipient: Optional[str] = None

    @classmethod
    def from_env(cls) -> "AppConfig":
        load_env()
        return cls(
            patient_id=os.environ.get("PATIENT_ID", DEFAULT_PATIENT_ID),
            bed_id=os.environ.get("BED_ID", DEFAULT_BED_ID),
            camera_index=int(os.environ.get("CAMERA_INDEX", "0")),
            enable_email=os.environ.get("ALLOW_AUTOMATIC_EMAIL", "false").lower() == "true",
            email_sender=os.environ.get("GMAIL_ADDRESS", ""),
            email_recipient=os.environ.get("ALERT_RECIPIENT", ""),
            email_app_password=os.environ.get("GMAIL_APP_PASSWORD", ""),
            alert_cooldown_seconds=int(
                os.environ.get("ALERT_COOLDOWN_SECONDS", str(ALERT_COOLDOWN_SECONDS))
            ),
        )


def ensure_dirs() -> None:
    """Create output directories if they don't exist."""
    for d in (OUT_DIR, GRAPH_DIR, REPORT_DIR, DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)
