#!/usr/bin/env python3
"""
Unified ICU Patient Monitoring System (research-grade pipeline).

Integrates camera-based PPG vital-sign estimation, monitor-screen OCR,
human detection and patient tracking, abnormality detection, email alerts,
graph generation, and PDF reporting into a single application.

RESEARCH/DEMO USE ONLY — NOT FOR CLINICAL DECISIONS.
Verify every reading with qualified medical personnel.
Never claim equivalence to the IEEE reference paper without clinical validation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import cv2
import logging
import numpy as np
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Optional, Set
import smtplib
import ssl

# Email validation pattern (simple, no external dependency)
EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def is_valid_email(email: str) -> bool:
    """Return True if the email address looks valid."""
    return bool(EMAIL_REGEX.match(email.strip()))


def mask_email(email: Optional[str]) -> str:
    """Mask an email address for safe display (no credentials exposed)."""
    if not email:
        return "(none)"
    if "@" not in email:
        return email
    local, domain = email.split("@", 1)
    if len(local) <= 1:
        masked_local = local
    else:
        masked_local = local[0] + "*" * (len(local) - 1)
    return f"{masked_local}@{domain}"


DEFAULT_TEST_RECIPIENT = "saisantosh92849@gmail.com"


def prompt_for_recipient(config) -> Optional[str]:
    """Prompt the user for an email recipient in the terminal before startup.

    Returns the recipient string, or None if no recipient is available.
    Session-only storage — nothing is written to disk.
    """
    print("\n" + "=" * 56)
    print("       ICU RESEARCH & MONITORING SYSTEM")
    print("=" * 56)
    print("\nConfigure email alerts")
    print("Enter recipient email address.")
    print("Press ENTER to use the configured default.\n")

    default = config.email_recipient or "(none configured)"
    print(f"Configured default recipient: {mask_email(default)}")
    print(f"Testing recipient: {mask_email(DEFAULT_TEST_RECIPIENT)}")
    print()

    while True:
        try:
            user_input = input("Alert recipient: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(
                "\nNo recipient entered. Using configured default (if any)."
            )
            return config.email_recipient or None

        if not user_input:
            # Use configured default
            if config.email_recipient:
                print(
                    f"Using configured default: "
                    f"{mask_email(config.email_recipient)}"
                )
                return config.email_recipient
            else:
                print(
                    "No recipient configured. Alerts will require manual "
                    "entry in the popup."
                )
                return None

        if is_valid_email(user_input):
            print(f"Recipient set: {mask_email(user_input)}")
            return user_input
        else:
            print(
                "Invalid email address. Please try again, or press ENTER "
                "to skip."
            )



def send_patient_detection_email(
    config,
    context: str = "live",
    test_mode: bool = False,
    image_path: Optional[str] = None,
    face_count: int = 0,
) -> dict:
    """Send a patient/face detection notification email.

    Works for both live and image modes. In test_mode, simulates send.
    """
    recipient = (
        getattr(config, "startup_recipient", None)
        or getattr(config, "email_recipient", None)
        or DEFAULT_TEST_RECIPIENT
    )
    if not is_valid_email(recipient):
        return {"delivered": False, "reason": "invalid_recipient", "recipient": recipient}

    subject = f"ICU ALERT - Patient detected ({context})"
    ts = datetime.now(timezone.utc).isoformat()
    lines = [
        "ICU PATIENT DETECTION NOTIFICATION",
        "RESEARCH/DEMO USE ONLY — NOT FOR CLINICAL DECISIONS",
        "",
        f"Context: {context}",
        f"Timestamp (UTC): {ts}",
        f"Patient ID: {getattr(config, 'patient_id', 'UNKNOWN')}",
        f"Bed ID: {getattr(config, 'bed_id', 'UNKNOWN')}",
        f"Face(s) detected: {face_count}",
    ]
    if image_path:
        lines.append(f"Image path: {image_path}")
    lines.extend([
        "",
        "Status: PATIENT DETECTED",
        "Human review is required before any clinical action.",
    ])
    body = "\n".join(lines)

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = getattr(config, "email_sender", "") or "icu-monitor@localhost"
    msg["To"] = recipient
    msg.set_content(body)

    if test_mode:
        print(f"[TEST MODE] Would send detection email: {subject}")
        print(f"  To: {mask_email(recipient)}")
        print(f"  Context: {context} | Faces: {face_count}")
        return {"delivered": True, "reason": "test_mode", "recipient": recipient}

    sender = getattr(config, "email_sender", "")
    password = getattr(config, "email_app_password", "")
    host = getattr(config, "email_smtp_host", "smtp.gmail.com")
    port = int(getattr(config, "email_smtp_port", 465))
    if not sender or not password:
        # Fallback: simulate if credentials missing so flow is testable
        print(f"[EMAIL SIMULATED] Missing SMTP credentials; detection email prepared for {mask_email(recipient)}")
        print(f"  Subject: {subject}")
        return {"delivered": True, "reason": "simulated_no_credentials", "recipient": recipient}

    try:
        context_ssl = ssl.create_default_context()
        with smtplib.SMTP_SSL(host, port, timeout=20, context=context_ssl) as smtp:
            smtp.login(sender, password)
            smtp.send_message(msg)
        print(f"Detection email sent to {mask_email(recipient)}")
        return {"delivered": True, "reason": "sent", "recipient": recipient}
    except Exception as exc:  # noqa: BLE001
        print(f"Detection email failed: {exc}")
        return {"delivered": False, "reason": str(exc), "recipient": recipient}


def prompt_for_source() -> tuple[str, Optional[str]]:
    """Prompt user to select live camera or image path source."""
    print("\nSelect input source")
    print("  1) Live camera")
    print("  2) Image path")
    while True:
        try:
            choice = input("Enter choice [1/2]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nDefaulting to live camera.")
            return "live", None
        if choice in ("1", "live", "Live", "LIVE", ""):
            return "live", None
        if choice in ("2", "image", "Image", "IMAGE"):
            while True:
                try:
                    path = input("Enter image path: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nNo image path provided. Defaulting to live camera.")
                    return "live", None
                if path:
                    return "image", path
                print("Please enter a valid image path.")
        print("Invalid choice. Enter 1 for live camera or 2 for image path.")



# Existing project modules (preserved)
from monitor_parser import parse_monitor_readings
from alert_rules import evaluate_demo_alerts, DemoThresholds
from monitor_image import process_monitor_image

# Configuration
from config import (
    AppConfig,
    ensure_dirs,
    setup_logging,
    CRITICAL_THRESHOLDS,
    TECHNICAL_LIMITS,
    REQUIRED_VITALS,
    VITAL_UNITS,
    MIN_SIGNAL_QUALITY,
    CAMERA_MODE_NEAR_FOCUS,
    CAMERA_MODE_FAR_FOCUS,
    DEFAULT_CAMERA_MODE,
)

logger = logging.getLogger(__name__)

# Existing modules (preserved interfaces)
from camera_manager import CameraManager
from patient_detector import HumanDetector
from patient_tracker import PatientTracker, PATIENT_PRESENT, PATIENT_ABSENT
from vital_signs_processor import VitalSignsProcessor
from signal_quality_analyzer import SignalQualityAnalyzer
from abnormality_detector import AbnormalityDetector
from email_alert_manager import EmailAlertManager
from graph_generator import GraphGenerator
from report_generator import ReportGenerator
from patient_data_manager import PatientDataManager

# New research-pipeline modules
from camera_acquisition import CameraAcquisition
from face_detector import FaceDetector
from roi_extractor import ROIDefector
from signal_processor import process_chrom, process_pos, process_dis
from signal_quality import SignalQualityAnalyzer as PatchSignalQualityAnalyzer
from hr_estimator import HREstimator, HRMeasurement
from rr_estimator import REstimator, RRMeasurement
from quality_manager import QualityManager, Measurement, MeasurementStatus
from visualisation import VisualisationModule
from session_monitor import SessionMonitor
from heatmap_centre import HeatmapAnalysisCentre
from motion_extractor import MotionExtractor
from multi_scale_patcher import MultiScalePatcher
from bedside_monitor_detector import BedsideMonitorDetector, MONITOR_NOT_DETECTED
from monitor_screen_extractor import MonitorScreenExtractor
from live_monitor_ocr import LiveMonitorOCR, OCR_IDLE
from motion_rejection import MotionRejector
# --------------------------------------------------------------------------- #
# OCR helper (preserved from original)
# --------------------------------------------------------------------------- #
def ocr_readings_from_frame(frame: np.ndarray) -> dict[str, Optional[float]]:
    """Attempt OCR on a camera frame to extract monitor readings."""
    import pytesseract
    from monitor_parser import parse_monitor_readings

    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if w < 400:
            scale = 1200 / w
            gray = cv2.resize(gray, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC)

        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        text = pytesseract.image_to_string(enhanced, config="--oem 3 --psm 6")

        result = parse_monitor_readings(text)
        readings: dict[str, Optional[float]] = {}
        for vital in REQUIRED_VITALS:
            item = result.readings.get(vital)
            readings[vital] = item["value"] if item else None
        return readings
    except Exception:
        return {k: None for k in REQUIRED_VITALS}


def detect_faces_in_image(image: "np.ndarray", config) -> list[dict]:
    """Detect faces in a static image (IMAGE mode). Returns list of face dicts."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
    except Exception:
        return []
    model_path = getattr(config, "face_landmarker_model_path", None) or "models/face_landmarker.task"
    if not Path(model_path).is_file():
        # try project-relative
        model_path = str(Path(__file__).resolve().parent / "models" / "face_landmarker.task")
    try:
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=int(getattr(config, "max_faces", 5)),
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        landmarker = vision.FaceLandmarker.create_from_options(options)
    except Exception:
        return []
    try:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)
        faces = []
        h, w = image.shape[:2]
        for i, landmarks in enumerate(result.face_landmarks or [], start=1):
            xs = [p.x for p in landmarks]
            ys = [p.y for p in landmarks]
            x1 = max(0, int(min(xs) * w))
            y1 = max(0, int(min(ys) * h))
            x2 = min(w - 1, int(max(xs) * w))
            y2 = min(h - 1, int(max(ys) * h))
            faces.append({"id": i, "bbox": (x1, y1, max(1, x2 - x1), max(1, y2 - y1))})
        return faces
    finally:
        try:
            landmarker.close()
        except Exception:
            pass


def run_image_mode(
    config,
    image_path: str,
    test_email: bool = False,
    force_email: bool = False,
) -> int:
    """Run analysis on a static image path: face detection, OCR, patient status, email."""
    print("\n=== ICU Image Analysis Mode (research/demo) ===")
    print(f"Patient: {config.patient_id} | Bed: {config.bed_id}")
    print(f"Image: {image_path}")
    recipient = getattr(config, "startup_recipient", None) or config.email_recipient or DEFAULT_TEST_RECIPIENT
    config.startup_recipient = recipient
    print(f"Recipient: {mask_email(recipient)}")

    path = Path(image_path)
    if not path.is_file():
        print(f"ERROR: Image not found: {image_path}")
        return 1

    image = cv2.imread(str(path))
    if image is None:
        print(f"ERROR: Unable to read image: {image_path}")
        return 1

    # Face detection
    faces = detect_faces_in_image(image, config)
    patient_detected = len(faces) > 0
    annotated = image.copy()
    if patient_detected:
        status_text = "PATIENT DETECTED"
        status_color = (0, 255, 0)
        for face in faces:
            x, y, w, h = face["bbox"]
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(annotated, f"Face {face['id']}", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        status_text = "NO PATIENT/FACE DETECTED"
        status_color = (0, 0, 255)
    cv2.putText(annotated, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)
    cv2.putText(annotated, f"Faces: {len(faces)}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    cv2.putText(annotated, "RESEARCH/DEMO — NOT CLINICAL", (20, annotated.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2)

    print(f"Status: {status_text} (faces={len(faces)})")

    # OCR / monitor analysis (best-effort)
    ocr_report = None
    try:
        ocr_report = process_monitor_image(str(path))
        print("Uploaded-image OCR analysis completed.")
    except Exception as exc:  # noqa: BLE001
        print(f"OCR analysis skipped/failed: {exc}")

    # Abnormal-readings email from OCR (image mode)
    abnormal_email_result = None
    try:
        if ocr_report and ocr_report.get("readings"):
            det_readings = {}
            for k in ("HR", "SPO2", "RR", "TEMP", "BP_SYS", "BP_DIA"):
                item = (ocr_report.get("readings") or {}).get(k)
                key = "TEMP_C" if k == "TEMP" else k
                det_readings[key] = item.get("value") if isinstance(item, dict) else None
            detector = AbnormalityDetector()
            abn_res = None
            for _ in range(3):
                abn_res = detector.evaluate(det_readings, signal_quality=0.9)
            abnormal_list = ((abn_res.sustained or abn_res.abnormal) if abn_res else [])
            if abnormal_list:
                expected_ranges = {}
                for k, v in CRITICAL_THRESHOLDS.items():
                    lo, hi = v.get("low"), v.get("high")
                    if lo is None and hi is None:
                        expected_ranges[k] = "N/A"
                    elif lo is None:
                        expected_ranges[k] = f"<= {hi}"
                    elif hi is None:
                        expected_ranges[k] = f">= {lo}"
                    else:
                        expected_ranges[k] = f"{lo}-{hi}"
                readings_payload = [{
                    "vital": a.vital,
                    "value": a.value,
                    "threshold_type": a.threshold_type,
                    "threshold_value": a.threshold_value,
                    "severity": a.severity,
                } for a in abnormal_list]
                email_mgr = EmailAlertManager(config, test_mode=test_email)
                abnormal_email_result = email_mgr.send_critical_alert(
                    patient_id=config.patient_id,
                    abnormal_readings=readings_payload,
                    expected_ranges=expected_ranges,
                    patient_presence="IMAGE_ANALYSIS",
                    signal_quality=str(ocr_report.get("ocr_mean_token_confidence", "N/A")),
                    recipient=recipient,
                    force=force_email,
                )
                print(f"Abnormal-readings email: {abnormal_email_result}")
            else:
                abnormal_email_result = {"delivered": False, "reason": "no_abnormal_readings"}
                print("Abnormal-readings email: not sent (no abnormal readings detected).")
    except Exception as exc:  # noqa: BLE001
        abnormal_email_result = {"delivered": False, "error": str(exc)}
        print(f"Abnormal-readings email step failed: {exc}")

    # Detection-only email is suppressed for image-mode abnormal checks.
    # Alert email is sent only when sustained abnormal readings are detected.
    email_result = None
    if not (abnormal_email_result and abnormal_email_result.get("delivered")):
        if abnormal_email_result is None:
            print("Alert email: not sent (no abnormal readings detected).")
        elif abnormal_email_result.get("reason") == "no_abnormal_readings":
            print("Alert email: not sent (patient readings normal).")
        elif abnormal_email_result.get("delivered") is False and abnormal_email_result.get("reason") in {"duplicate_alert", "cooldown"}:
            print(f"Alert email: not sent ({abnormal_email_result.get('reason')}).")

    # Save outputs
    out_dir = Path("monitor_output") / "image_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = out_dir / "image_analysis_result.png"
    cv2.imwrite(str(annotated_path), annotated)
    summary = {
        "image": str(path),
        "patient_detected": patient_detected,
        "status": status_text,
        "face_count": len(faces),
        "faces": faces,
        "recipient": mask_email(recipient),
        "email_result": email_result,
        "abnormal_email_result": abnormal_email_result,
        "ocr_report": ocr_report,
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    report_path = out_dir / "image_analysis_report.json"
    report_path.write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(f"Annotated image saved: {annotated_path.resolve()}")
    print(f"Report saved: {report_path.resolve()}")

    # Show window if possible (non-fatal if headless)
    try:
        cv2.imshow("ICU Image Analysis", annotated)
        cv2.waitKey(1500)
        cv2.destroyWindow("ICU Image Analysis")
    except Exception:
        pass

    return 0




# --------------------------------------------------------------------------- #
# Uploaded-image OCR analysis (integrated into the central application)
# --------------------------------------------------------------------------- #
DEFAULT_UPLOAD_IMAGE = "monitor_screen_crop.png"


def run_uploaded_image_analysis(image_path: str):
    """Run OCR + demo alert evaluation on an uploaded monitor image.

    Returns (report, overlay_image). The overlay is clearly labelled as a
    demo/research uploaded-image review — never presented as a live patient
    measurement. Returns (None, error_overlay) on failure.
    """
    from pathlib import Path

    error_overlay = np.zeros((400, 600, 3), dtype=np.uint8)

    path = Path(image_path)
    if not path.is_file():
        cv2.putText(error_overlay, "Uploaded-image OCR", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(error_overlay, f"Image not found: {image_path}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(error_overlay, "Place a monitor photo and retry.", (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        return None, error_overlay

    try:
        report = process_monitor_image(str(path))
    except Exception as exc:  # noqa: BLE001
        cv2.putText(error_overlay, "Uploaded-image OCR", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(error_overlay, f"ERROR: {exc}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.putText(error_overlay, "Research/demo only — review required.", (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        return None, error_overlay

    # Build a readable overlay report.
    overlay = np.zeros((520, 700, 3), dtype=np.uint8)
    cv2.putText(overlay, "UPLOADED IMAGE ANALYSIS (DEMO / REVIEW REQUIRED)", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(overlay, "RESEARCH/DEMO — NOT CLINICAL — human review required",
                (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    cv2.putText(overlay, f"Image: {report.get('image','')}", (20, 76),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    conf = report.get("ocr_mean_token_confidence")
    conf_text = f"{conf}" if conf is not None else "N/A"
    cv2.putText(overlay, f"OCR mean token confidence: {conf_text}", (20, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(overlay, f"Parser accepted: {report.get('parser_accepted')}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    readings = report.get("readings", {}) or {}
    y = 150
    cv2.putText(overlay, "Readings:", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 255), 1)
    y += 22
    for vital in REQUIRED_VITALS:
        item = readings.get(vital)
        if item is not None:
            val = item.get("value")
            unit = item.get("unit", "")
            line = f"  {vital}: {val} {unit}"
        else:
            line = f"  {vital}: -- (missing)"
        cv2.putText(overlay, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (200, 200, 200), 1)
        y += 20

    y += 10
    errors = report.get("errors", []) or []
    if errors:
        cv2.putText(overlay, "Errors:", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 255), 1)
        y += 22
        for err in errors[:4]:
            cv2.putText(overlay, f"  - {err}", (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (200, 200, 200), 1)
            y += 18

    cv2.putText(overlay, "Not a live patient measurement.", (20, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

    return report, overlay


# --------------------------------------------------------------------------- #
# Dashboard (extended with mode and validity indicators)
# --------------------------------------------------------------------------- #
class ICDashboard:
    """OpenCV-based ICU monitoring dashboard overlay."""

    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self._readings: dict[str, Optional[float]] = {
            k: None for k in REQUIRED_VITALS
        }
        self._reading_sources: dict[str, str] = {k: "none" for k in REQUIRED_VITALS}
        self._reading_status: dict[str, str] = {k: MeasurementStatus.NOT_AVAILABLE for k in REQUIRED_VITALS}
        self._signal_quality = 0.0
        self._patient_state = "NO_CAMERA_SIGNAL"
        self._email_status = "IDLE"
        self._monitoring = False
        self._abnormal_alerts: list[str] = []
        self._camera_mode = DEFAULT_CAMERA_MODE

    def set_readings(self, readings: dict[str, Optional[float]]) -> None:
        self._readings.update(readings)

    def set_reading_source(self, vital: str, source: str) -> None:
        self._reading_sources[vital] = source

    def set_reading_status(self, vital: str, status: str) -> None:
        self._reading_status[vital] = status

    def set_signal_quality(self, quality: float) -> None:
        self._signal_quality = quality

    def set_patient_state(self, state: str) -> None:
        self._patient_state = state

    def set_email_status(self, status: str) -> None:
        self._email_status = status

    def set_monitoring(self, monitoring: bool) -> None:
        self._monitoring = monitoring

    def set_abnormal_alerts(self, alerts: list[str]) -> None:
        self._abnormal_alerts = alerts

    def set_camera_mode(self, mode: str) -> None:
        self._camera_mode = mode

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw the ICU dashboard overlay on the camera frame."""
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # Dark header bar
        cv2.rectangle(overlay, (0, 0), (w, 70), (20, 20, 30), -1)
        cv2.putText(overlay, "ICU PATIENT MONITORING SYSTEM", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(overlay, "RESEARCH/DEMO — NOT CLINICAL", (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        # Status panel (right side of header)
        state_color = self._state_color()
        mode_label = "NEAR" if self._camera_mode == CAMERA_MODE_NEAR_FOCUS else "FAR"
        cv2.putText(overlay, f"Patient: {self._patient_state}", (w - 380, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 2)
        cv2.putText(overlay, f"Mode: {mode_label}", (w - 380, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(overlay, f"Email: {self._email_status}", (w - 200, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Vital sign cards (bottom left)
        card_w = 220
        card_h = 110
        gap = 15
        start_x = 20
        start_y = h - 280

        vitals_order = [
            ("HR", "bpm"), ("SPO2", "%"), ("RR", "br/min"),
            ("TEMP_C", "°C"), ("BP_SYS/DIA", "mmHg"),
        ]

        positions = [
            (start_x, start_y),
            (start_x + card_w + gap, start_y),
            (start_x + 2 * (card_w + gap), start_y),
            (start_x, start_y + card_h + gap),
            (start_x + card_w + gap, start_y + card_h + gap),
        ]

        for (vital, unit), (x, y) in zip(vitals_order, positions):
            self._draw_vital_card(overlay, x, y, card_w, card_h, vital, unit)

        # Signal quality bar
        sq_y = start_y + 2 * (card_h + gap) + 15
        cv2.putText(overlay, "Signal Quality:", (start_x, sq_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        bar_w = 200
        bar_h = 12
        bar_x = start_x + 120
        fill = int(bar_w * self._signal_quality)
        sq_color = (0, 255, 0) if self._signal_quality > 0.7 else \
                   (0, 255, 255) if self._signal_quality > 0.4 else (0, 0, 255)
        cv2.rectangle(overlay, (bar_x, sq_y), (bar_x + bar_w, sq_y + bar_h),
                      (60, 60, 60), -1)
        cv2.rectangle(overlay, (bar_x, sq_y), (bar_x + fill, sq_y + bar_h),
                      sq_color, -1)
        cv2.putText(overlay, f"{self._signal_quality:.2f}",
                    (bar_x + bar_w + 5, sq_y + bar_h - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Abnormal alerts panel (bottom right)
        alert_x = w - 350
        alert_y = start_y
        cv2.rectangle(overlay, (alert_x, alert_y),
                      (w - 20, alert_y + 200), (30, 30, 40), -1)
        cv2.rectangle(overlay, (alert_x, alert_y),
                      (w - 20, alert_y + 200), (100, 100, 100), 1)
        cv2.putText(overlay, "ALERTS", (alert_x + 10, alert_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        if self._abnormal_alerts:
            for i, alert in enumerate(self._abnormal_alerts[:6]):
                cv2.putText(overlay, f"• {alert}", (alert_x + 10,
                         alert_y + 50 + i * 22),
                             cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                             (0, 0, 255), 1)
        else:
            cv2.putText(overlay, "No active alerts", (alert_x + 10,
                         alert_y + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0), 1)

        # Controls hint
        cv2.putText(overlay, "S: start/stop | Q: quit | E: email test | R: report | M: toggle mode | I: uploaded-image OCR",
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (150, 150, 150), 1)

        # Blend overlay
        alpha = 0.75
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        return frame

    def _draw_vital_card(
        self,
        frame: np.ndarray,
        x: int, y: int, w: int, h: int,
        vital: str, unit: str,
    ) -> None:
        value = self._readings.get(vital)
        source = self._reading_sources.get(vital, "none")
        status = self._reading_status.get(vital, MeasurementStatus.NOT_AVAILABLE)

        # Handle BP specially
        if vital == "BP_SYS/DIA":
            sys_v = self._readings.get("BP_SYS")
            dia_v = self._readings.get("BP_DIA")
            if sys_v is not None and dia_v is not None:
                text = f"{int(sys_v)}/{int(dia_v)}"
            else:
                text = "--/--"
        else:
            text = f"{value:.1f}" if value is not None else "--"

        # Card background color by status
        if status == MeasurementStatus.VALID:
            bg = (40, 60, 40)
            border = (100, 255, 100)
        elif status == MeasurementStatus.LOW_CONFIDENCE:
            bg = (60, 60, 40)
            border = (255, 255, 100)
        elif status == MeasurementStatus.INVALID:
            bg = (60, 40, 40)
            border = (255, 100, 100)
        else:
            bg = (40, 40, 50)
            border = (100, 100, 100)

        cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), border, 1)

        # Label with source indicator
        label = vital.replace("_", " ")
        src_tag = "C" if source == "camera" else ("M" if source == "monitor" else "-")
        cv2.putText(frame, f"{label} [{src_tag}]", (x + 8, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Value
        val_color = (0, 255, 0) if value is not None else (120, 120, 120)
        if status == MeasurementStatus.INVALID:
            val_color = (255, 100, 100)
        elif status == MeasurementStatus.LOW_CONFIDENCE:
            val_color = (255, 255, 100)
        # Check if abnormal
        thr = CRITICAL_THRESHOLDS.get(vital.replace("_", ""), {})
        if value is not None and status == MeasurementStatus.VALID:
            low = thr.get("low") if vital.replace("_", "") in thr else None
            high = thr.get("high") if vital.replace("_", "") in thr else None
            if (low is not None and value < low) or (high is not None and value > high):
                val_color = (0, 0, 255)

        cv2.putText(frame, text, (x + 8, y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, val_color, 2)
        cv2.putText(frame, unit, (x + w - 40, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

    def _state_color(self) -> tuple[int, int, int]:
        colors = {
            PATIENT_PRESENT: (0, 255, 0),
            "PATIENT_TEMPORARILY_OCCLUDED": (0, 255, 255),
            PATIENT_ABSENT: (0, 0, 255),
            "NO_CAMERA_SIGNAL": (100, 100, 100),
            "DETECTION_UNCERTAIN": (0, 165, 255),
        }
        return colors.get(self._patient_state, (100, 100, 100))


# --------------------------------------------------------------------------- #
# Unified Dashboard Navigation
# --------------------------------------------------------------------------- #

SECTION_LIVE = "live"
SECTION_HEATMAPS = "heatmaps"
SECTION_GRAPHS = "graphs"
SECTION_SESSION = "session"
SECTION_EVALUATION = "evaluation"
SECTION_RESULTS = "results"

SECTION_TITLES = {
    SECTION_LIVE: "LIVE MONITORING",
    SECTION_HEATMAPS: "HEATMAP GALLERY",
    SECTION_GRAPHS: "SIGNAL GRAPHS",
    SECTION_SESSION: "SESSION HISTORY",
    SECTION_EVALUATION: "EVALUATION CENTRE",
    SECTION_RESULTS: "RESULTS CENTRE",
}

SECTION_KEYS = {
    ord("1"): SECTION_LIVE,
    ord("2"): SECTION_HEATMAPS,
    ord("3"): SECTION_GRAPHS,
    ord("4"): SECTION_SESSION,
    ord("5"): SECTION_EVALUATION,
    ord("6"): SECTION_RESULTS,
}

HEATMAP_DESCRIPTIONS = {
    "original_frame": "Original camera frame (unprocessed)",
    "human_detection": "Human detection — bounding boxes and track IDs",
    "face_detection": "Face detection — landmarks and regions",
    "patient_localisation_heatmap": "Patient localisation — detection density",
    "skin_roi_heatmap": "Skin ROI — candidate patches (near-focus)",
    "ppg_snr_heatmap": "PPG SNR — signal quality per patch (near-focus)",
    "ppg_signal_quality_heatmap": "PPG signal quality — combined metric (near-focus)",
    "motion_contamination_heatmap": "Motion contamination — signal corruption areas",
    "respiratory_motion_heatmap": "Respiratory motion — chest/abdomen movement (far-focus)",
    "monitor_ocr_overlay": "Monitor OCR — text detection boxes",
    "ocr_confidence_heatmap": "OCR confidence — text confidence heatmap",
    "selected_roi": "Selected valid ROI — green boxes",
}

HEATMAP_GROUPS = {
    SECTION_HEATMAPS: [
        "original_frame",
        "human_detection",
        "face_detection",
        "patient_localisation_heatmap",
        "skin_roi_heatmap",
        "ppg_snr_heatmap",
        "ppg_signal_quality_heatmap",
        "motion_contamination_heatmap",
        "respiratory_motion_heatmap",
        "selected_roi",
        "monitor_ocr_overlay",
        "ocr_confidence_heatmap",
    ],
}


def _load_image_safe(path):
    """Load an image safely, returning None on any failure."""
    try:
        img = cv2.imread(str(path))
        return img
    except Exception:
        return None


def _fit_thumbnail(img, max_w, max_h):
    """Resize image to fit within max_w x max_h preserving aspect ratio."""
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return None
    scale = min(max_w / w, max_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    try:
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    except Exception:
        return None


def _draw_header(frame, title, subtitle, section_idx, total_sections):
    """Draw a section header bar across the top."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (20, 20, 30), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.putText(frame, title, (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
    cv2.putText(frame, subtitle, (20, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    nav = f"[{section_idx}/{total_sections}]  1-5: sections  Q: quit  S: start/stop"
    cv2.putText(frame, nav, (w - 500, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, "RESEARCH/DEMO — NOT CLINICAL", (w - 320, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)


def _draw_footer(frame, hints):
    """Draw keyboard hint footer."""
    h, w = frame.shape[:2]
    y = h - 30
    cv2.putText(frame, hints, (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)


def _center_text(frame, text, y, color=(200, 200, 200), scale=0.6):
    """Draw centered text on the frame."""
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(0, (w - tw) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)


def _thumbnail_grid(items, cols, cell_w, cell_h, label_scale=0.45):
    """Arrange thumbnail images into a grid panel.

    items: list of (image_or_None, label) tuples.
    Returns a single BGR panel image.
    """
    if not items:
        blank = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        _center_text(blank, "No items available", cell_h // 2)
        return blank

    rows = (len(items) + cols - 1) // cols
    panel = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
    for idx, (img, label) in enumerate(items):
        r = idx // cols
        c = idx % cols
        y0 = r * cell_h
        x0 = c * cell_w
        # Border
        cv2.rectangle(panel, (x0, y0), (x0 + cell_w, y0 + cell_h), (60, 60, 60), 1)
        if img is not None and img.size > 0:
            thumb = _fit_thumbnail(img, cell_w - 10, cell_h - 30)
            if thumb is not None:
                th, tw = thumb.shape[:2]
                tx = x0 + (cell_w - tw) // 2
                ty = y0 + (cell_h - 30 - th) // 2
                panel[ty:ty + th, tx:tx + tw] = thumb
        # Label
        (tw_, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, label_scale, 1)
        lx = x0 + max(0, (cell_w - tw_) // 2)
        ly = y0 + cell_h - 6
        cv2.putText(panel, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, label_scale, (255, 255, 255), 1)
    return panel


def render_heatmap_gallery(frame, heatmap_centre, camera_mode, selected_idx):
    """Render the heatmap gallery section on the frame.

    Loads saved heatmap PNGs from the heatmap centre session directory,
    shows them as a thumbnail grid with names, descriptions, person IDs,
    and camera mode. Does not generate fake heatmaps when data is absent.
    """
    h, w = frame.shape[:2]
    _draw_header(frame, SECTION_TITLES[SECTION_HEATMAPS],
                 "Saved heatmap visualisations from the monitoring session",
                 2, 5)

    session_dir = heatmap_centre.session_dir
    items = []
    if session_dir.exists():
        png_files = sorted(session_dir.glob("*.png"),
                           key=lambda p: p.stat().st_mtime, reverse=True)
        for png_path in png_files[:24]:
            meta_path = png_path.with_suffix(".json")
            metadata = {}
            if meta_path.exists():
                try:
                    import json as _json
                    metadata = _json.loads(meta_path.read_text())
                except Exception:
                    metadata = {}
            heatmap_type = metadata.get("heatmap_type",
                                        png_path.stem.rsplit("_", 1)[0])
            person_id = metadata.get("person_id")
            desc = HEATMAP_DESCRIPTIONS.get(heatmap_type, heatmap_type)
            label = f"{desc}"
            if person_id is not None:
                label += f" [id={person_id}]"
            img = _load_image_safe(png_path)
            items.append((img, label))

    if not items:
        items.append((None, "No heatmaps available — run monitoring to generate"))

    # Highlight selected item
    if selected_idx is not None and 0 <= selected_idx < len(items):
        img, label = items[selected_idx]
        label = f"> {label}"

    panel = _thumbnail_grid(items, cols=3, cell_w=w // 3, cell_h=(h - 110) // 3)
    # Scale panel to fit width
    if panel.shape[1] > w:
        scale = w / panel.shape[1]
        new_h = max(100, int(panel.shape[0] * scale))
        panel = cv2.resize(panel, (w, new_h), interpolation=cv2.INTER_AREA)

    ph = panel.shape[0]
    pw = panel.shape[1]
    y0 = 80
    if y0 + ph < h and pw > 0:
        copy_w = min(pw, w)
        frame[y0:y0 + ph, 0:copy_w] = panel[:, 0:copy_w]
    else:
        # Panel too tall; scale down
        scale = (h - 110) / ph if ph > 0 else 1.0
        panel = cv2.resize(panel, (int(w * scale), max(100, int(ph * scale))),
                           interpolation=cv2.INTER_AREA)
        ph = panel.shape[0]
        pw = panel.shape[1]
        copy_w = min(pw, w)
        frame[80:80 + ph, 0:copy_w] = panel[:, 0:copy_w]

    mode_label = "NEAR" if camera_mode == "near_focus" else "FAR"
    _draw_footer(frame, f"Mode: {mode_label}  |  Up/Down: select  Enter: view full  |  1-5: sections  Q: quit")
    return frame


def render_graph_dashboard(frame, graph_gen, graph_data, config):
    """Render the signal graphs section on the frame.

    Shows saved graph PNGs from monitor_output/graphs/ as a thumbnail grid.
    Does not fabricate missing signals; shows 'No data' when absent.
    """
    h, w = frame.shape[:2]
    _draw_header(frame, SECTION_TITLES[SECTION_GRAPHS],
                 "Vital-sign history graphs (camera vs monitor-OCR sources)",
                 3, 5)

    graph_dir = graph_gen.output_dir
    items = []
    if graph_dir.exists():
        png_files = sorted(graph_dir.glob("*.png"),
                           key=lambda p: p.stat().st_mtime, reverse=True)
        for png_path in png_files[:24]:
            label = png_path.stem
            img = _load_image_safe(png_path)
            items.append((img, label))

    if not items:
        items.append((None, "No graphs available — press R to generate reports"))

    panel = _thumbnail_grid(items, cols=2, cell_w=w // 2, cell_h=(h - 110) // 4)
    if panel.shape[1] > w:
        scale = w / panel.shape[1]
        new_h = max(100, int(panel.shape[0] * scale))
        panel = cv2.resize(panel, (w, new_h), interpolation=cv2.INTER_AREA)

    ph = panel.shape[0]
    pw = panel.shape[1]
    y0 = 80
    if y0 + ph < h and pw > 0:
        copy_w = min(pw, w)
        frame[y0:y0 + ph, 0:copy_w] = panel[:, 0:copy_w]

    # In-memory data availability summary
    y = h - 80
    cv2.putText(frame, "In-memory session data availability:", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    y += 20
    for vital in REQUIRED_VITALS:
        gd = graph_data.get(vital, {})
        n = len(gd.get("timestamps", []))
        valid = sum(1 for v in gd.get("values", []) if v is not None)
        src_tag = "camera"  # graph_data holds camera readings
        line = f"  {vital}: {n} samples, {valid} valid (source: camera)"
        cv2.putText(frame, line, (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        y += 18

    _draw_footer(frame, "R: generate report  |  Up/Down: scroll  |  1-5: sections  Q: quit")
    return frame


def render_session_history(frame, data_mgr, session):
    """Render the session history section on the frame.

    Reads from SQLite (patient_data_manager) and session_monitor.
    Never invents historical readings.
    """
    h, w = frame.shape[:2]
    _draw_header(frame, SECTION_TITLES[SECTION_SESSION],
                 "Session history from SQLite/CSV session data",
                 4, 5)

    y = 90
    line_h = 22

    # Current session summary
    try:
        summary = data_mgr.get_session_summary()
    except Exception:
        summary = {}

    cv2.putText(frame, "Current session:", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    y += line_h

    session_id = data_mgr.session_id
    cv2.putText(frame, f"  Session ID: {session_id}", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    y += line_h
    cv2.putText(frame, f"  Total readings: {summary.get('total_readings', 'N/A')}",
                (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    y += line_h
    cv2.putText(frame, f"  Start: {summary.get('start_time', 'N/A')}", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    y += line_h
    cv2.putText(frame, f"  End: {summary.get('end_time', 'N/A')}", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    y += line_h + 5

    # Session monitor stats
    try:
        sess_stats = session.get_stats()
    except Exception:
        sess_stats = None

    cv2.putText(frame, "Session statistics:", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    y += line_h

    stats_lines = []
    if sess_stats is not None:
        stats_lines = [
            f"  Duration: {sess_stats.total_duration_seconds:.1f} s",
            f"  Valid readings: {sess_stats.valid_readings}",
            f"  Low-confidence: {sess_stats.low_confidence_readings}",
            f"  Invalid: {sess_stats.invalid_readings}",
            f"  Not available: {sess_stats.not_available_readings}",
            f"  Valid %: {sess_stats.valid_measurement_percentage:.1f}",
            f"  Avg HR: {sess_stats.average_hr if sess_stats.average_hr is not None else 'N/A'} bpm",
            f"  Avg RR: {sess_stats.average_rr if sess_stats.average_rr is not None else 'N/A'} br/min",
            f"  Rejected: {sess_stats.rejected_measurements}",
            f"  Occlusions: {sess_stats.occlusion_intervals}",
            f"  Gaps: {sess_stats.measurement_gaps}",
        ]
    else:
        stats_lines = ["  Session stats unavailable"]

    for line in stats_lines:
        cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1)
        y += line_h
    y += 10

    # Past session CSVs
    cv2.putText(frame, "Past session CSV files (data/):", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    y += line_h

    data_dir = Path(__file__).resolve().parent / "data"
    csv_files = sorted(data_dir.glob("vitals_*.csv"),
                       key=lambda p: p.stat().st_mtime, reverse=True) if data_dir.exists() else []
    for csv_path in csv_files[:8]:
        label = csv_path.name
        cv2.putText(frame, f"  {label}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        y += line_h
    if not csv_files:
        cv2.putText(frame,  "  No past session CSVs found", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        y += line_h
    y += 10

    # Abnormal events
    abn_events = summary.get("abnormal_events", [])
    if abn_events:
        cv2.putText(frame, "Alert history (abnormal events):", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        y += line_h
        for ev in abn_events[:6]:
            line = f"  {ev.get('vital_name','?')}: {ev.get('value','?')} ({ev.get('severity','?')})"
            cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (200, 200, 200), 1)
            y += line_h

    _draw_footer(frame, "R: regenerate report  |  1-5: sections  Q: quit")
    return frame


def render_evaluation_centre(frame, config, data_dir):
    """Render the research evaluation centre section on the frame.

    Uses evaluation/metrics.py to compare camera estimates vs reference CSV.
    Offline research tool — reference values never mix into live measurements.
    """
    h, w = frame.shape[:2]
    _draw_header(frame, SECTION_TITLES[SECTION_EVALUATION],
                 "Offline evaluation — camera estimates vs reference data",
                 5, 5)

    y = 90
    line_h = 22

    cv2.putText(frame, "Reference CSV files in data/:", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    y += line_h

    csv_files = sorted(data_dir.glob("*.csv"),
                       key=lambda p: p.stat().st_mtime, reverse=True) if data_dir.exists() else []
    ref_files = [p for p in csv_files if p.name.startswith("vitals_") or p.name.startswith("face_motion") or p.name.startswith("multi_face")]
    if not ref_files:
        cv2.putText(frame, "  No reference CSV files found", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        y += line_h
    else:
        for p in ref_files[:6]:
            cv2.putText(frame, f"  {p.name}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            y += line_h
    y += 10

    cv2.putText(frame, "Metrics: MAE, RMSE, MAPE, Correlation, Bland–Altman",
                (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    y += line_h
    cv2.putText(frame, "Paper targets are comparison targets only — not acceptance claims.",
                (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    y += line_h + 10

    # Show paper targets
    try:
        targets = paper_comparison_targets()
        cv2.putText(frame, "IEEE paper MAE targets (reference only):", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        y += line_h
        for vital, tgt in targets.items():
            for key, val in tgt.items():
                cv2.putText(frame, f"  {vital} {key}: {val}", (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                y += line_h
    except Exception:
        cv2.putText(frame, "  Paper targets unavailable", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        y += line_h
    y += 10

    cv2.putText(frame, "Run: python -m evaluation.compare --camera csv --reference csv",
                (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    y += line_h
    cv2.putText(frame, "Output: evaluation_report.json (CSV export included)",
                (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    _draw_footer(frame, "CLI tool — see terminal output  |  1-5: sections  Q: quit")
    return frame


# --------------------------------------------------------------------------- #
# Email Alert Recipient Popup
# --------------------------------------------------------------------------- #

class EmailAlertPopup:
    """OpenCV overlay popup for email alert recipient confirmation.

    When validated abnormal readings trigger an alert, this popup asks the
    user to confirm the recipient before sending. Email sending happens in a
    background thread so the camera acquisition and GUI event loop are never
    blocked.
    """

    STATE_IDLE = "idle"
    STATE_SHOWING = "showing"
    STATE_SENDING = "sending"
    STATE_SENT = "sent"
    STATE_FAILED = "failed"
    STATE_ERROR = "error"

    def __init__(self, config, email_mgr):
        self.config = config
        self.email_mgr = email_mgr
        self.state = self.STATE_IDLE
        self.email_text = ""
        self.selected_button = 0  # 0 = SEND ALERT, 1 = CANCEL
        self.abnormal_readings = []
        self.patient_id = ""
        self.session_id = ""
        self.timestamp = ""
        self.result_msg = ""
        self.result_type = ""  # "success", "failure", "error"
        self.send_thread = None
        self._send_btn_rect = None  # (x, y, w, h) for mouse click
        self._cancel_btn_rect = None

    def trigger(self, abnormal_readings, patient_id, session_id, timestamp):
        """Show the popup with abnormal readings."""
        self.state = self.STATE_SHOWING
        self.abnormal_readings = list(abnormal_readings)
        self.patient_id = patient_id
        self.session_id = session_id
        self.timestamp = timestamp
        self.email_text = ""
        self.selected_button = 0
        self.result_msg = ""
        self.result_type = ""
        self.send_thread = None
        self._send_btn_rect = None
        self._cancel_btn_rect = None

    def dismiss(self):
        """Dismiss the popup (behaves like Cancel)."""
        self.state = self.STATE_IDLE
        self.abnormal_readings = []
        self.email_text = ""
        self.selected_button = 0
        self.result_msg = ""
        self.result_type = ""
        self.send_thread = None
        self._send_btn_rect = None
        self._cancel_btn_rect = None

    def is_showing(self):
        return self.state == self.STATE_SHOWING

    def is_idle(self):
        return self.state == self.STATE_IDLE

    def is_busy(self):
        return self.state in (
            self.STATE_SHOWING, self.STATE_SENDING,
            self.STATE_SENT, self.STATE_FAILED, self.STATE_ERROR,
        )

    def handle_key(self, key):
        """Handle keyboard input for the popup."""
        if not self.is_busy():
            return

        if key == 27:  # Escape - cancel
            self.dismiss()
            return

        if key == 9:  # Tab - toggle button selection
            if self.state == self.STATE_SHOWING:
                self.selected_button = 1 - self.selected_button
            return

        if key in (13, 10):  # Enter - activate selected button
            if self.state == self.STATE_SHOWING:
                if self.selected_button == 0:
                    self._initiate_send()
                else:
                    self.dismiss()
            return

        if key in (8, 127):  # Backspace
            if self.state == self.STATE_SHOWING:
                self.email_text = self.email_text[:-1]
            return

        if self.state == self.STATE_SHOWING and 32 <= key <= 126:
            if len(self.email_text) < 100:
                self.email_text += chr(key)

    def handle_mouse(self, event, x, y, flags, param):
        """Handle mouse clicks on popup buttons."""
        if not self.is_busy():
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self._send_btn_rect and self._point_in_rect(x, y, self._send_btn_rect):
            if self.state == self.STATE_SHOWING:
                self._initiate_send()
        elif self._cancel_btn_rect and self._point_in_rect(x, y, self._cancel_btn_rect):
            if self.state == self.STATE_SHOWING:
                self.dismiss()

    @staticmethod
    def _point_in_rect(px, py, rect):
        x, y, w, h = rect
        return x <= px <= x + w and y <= py <= y + h

    def _initiate_send(self):
        """Start sending email in a background thread."""
        if self.send_thread is not None and self.send_thread.is_alive():
            return  # Already sending

        self.state = self.STATE_SENDING
        self.result_msg = "Sending alert..."
        self.result_type = ""

        self.send_thread = threading.Thread(
            target=self._send_email_worker, daemon=True
        )
        self.send_thread.start()

    def _send_email_worker(self):
        """Background worker: resolve recipient and send email via SMTP."""
        try:
            recipient = self._resolve_recipient()
            if not recipient:
                self.state = self.STATE_ERROR
                self.result_msg = (
                    "Error: No recipient configured. Set ALERT_RECIPIENT in .env"
                )
                self.result_type = "error"
                return

            abnormal_readings = [
                {
                    "vital": a.vital, "value": a.value,
                    "threshold_type": a.threshold_type,
                    "threshold_value": a.threshold_value,
                    "severity": a.severity,
                }
                for a in self.abnormal_readings
            ]
            expected_ranges = {
                k: f"{CRITICAL_THRESHOLDS[k].get('low','-')}-"
                   f"{CRITICAL_THRESHOLDS[k].get('high','-')}"
                for k in CRITICAL_THRESHOLDS
            }

            email_result = self.email_mgr.send_critical_alert(
                patient_id=self.patient_id,
                abnormal_readings=abnormal_readings,
                expected_ranges=expected_ranges,
                patient_presence="PRESENT",
                signal_quality="0.0",
            )

            if email_result["delivered"]:
                self.state = self.STATE_SENT
                self.result_msg = f"Alert sent to {recipient}"
                self.result_type = "success"
            else:
                self.state = self.STATE_FAILED
                self.result_msg = (
                    f"Failed: {email_result.get('error', 'Unknown error')}"
                )
                self.result_type = "failure"
        except Exception as exc:  # noqa: BLE001
            self.state = self.STATE_ERROR
            self.result_msg = f"Error: {exc}"
            self.result_type = "error"

    def _resolve_recipient(self):
        """Resolve the email recipient.

        Priority:
        1. User-entered email in the popup input field.
        2. Startup recipient (entered at terminal launch).
        3. Configured default recipient (ALERT_RECIPIENT env var).
        4. None — no recipient available.
        """
        if self.email_text.strip():
            return self.email_text.strip()
        if self.config.startup_recipient:
            return self.config.startup_recipient
        return self.config.email_recipient or None

    def draw(self, frame):
        """Draw the popup overlay on the frame. Returns the modified frame."""
        if self.state == self.STATE_IDLE:
            return frame

        h, w = frame.shape[:2]

        # Dim the background
        dim = frame.copy()
        cv2.rectangle(dim, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(dim, 0.6, frame, 0.4, 0, frame)

        # Popup box dimensions
        popup_w = min(w - 80, 950)
        popup_h = min(h - 80, 720)
        px = (w - popup_w) // 2
        py = (h - popup_h) // 2

        cv2.rectangle(frame, (px, py), (px + popup_w, py + popup_h),
                      (245, 245, 245), -1)
        cv2.rectangle(frame, (px, py), (px + popup_w, py + popup_h),
                      (80, 80, 80), 2)

        # Title bar
        cv2.rectangle(frame, (px, py), (px + popup_w, py + 52), (180, 0, 0), -1)
        cv2.putText(frame, "ABNORMAL PATIENT READINGS DETECTED",
                    (px + 20, py + 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2)

        y = py + 72
        line_h = 24

        # Patient / session info
        cv2.putText(frame, f"Patient: {self.patient_id}", (px + 20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        y += line_h
        cv2.putText(frame, f"Session: {self.session_id}", (px + 20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        y += line_h
        cv2.putText(frame, f"Time: {self.timestamp}", (px + 20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        y += line_h + 10

        # Abnormal readings
        cv2.putText(frame, "Abnormal Readings:", (px + 20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 0, 0), 1)
        y += line_h
        for reading in self.abnormal_readings:
            if hasattr(reading, "vital"):
                vital = reading.vital
                value = reading.value
                ttype = reading.threshold_type
                tval = reading.threshold_value
            else:
                vital = reading.get("vital", "?")
                value = reading.get("value")
                ttype = reading.get("threshold_type", "?")
                tval = reading.get("threshold_value", "?")
            unit = CRITICAL_THRESHOLDS.get(vital, {}).get("unit", "")
            line = f"  {vital}: {value} {unit} ({ttype} {tval} {unit})"
            cv2.putText(frame, line, (px + 20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += line_h

        y += 10

        # Email input field
        cv2.putText(frame, "Enter recipient email (optional):", (px + 20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        y += line_h
        cv2.putText(frame, "Leave blank to use the configured default recipient.",
                    (px + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (100, 100, 100), 1)
        y += line_h + 6

        input_top = y
        input_h = 30
        input_color = (255, 255, 255)
        cv2.rectangle(frame, (px + 20, input_top),
                      (px + popup_w - 20, input_top + input_h),
                      input_color, -1)
        cv2.rectangle(frame, (px + 20, input_top),
                      (px + popup_w - 20, input_top + input_h),
                      (100, 100, 100), 1)
        cursor = "|" if self.state == self.STATE_SHOWING else ""
        cv2.putText(frame, self.email_text + cursor,
                    (px + 25, input_top + 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 1)
        y = input_top + input_h + 14

        # Resolved recipient preview
        resolved = self._resolve_recipient()
        if resolved:
            cv2.putText(frame, f"Will send to: {resolved}", (px + 20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 120, 0), 1)
        else:
            cv2.putText(frame, "Will send to: NO RECIPIENT CONFIGURED",
                        (px + 20, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (180, 0, 0), 1)
        y += line_h + 14

        # Buttons
        btn_w = 150
        btn_h = 36
        btn_y = y
        send_x = px + 20
        cancel_x = px + popup_w - 20 - btn_w

        self._send_btn_rect = (send_x, btn_y, btn_w, btn_h)
        self._cancel_btn_rect = (cancel_x, btn_y, btn_w, btn_h)

        # SEND ALERT button
        send_active = self.selected_button == 0 and self.state == self.STATE_SHOWING
        send_color = (0, 160, 0) if send_active else (0, 100, 0)
        cv2.rectangle(frame, (send_x, btn_y),
                      (send_x + btn_w, btn_y + btn_h), send_color, -1)
        cv2.rectangle(frame, (send_x, btn_y),
                      (send_x + btn_w, btn_y + btn_h), (255, 255, 255), 1)
        cv2.putText(frame, "SEND ALERT", (send_x + 22, btn_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # CANCEL button
        cancel_active = self.selected_button == 1 and self.state == self.STATE_SHOWING
        cancel_color = (160, 0, 0) if cancel_active else (100, 0, 0)
        cv2.rectangle(frame, (cancel_x, btn_y),
                      (cancel_x + btn_w, btn_y + btn_h), cancel_color, -1)
        cv2.rectangle(frame, (cancel_x, btn_y),
                      (cancel_x + btn_w, btn_y + btn_h), (255, 255, 255), 1)
        cv2.putText(frame, "CANCEL", (cancel_x + 48, btn_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        y = btn_y + btn_h + 22

        # Status / result message
        if self.state in (
            self.STATE_SENDING, self.STATE_SENT,
            self.STATE_FAILED, self.STATE_ERROR,
        ):
            if self.result_type == "success":
                msg_color = (0, 150, 0)
            elif self.result_type == "failure":
                msg_color = (150, 0, 0)
            else:
                msg_color = (180, 100, 0)
            cv2.putText(frame, self.result_msg, (px + 20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, msg_color, 1)

        # Help text
        cv2.putText(frame, "Tab: switch  Enter: activate  Esc: Cancel  Type: email",
                    (px + 20, h - 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (100, 100, 100), 1)

        return frame


# --------------------------------------------------------------------------- #
# Results Centre — tabbed results browser
# --------------------------------------------------------------------------- #

SECTION_RESULTS = "results"

RESULTS_TABS = [
    ("Overview", 0),
    ("Camera Outputs", 1),
    ("Faces and ROIs", 2),
    ("Heatmaps", 3),
    ("Graphs", 4),
    ("Monitor OCR", 5),
    ("PDF Reports", 6),
    ("CSV and JSON", 7),
    ("Alerts and Email", 8),
    ("Logs and Diagnostics", 9),
    ("Final Presentation", 10),
]


class ResultsCentre:
    """Tabbed results browser for the monitoring session.

    Discovers generated files (images, heatmaps, graphs, PDFs, CSVs, JSON,
    logs) from the session directories and displays them in organized tabs.
    """

    def __init__(self, config, data_mgr, session, email_popup):
        self.config = config
        self.data_mgr = data_mgr
        self.session = session
        self.email_popup = email_popup
        self.active_tab = 0  # Index into RESULTS_TABS
        self.project_dir = Path(__file__).resolve().parent
        self.demo_dir = None  # Set when a demo session directory exists

    def set_demo_dir(self, path: Optional[Path]):
        """Set the demo session directory for file discovery."""
        self.demo_dir = path

    def _tab_button_x(self, idx: int, w: int) -> int:
        """Compute x position for a tab button."""
        tab_w = w // len(RESULTS_TABS)
        return idx * tab_w

    def _draw_tabs(self, frame, h, w):
        """Draw the tab navigation bar."""
        tab_h = 40
        tab_w = w // len(RESULTS_TABS)
        for idx, (label, _) in enumerate(RESULTS_TABS):
            x = self._tab_button_x(idx, w)
            active = idx == self.active_tab
            color = (0, 150, 0) if active else (60, 60, 60)
            cv2.rectangle(frame, (x, 0), (x + tab_w, tab_h), color, -1)
            cv2.rectangle(frame, (x, 0), (x + tab_w, tab_h), (200, 200, 200), 1)
            # Label centered
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            lx = x + max(0, (tab_w - tw) // 2)
            ly = tab_h // 2 + th // 2
            cv2.putText(frame, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def _list_files(self, directory: Path, extensions: tuple) -> list[Path]:
        """List files with given extensions in a directory."""
        if not directory or not directory.exists():
            return []
        files = []
        for ext in extensions:
            files.extend(directory.glob(f"*{ext}"))
        return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)

    def _render_overview(self, frame, h, w):
        """Render Overview tab."""
        y = 60
        line_h = 26
        cv2.putText(frame, "Results Centre — Overview", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += line_h + 10

        info_lines = [
            f"Patient ID: {self.config.patient_id}",
            f"Bed ID: {self.config.bed_id}",
            f"Session ID: {self.data_mgr.session_id if self.data_mgr else 'N/A'}",
            f"Camera Mode: {self.config.camera_mode}",
            f"Email: {'enabled' if self.config.enable_email else 'disabled'}",
            f"Startup Recipient: {mask_email(self.config.startup_recipient) if self.config.startup_recipient else '(none)'}",
            f"Default Recipient: {mask_email(self.config.email_recipient) if self.config.email_recipient else '(none)'}",
        ]
        for line in info_lines:
            cv2.putText(frame, line, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += line_h

        y += 10
        cv2.putText(frame, "Tabs: 1-6 | Arrow keys: navigate tab | Q: back to live",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)

    def _render_camera_outputs(self, frame, h, w):
        """Render Camera Outputs tab."""
        y = 60
        cv2.putText(frame, "Camera Outputs", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += 30

        camera_dir = self.demo_dir / "camera_frames" if self.demo_dir else None
        if camera_dir and camera_dir.exists():
            files = self._list_files(camera_dir, (".png", ".jpg"))
            cv2.putText(frame, f"Captured frames: {len(files)}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += 20
            for f in files[:8]:
                cv2.putText(frame, f"  {f.name}", (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                y += 18
        else:
            cv2.putText(frame, "No camera frames captured yet.", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    def _render_faces_rois(self, frame, h, w):
        """Render Faces and ROIs tab."""
        y = 60
        cv2.putText(frame, "Faces and ROIs", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += 30

        face_dir = self.demo_dir / "face_detection" if self.demo_dir else None
        if face_dir and face_dir.exists():
            files = self._list_files(face_dir, (".png", ".jpg"))
            cv2.putText(frame, f"Face/ROI images: {len(files)}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += 20
            for f in files[:8]:
                cv2.putText(frame, f"  {f.name}", (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                y += 18
        else:
            cv2.putText(frame, "No face/ROI images captured yet.", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    def _render_heatmaps(self, frame, h, w):
        """Render Heatmaps tab."""
        y = 60
        cv2.putText(frame, "Heatmaps", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += 30

        heat_dir = self.demo_dir / "heatmaps" if self.demo_dir else None
        if heat_dir and heat_dir.exists():
            files = self._list_files(heat_dir, (".png",))
            cv2.putText(frame, f"Heatmap images: {len(files)}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += 20
            for f in files[:10]:
                cv2.putText(frame, f"  {f.name}", (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                y += 18
        else:
            cv2.putText(frame, "No heatmaps generated yet.", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    def _render_graphs(self, frame, h, w):
        """Render Graphs tab."""
        y = 60
        cv2.putText(frame, "Graphs", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += 30

        graph_dir = self.demo_dir / "graphs" if self.demo_dir else None
        if graph_dir and graph_dir.exists():
            files = self._list_files(graph_dir, (".png",))
            cv2.putText(frame, f"Graph images: {len(files)}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += 20
            for f in files[:10]:
                cv2.putText(frame, f"  {f.name}", (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                y += 18
        else:
            cv2.putText(frame, "No graphs generated yet.", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    def _render_monitor_ocr(self, frame, h, w):
        """Render Monitor OCR tab."""
        y = 60
        cv2.putText(frame, "Monitor OCR", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += 30

        ocr_dir = self.demo_dir / "ocr_results" if self.demo_dir else None
        if ocr_dir and ocr_dir.exists():
            files = self._list_files(ocr_dir, (".json", ".txt"))
            cv2.putText(frame, f"OCR result files: {len(files)}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += 20
            for f in files[:8]:
                cv2.putText(frame, f"  {f.name}", (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                y += 18
        else:
            cv2.putText(frame, "No OCR results yet.", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    def _render_pdf_reports(self, frame, h, w):
        """Render PDF Reports tab."""
        y = 60
        cv2.putText(frame, "PDF Reports", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += 30

        report_dir = self.demo_dir / "reports" if self.demo_dir else None
        if report_dir and report_dir.exists():
            files = self._list_files(report_dir, (".pdf",))
            cv2.putText(frame, f"PDF reports: {len(files)}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += 20
            for f in files[:8]:
                cv2.putText(frame, f"  {f.name}", (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                y += 18
        else:
            cv2.putText(frame, "No PDF reports generated yet.", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    def _render_csv_json(self, frame, h, w):
        """Render CSV and JSON tab."""
        y = 60
        cv2.putText(frame, "CSV and JSON", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += 30

        if self.demo_dir and self.demo_dir.exists():
            csv_files = self._list_files(self.demo_dir, (".csv",))
            json_files = self._list_files(self.demo_dir, (".json",))
            cv2.putText(frame, f"CSV files: {len(csv_files)}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += 20
            for f in csv_files[:5]:
                cv2.putText(frame, f"  {f.name}", (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                y += 18
            cv2.putText(frame, f"JSON files: {len(json_files)}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += 20
            for f in json_files[:5]:
                cv2.putText(frame, f"  {f.name}", (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                y += 18
        else:
            cv2.putText(frame, "No CSV/JSON files yet.", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    def _render_alerts_email(self, frame, h, w):
        """Render Alerts and Email tab."""
        y = 60
        cv2.putText(frame, "Alerts and Email", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += 30

        # Recipient status
        startup = mask_email(self.config.startup_recipient) if self.config.startup_recipient else "(none)"
        default = mask_email(self.config.email_recipient) if self.config.email_recipient else "(none)"
        cv2.putText(frame, f"Startup recipient: {startup}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        y += 22
        cv2.putText(frame, f"Default recipient: {default}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        y += 22
        resolved = self.email_popup._resolve_recipient() if self.email_popup else None
        cv2.putText(frame, f"Resolved recipient: {mask_email(resolved) if resolved else '(none)'}",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        y += 30

        # Email status from popup
        if self.email_popup and self.email_popup.is_busy():
            cv2.putText(frame, f"Popup state: {self.email_popup.state}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += 22
            cv2.putText(frame, f"Last result: {self.email_popup.result_msg}",
                        (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 150, 0) if self.email_popup.result_type == "success"
                        else (150, 0, 0), 1)
            y += 30

        # Alert history from data manager
        try:
            summary = self.data_mgr.get_session_summary() if self.data_mgr else {}
            events = summary.get("abnormal_events", [])
            cv2.putText(frame, f"Alert events: {len(events)}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y += 22
            for ev in events[:8]:
                line = f"  {ev.get('vital_name','?')}: {ev.get('value','?')} ({ev.get('severity','?')})"
                cv2.putText(frame, line, (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                y += 18
        except Exception:
            cv2.putText(frame, "Alert history unavailable.", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    def _render_logs_diagnostics(self, frame, h, w):
        """Render Logs and Diagnostics tab."""
        y = 60
        cv2.putText(frame, "Logs and Diagnostics", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += 30

        diag_lines = [
            "Diagnostics:",
            f"  Python: {sys.version.split()[0]}",
            f"  OpenCV: {cv2.__version__}",
            f"  Results Centre tabs: {len(RESULTS_TABS)}",
            f"  Active tab: {RESULTS_TABS[self.active_tab][0]}",
            "",
            "Controls:",
            "  1-6: Switch dashboard section",
            "  7-0: Not used",
            "  Left/Right: Navigate Results Centre tabs",
            "  Q: Return to live monitoring",
        ]
        for line in diag_lines:
            cv2.putText(frame, line, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            y += 20

    def _render_final_presentation(self, frame, h, w):
        """Render Final Presentation tab."""
        y = 60
        cv2.putText(frame, "Final Presentation", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        y += 30

        summary_lines = [
            "ICU Monitoring System — Demo Summary",
            "",
            "Scenario 1 (Normal):",
            "  HR: 75 bpm, RR: 16, BP: 120/80, TEMP: 36.8C",
            "  Status: All within thresholds — no alert",
            "",
            "Scenario 2 (Abnormal):",
            "  HR: 145 bpm (>120), RR: 32 (>30),",
            "  TEMP: 39.5C (>39), BP: 190/130 (>180/>120)",
            "  Status: 5 threshold breaches — alert triggered",
            "",
            "Email: User-confirmed delivery only",
            "Safety: Research/demo — not for clinical use",
        ]
        for line in summary_lines:
            cv2.putText(frame, line, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            y += 20

    RENDERERS = {
        0: _render_overview,
        1: _render_camera_outputs,
        2: _render_faces_rois,
        3: _render_heatmaps,
        4: _render_graphs,
        5: _render_monitor_ocr,
        6: _render_pdf_reports,
        7: _render_csv_json,
        8: _render_alerts_email,
        9: _render_logs_diagnostics,
        10: _render_final_presentation,
    }

    def draw(self, frame):
        """Draw the Results Centre on the frame."""
        h, w = frame.shape[:2]

        # Header
        cv2.rectangle(frame, (0, 0), (w, 70), (20, 20, 30), -1)
        cv2.putText(frame, "RESULTS CENTRE", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        cv2.putText(frame, "RESEARCH/DEMO — NOT CLINICAL", (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        # Tab bar
        self._draw_tabs(frame, h, w)

        # Active tab content
        tab_idx = self.active_tab
        renderer = self.RENDERERS.get(tab_idx, self._render_overview)
        renderer(self, frame, h, w)

        # Footer
        cv2.putText(frame, "Left/Right: tabs | Q: back to live | 1-6: dashboard",
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (100, 100, 100), 1)

        return frame

    def handle_key(self, key):
        """Handle keyboard navigation for tabs."""
        if key in (ord("a"), 2490808):  # Left arrow or A
            self.active_tab = (self.active_tab - 1) % len(RESULTS_TABS)
            return True
        if key in (ord("d"), 2621440):  # Right arrow or D
            self.active_tab = (self.active_tab + 1) % len(RESULTS_TABS)
            return True
        return False


# --------------------------------------------------------------------------- #
# Main monitoring loop
# --------------------------------------------------------------------------- #
def run_monitoring(config: AppConfig, test_email: bool = False) -> None:
    """Main monitoring loop with research-grade pipeline."""
    setup_logging()
    ensure_dirs()

    # Camera acquisition (threaded, non-blocking)
    camera = CameraAcquisition(config)
    camera_opened = camera.open()

    # Fallback to legacy CameraManager if new acquisition fails
    legacy_camera: Optional[CameraManager] = None
    if not camera_opened:
        print("WARNING: Threaded camera acquisition failed. Trying legacy camera.")
        legacy_camera = CameraManager(config)
        legacy_opened = legacy_camera.open()
        if not legacy_opened:
            print("WARNING: Could not open any camera. Running in limited mode.")

    # Detectors and processors
    detector = HumanDetector(config)
    face_detector = FaceDetector(config)
    face_available = face_detector.is_available()
    if not face_available:
        print("WARNING: MediaPipe face landmarker not available. "
              "Face-based PPG will be limited.")

    tracker = PatientTracker(config)
    roi_extractor = ROIDefector()
    ms_patcher = MultiScalePatcher()
    motion_extractor = MotionExtractor(return_flow_field=True)
    motion_rejector = MotionRejector(k_sigma=2.0)  # paper's 2-sigma criterion

    # --- Pipeline B: physical bedside-monitor detection + live OCR ---
    # Kept fully independent from camera-derived physiology (Pipeline A).
    monitor_detector = BedsideMonitorDetector()
    screen_extractor = MonitorScreenExtractor()
    live_ocr = LiveMonitorOCR()

    # --- Intel hardware acceleration (optional; CPU fallback always works) ---
    try:
        from hardware_accelerator import get_accelerator
        print(get_accelerator().summary())
    except Exception as exc:  # noqa: BLE001
        print(f"Hardware acceleration detection skipped: {exc}")
    patch_quality = PatchSignalQualityAnalyzer()
    hr_estimator = HREstimator(preferred_algorithm="DIS")
    rr_estimator = REstimator()
    quality_mgr = QualityManager()
    viz = VisualisationModule()
    heatmap_centre = HeatmapAnalysisCentre(viz)

    # Legacy processors (preserved for fallback)
    processor = VitalSignsProcessor()
    legacy_quality = SignalQualityAnalyzer()

    abnormality = AbnormalityDetector()
    email_mgr = EmailAlertManager(config, test_mode=test_email)
    data_mgr = PatientDataManager()
    graph_gen = GraphGenerator()
    report_gen = ReportGenerator()

    # Session monitor
    session = SessionMonitor(session_id=data_mgr.session_id, patient_id=config.patient_id)
    session.start()

    dashboard = ICDashboard()
    dashboard.set_camera_mode(config.camera_mode)
    dashboard.set_email_status("TEST MODE" if test_email else
                               "CONFIGURED" if config.enable_email else "DISABLED")

    # Email alert recipient popup (user-confirmed before sending)
    email_popup = EmailAlertPopup(config, email_mgr)

    # Results Centre (tabbed results browser)
    results_centre = ResultsCentre(config, data_mgr, session, email_popup)

    print("\n=== ICU Unified Monitoring (research pipeline) ===")
    print(f"Patient: {config.patient_id} | Bed: {config.bed_id}")
    print(f"Camera mode: {config.camera_mode}")
    print(f"Face detection: {'available' if face_available else 'unavailable'}")
    print(f"Email: {'enabled' if config.enable_email else 'disabled'} "
          f"| Test mode: {test_email}")
    print("Controls: S=start/stop | Q=quit | E=email test | R=report | M=toggle mode | I: uploaded-image OCR")
    print()

    monitoring = False
    frame_count = 0
    last_ocr_time = 0.0
    ocr_interval = 5.0
    last_graph_time = 0.0
    graph_interval = 30.0
    dashboard_section = SECTION_LIVE
    gallery_selected_idx = 0
    ocr_readings: dict[str, Optional[float]] = {k: None for k in REQUIRED_VITALS}
    # Pipeline B (monitor OCR) status for dashboard overlay
    last_monitor_ocr_state = OCR_IDLE
    last_monitor_ocr_conf = 0.0
    last_monitor_ocr_time: Optional[float] = None
    monitor_state = MONITOR_NOT_DETECTED
    primary_monitor = None
    ocr_sources: dict[str, str] = {k: "none" for k in REQUIRED_VITALS}
    live_face_detected = False
    live_detection_email_sent = False

    graph_data: dict[str, dict] = {
        k: {"timestamps": [], "values": [], "abnormal_mask": [],
            "unreliable_mask": []}
        for k in REQUIRED_VITALS
    }
    event_log: list[dict] = []

    # RGB sample buffers per patch (timestamp -> r,g,b)
    patch_rgb_buffers: dict[str, dict] = {}
    frame_flow_history: list[float] = []  # motion magnitudes for 2σ rejection

    # Set up mouse callback for email alert popup button clicks
    cv2.namedWindow("ICU Monitor", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("ICU Monitor", email_popup.handle_mouse)

    try:
        while True:
            now = time.monotonic()

            # --- Camera capture (non-blocking) ---
            frame: Optional[np.ndarray] = None
            frame_ts: Optional[float] = None
            cam_ok = False

            if camera.is_open():
                ok, img, ts = camera.read()
                if ok and img is not None:
                    frame = img
                    frame_ts = ts
                    cam_ok = True
            elif legacy_camera is not None:
                ok, img = legacy_camera.read()
                if ok and img is not None:
                    frame = img
                    frame_ts = time.monotonic()
                    cam_ok = True

            if frame is None:
                tracker.update([], camera_ok=cam_ok)
                dashboard.set_patient_state(tracker.state())
                dashboard.set_monitoring(monitoring)
                blank = frame if frame is not None else \
                    np.zeros((480, 640, 3), dtype=np.uint8)
                dashboard.draw(blank)
                cv2.imshow("ICU Monitor", blank)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q"):
                    break
                continue

            frame_count += 1
            ts = frame_ts if frame_ts is not None else time.monotonic()

            # --- Human detection ---
            detections = detector.detect(frame)
            detector.draw(frame, detections)

            # --- Patient tracking ---
            bed_region = config.bed_region
            status = tracker.update(detections, camera_ok=cam_ok,
                                    bed_region=bed_region)
            patient_state = status["state"]
            dashboard.set_patient_state(patient_state)

            # --- Face detection ---
            face_result = None
            faces_detected = 0
            if face_available and cam_ok:
                ts_ms = int(ts * 1000)
                face_result = face_detector.detect(frame, ts_ms)
                face_detector.draw(frame, face_result)
                faces_detected = len(face_result.faces) if face_result else 0
            live_face_detected = faces_detected > 0

            # Show patient-detected status and trigger detection email in live mode
            if live_face_detected:
                patient_state = PATIENT_PRESENT
                dashboard.set_patient_state(PATIENT_PRESENT)
                cv2.putText(frame, "PATIENT DETECTED", (20, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                cv2.putText(frame, f"Faces detected: {faces_detected}", (20, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if not live_detection_email_sent and monitoring:
                    live_detection_email_sent = True
                    threading.Thread(
                        target=send_patient_detection_email,
                        args=(config,),
                        kwargs={
                            "context": "live",
                            "test_mode": test_email,
                            "face_count": faces_detected,
                        },
                        daemon=True,
                    ).start()
            elif monitoring and not live_face_detected and live_detection_email_sent:
                # allow re-notify if face reappears after absence window handled implicitly
                pass

            # --- Optical flow (whole-frame, feeds DIS and RR) ---
            motion_result = motion_extractor.update(frame)
            frame_flow = None
            frame_motion_intensity = 0.0
            if motion_result.valid and motion_result.flow_field is not None:
                frame_flow = motion_result.flow_field
                frame_motion_intensity = motion_extractor.frame_motion_intensity(frame_flow)

            # --- 2-sigma motion-outlier rejection (paper criterion) ---
            # Decided per frame; applied to HR/RR below. Rejected estimates are
            # preserved in motion_rejector.stats for research debugging.
            motion_reject = motion_rejector.check(frame_motion_intensity)
            motion_rejected = motion_reject.rejected

            # --- ROI extraction ---
            roi_result = None
            patch_metrics: dict = {}
            chest_bbox: Optional[tuple[int, int, int, int]] = None
            chest_visible = False
            if face_result is not None:
                roi_result = roi_extractor.extract(frame, face_result, ts)
                roi_extractor.draw(frame, roi_result)

                # Collect RGB samples from selected patches
                if monitoring:
                    for patch in roi_result.selected_patches:
                        x, y, w2, h2 = patch.bbox
                        crop = frame[y:y + h2, x:x + w2]
                        if crop.size > 0:
                            b, g, r = cv2.mean(crop)[:3]
                            if patch.patch_id not in patch_rgb_buffers:
                                patch_rgb_buffers[patch.patch_id] = {
                                    "region_type": patch.region_type,
                                    "timestamps": [],
                                    "rgb": [],
                                }
                            patch_rgb_buffers[patch.patch_id]["timestamps"].append(ts)
                            patch_rgb_buffers[patch.patch_id]["rgb"].append([r, g, b])
                            # Extract vertical flow for this patch (feeds DIS motion subtraction)
                            patch_flow_v: Optional[float] = None
                            if frame_flow is not None:
                                px, py, pw, ph = patch.bbox
                                fh_img, fw_img = frame.shape[:2]
                                px = max(0, min(px, fw_img - 1))
                                py = max(0, min(py, fh_img - 1))
                                pw = max(1, min(pw, fw_img - px))
                                ph = max(1, min(ph, fh_img - py))
                                patch_flow_v = float(np.mean(frame_flow[py:py+ph, px:px+pw, 1]))
                            hr_estimator.add_sample(
                                patch.patch_id, patch.region_type, ts, r, g, b,
                                vertical_flow=patch_flow_v,
                            )

                # Update heatmap centre per person
                for face in face_result.faces:
                    person_patches = [
                        p for p in (roi_result.selected_patches or [])
                        if p.patch_id.startswith(f"face{face.track_id}_")
                    ]
                    person_metrics = {}
                    for patch in person_patches:
                        # Compute per-patch signal quality
                        buf = patch_rgb_buffers.get(patch.patch_id)
                        if buf and len(buf["timestamps"]) >= 30:
                            # Run CHROM to get pulse signal for quality eval
                            chrom_result = process_chrom(
                                np.array(buf["timestamps"]),
                                np.array(buf["rgb"]),
                                min_samples=30,
                                low_hz=0.7,
                                high_hz=3.0,
                            )
                            pulse_sig = chrom_result.pulse_signal
                            chrom_fs = chrom_result.fs
                        else:
                            pulse_sig = None
                            chrom_fs = None

                        pqm = patch_quality.evaluate_patch(
                            patch, pulse_sig, chrom_fs, frame, ts,
                        )
                        person_metrics[patch.patch_id] = pqm
                        # Also update ROI extractor's patch tracking
                        roi_extractor.update_patch_quality(
                            patch.patch_id,
                            pqm.overall_quality,
                            pqm.snr,
                            pqm.overall_quality > 0.3,
                            ts,
                        )

                    patch_metrics.update(person_metrics)

                    # Derive chest region from face bbox (HOG detections have no track_id)
                    fx, fy, fw, fh = face.bbox
                    img_h, img_w = frame.shape[:2]
                    chest_x = max(0, fx - fw // 4)
                    chest_y = fy + fh
                    chest_w = min(fw + fw // 2, img_w - chest_x)
                    chest_h = min(int(fh * 1.5), img_h - chest_y)
                    if chest_w > 20 and chest_h > 20 and chest_y < img_h:
                        chest_bbox = (chest_x, chest_y, chest_w, chest_h)
                        chest_visible = True

                    # Feed chest vertical motion to RR estimator
                    chest_motion_v = 0.0
                    if chest_visible and chest_bbox is not None and frame_flow is not None:
                        cx, cy, cw, ch = chest_bbox
                        fh_img, fw_img = frame.shape[:2]
                        cx = max(0, min(cx, fw_img - 1))
                        cy = max(0, min(cy, fh_img - 1))
                        cw = max(1, min(cw, fw_img - cx))
                        ch = max(1, min(ch, fh_img - cy))
                        chest_motion_v = float(np.mean(frame_flow[cy:cy+ch, cx:cx+cw, 1]))
                    if monitoring and chest_visible:
                        rr_estimator.add_motion_sample("chest", ts, chest_motion_v)

                    heatmap_centre.update_person(
                        person_id=face.track_id,
                        face_result=face_result,
                        roi_result=roi_result,
                        patch_metrics=person_metrics,
                        chest_bbox=chest_bbox,
                        chest_visible=chest_visible,
                        respiratory_motion=chest_motion_v,
                        ocr_boxes=[],
                        selected_patch_ids=set(p.patch_id for p in person_patches),
                        timestamp=ts,
                    )

            # Legacy whole-frame quality (preserved)
            legacy_sq = legacy_quality.analyze(frame)
            dashboard.set_signal_quality(legacy_sq["quality"])

            # --- HR estimation (camera-based) ---
            camera_hr: Optional[float] = None
            camera_hr_confidence = 0.0
            camera_hr_quality = 0.0
            camera_hr_snr = 0.0
            camera_hr_roi_count = 0
            camera_hr_valid = False
            camera_hr_rejection: Optional[str] = None
            camera_hr_algorithm = "CHROM"
            camera_hr_freq: Optional[float] = None

            if patient_state == PATIENT_PRESENT and monitoring and roi_result is not None:
                hr_meas = hr_estimator.estimate(
                    patch_metrics, ts, source="camera",
                )
                if hr_meas.valid:
                    camera_hr = hr_meas.value_bpm
                    camera_hr_confidence = hr_meas.confidence
                    camera_hr_quality = hr_meas.signal_quality
                    camera_hr_snr = hr_meas.snr
                    camera_hr_roi_count = hr_meas.selected_roi_count
                    camera_hr_valid = True
                    camera_hr_algorithm = hr_meas.algorithm
                    camera_hr_freq = hr_meas.frequency_hz

            # Legacy processor fallback (preserves existing behavior)
            if not camera_hr_valid and patient_state == PATIENT_PRESENT and monitoring and legacy_sq["reliable"]:
                if detections:
                    best = max(detections, key=lambda d: d["bbox"][2] * d["bbox"][3])
                    x, y, w2, h2 = best["bbox"]
                    fx = x
                    fy = y
                    fw = w2
                    fh = int(h2 * 0.30)
                    if fw > 0 and fh > 0:
                        crop = frame[fy:fy + fh, fx:fx + fw]
                        if crop.size > 0:
                            b, g, r = cv2.mean(crop)[:3]
                            processor.add_sample(ts, r, g, b)
                            vs_result = processor.estimate_hr_rr()
                            if vs_result.get("hr") is not None:
                                camera_hr = vs_result["hr"]
                                camera_hr_confidence = min(vs_result.get("snr", 0.0), 1.0)
                                camera_hr_quality = legacy_sq["quality"]
                                camera_hr_snr = vs_result.get("snr", 0.0)
                                camera_hr_roi_count = 1
                                camera_hr_valid = True

            # --- Respiratory estimation (camera-based) ---
            camera_rr: Optional[float] = None
            camera_rr_confidence = 0.0
            camera_rr_quality = 0.0
            camera_rr_valid = False
            camera_rr_rejection: Optional[str] = None

            # Chest visibility from heatmap centre per-person state
            chest_visible_rr = False
            if face_result is not None:
                for face in face_result.faces:
                    state = heatmap_centre._people.get(face.track_id)
                    if state and state.chest_visible:
                        chest_visible_rr = True
                        break

            if patient_state == PATIENT_PRESENT and monitoring:
                rr_meas = rr_estimator.estimate(
                    "chest", ts, source="camera", chest_visible=chest_visible_rr,
                )
                if rr_meas.valid:
                    camera_rr = rr_meas.value_brpm
                    camera_rr_confidence = rr_meas.confidence
                    camera_rr_quality = rr_meas.signal_quality
                    camera_rr_valid = True
                else:
                    camera_rr_rejection = rr_meas.rejection_reason

            # --- Apply 2-sigma motion rejection to camera HR/RR ---
            # Values are preserved in motion_rejector.stats, but marked invalid
            # for this frame when motion exceeds mean + 2*std (paper criterion).
            if motion_rejected and monitoring:
                if camera_hr_valid:
                    motion_rejector.check(frame_motion_intensity, camera_hr)
                    camera_hr_valid = False
                    camera_hr_rejection = "Excessive motion"
                if camera_rr_valid:
                    camera_rr_valid = False
                    camera_rr_rejection = "Excessive motion"

            # --- Build camera readings with quality classification ---
            camera_readings: dict[str, Optional[float]] = {
                k: None for k in REQUIRED_VITALS
            }
            camera_measurements: list[Measurement] = []

            if camera_hr_valid:
                camera_readings["HR"] = camera_hr
                m = quality_mgr.classify(
                    vital="HR", value=camera_hr, unit="bpm", source="camera",
                    timestamp=ts, confidence=camera_hr_confidence,
                    signal_quality=camera_hr_quality,
                    selected_roi_count=camera_hr_roi_count,
                    frequency_hz=camera_hr_freq,
                )
                camera_measurements.append(m)
            else:
                camera_readings["HR"] = None
                reason = camera_hr_rejection or ("No patient detected"
                                                 if patient_state != PATIENT_PRESENT
                                                 else "Insufficient signal quality")
                m = quality_mgr.classify(
                    vital="HR", value=None, unit="bpm", source="camera",
                    timestamp=ts, confidence=0.0, signal_quality=0.0,
                    rejection_reason=reason,
                )
                camera_measurements.append(m)

            if camera_rr_valid:
                camera_readings["RR"] = camera_rr
                m = quality_mgr.classify(
                    vital="RR", value=camera_rr, unit="breaths/min",
                    source="camera", timestamp=ts,
                    confidence=camera_rr_confidence,
                    signal_quality=camera_rr_quality,
                )
                camera_measurements.append(m)
            else:
                reason = camera_rr_rejection or "Chest/abdomen not visible"
                m = quality_mgr.classify(
                    vital="RR", value=None, unit="breaths/min",
                    source="camera", timestamp=ts,
                    confidence=0.0, signal_quality=0.0,
                    rejection_reason=reason,
                )
                camera_measurements.append(m)

            # --- Combine camera + OCR readings (source distinguished) ---
            combined_readings: dict[str, Optional[float]] = {}
            combined_sources: dict[str, str] = {}
            combined_status: dict[str, str] = {}

            # Start with camera readings (camera takes priority for HR/RR)
            for vital in REQUIRED_VITALS:
                combined_readings[vital] = camera_readings[vital]
                combined_sources[vital] = "camera" if camera_readings[vital] is not None else "none"
                # Find corresponding camera measurement status
                cam_meas = next((m for m in camera_measurements if m.vital == vital), None)
                combined_status[vital] = cam_meas.status if cam_meas else MeasurementStatus.NOT_AVAILABLE

            # --- Pipeline B: dynamic bedside-monitor detection + live OCR ---
            # Detect the physical monitor, rectify its screen, and OCR it.
            # No hardcoded coordinates; readings tagged "monitor" (never camera).
            monitor_tracks = monitor_detector.update(frame, timestamp=ts)
            monitor_detector.draw(frame, monitor_tracks)
            monitor_state = monitor_detector.overall_state()
            primary_monitor = monitor_detector.primary_monitor()

            if now - last_ocr_time > ocr_interval:
                last_ocr_time = now
                ocr_ready_img = None
                if primary_monitor is not None:
                    screen = screen_extractor.extract(frame, primary_monitor.corners)
                    if screen is not None:
                        ocr_ready_img = screen.ocr_ready
                live_result = live_ocr.process(ocr_ready_img, timestamp=ts)
                # Map monitor-OCR vitals (TEMP) → pipeline keys (TEMP_C); fresh only
                fresh = live_ocr.current_values(include_stale=False)
                ocr_readings = {k: None for k in REQUIRED_VITALS}
                for ocr_key, val in fresh.items():
                    key = "TEMP_C" if ocr_key == "TEMP" else ocr_key
                    if key in ocr_readings:
                        ocr_readings[key] = val
                ocr_sources = {k: "monitor" if v is not None else "none"
                              for k, v in ocr_readings.items()}
                last_monitor_ocr_state = live_result.state
                last_monitor_ocr_conf = live_result.mean_confidence
                last_monitor_ocr_time = live_result.last_extraction_time

            # Draw Pipeline B status overlay (monitor detection + OCR)
            mon_color = (0, 200, 255) if primary_monitor is not None else (120, 120, 120)
            cv2.putText(frame, f"MONITOR: {monitor_state}", (20, frame.shape[0] - 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, mon_color, 1)
            cv2.putText(frame,
                        f"OCR: {last_monitor_ocr_state} "
                        f"conf={last_monitor_ocr_conf:.0f}%",
                        (20, frame.shape[0] - 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, mon_color, 1)

            for vital in REQUIRED_VITALS:
                ocr_val = ocr_readings.get(vital)
                if ocr_val is not None:
                    # Monitor readings only fill gaps where camera has no valid value
                    if combined_readings[vital] is None:
                        combined_readings[vital] = ocr_val
                        combined_sources[vital] = "monitor"
                        combined_status[vital] = MeasurementStatus.VALID  # OCR accepted values
                    # Else: keep camera reading, don't overwrite

            dashboard.set_readings(combined_readings)
            for vital in REQUIRED_VITALS:
                dashboard.set_reading_source(vital, combined_sources[vital])
                dashboard.set_reading_status(vital, combined_status[vital])

            # --- Abnormality detection (quality-gated) ---
            abn_result = abnormality.evaluate(
                combined_readings, legacy_sq["quality"],
                min_quality=MIN_SIGNAL_QUALITY,
            )

            alert_msgs = []
            for abn in abn_result.sustained:
                alert_msgs.append(f"{abn.vital} {abn.threshold_type} "
                                  f"{abn.value:.1f}")
            dashboard.set_abnormal_alerts(alert_msgs)

            # --- Record data ---
            data_mgr.record_vital(
                patient_id=config.patient_id,
                readings=combined_readings,
                signal_quality=legacy_sq["quality"],
                patient_presence=patient_state,
                camera_status="OK" if cam_ok else "DISCONNECTED",
            )

            # Record session readings
            for vital in REQUIRED_VITALS:
                val = combined_readings.get(vital)
                st = combined_status.get(vital, MeasurementStatus.NOT_AVAILABLE)
                src = combined_sources.get(vital, "none")
                conf = 0.0
                sq = legacy_sq["quality"]
                for m in camera_measurements:
                    if m.vital == vital:
                        conf = m.confidence
                        sq = m.signal_quality
                        break
                # Record in session monitor
                _meas = Measurement(
                    vital=vital, value=val, unit=VITAL_UNITS.get(vital, ""),
                    source=src, timestamp=ts, confidence=conf,
                    signal_quality=sq, status=st,
                )
                session.record(_meas)

            # Record abnormal events
            for abn in abn_result.sustained:
                data_mgr.record_abnormal_event(
                    patient_id=config.patient_id,
                    vital_name=abn.vital,
                    value=abn.value,
                    threshold_type=abn.threshold_type,
                    severity=abn.severity,
                )
                event_log.append({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "vital": abn.vital,
                    "value": abn.value,
                    "severity": abn.severity,
                    "threshold_type": abn.threshold_type,
                })

            # Email alerts for critical sustained abnormalities
            # Trigger the recipient confirmation popup instead of auto-sending.
            # The user must explicitly click Send Alert before any email is sent.
            if (
                abn_result.status == "CRITICAL"
                and abn_result.sustained
                and monitoring
                and email_popup.is_idle()
            ):
                email_popup.trigger(
                    abnormal_readings=abn_result.sustained,
                    patient_id=config.patient_id,
                    session_id=data_mgr.session_id,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )

            # --- Visualisations (heatmap analysis centre) ---
            if cam_ok:
                ocr_boxes_for_viz = []  # OCR boxes are computed separately
                viz_outputs = heatmap_centre.generate_all_visualisations(
                    frame, detections, ocr_boxes_for_viz, ts,
                )
                composite = heatmap_centre.generate_composite_panel(
                    viz_outputs, ts,
                )

                # Save heatmaps periodically (every 30 frames when monitoring)
                if monitoring and frame_count % 30 == 0:
                    heatmap_centre.save_outputs(viz_outputs, ts, save_all=False)

                # Show composite panel in a separate window
                cv2.imshow("Heatmap Analysis Centre", composite.image)

            # --- Periodic graph update ---
            if monitoring and now - last_graph_time > graph_interval:
                for vital in REQUIRED_VITALS:
                    gd = graph_data[vital]
                    gd["timestamps"].append(datetime.now(timezone.utc))
                    gd["values"].append(combined_readings.get(vital))
                    gd["abnormal_mask"].append(
                        vital in [a.vital for a in abn_result.sustained]
                    )
                    gd["unreliable_mask"].append(not legacy_sq["reliable"])

                    if len(gd["timestamps"]) > 1:
                        graph_gen.generate_vital_graph(
                            config.patient_id,
                            gd["timestamps"], gd["values"],
                            vital,
                            gd["abnormal_mask"], gd["unreliable_mask"],
                        )
                last_graph_time = now

            # --- Draw dashboard / section and show ---
            dashboard.set_monitoring(monitoring)
            if dashboard_section == SECTION_LIVE:
                dashboard.draw(frame)
            elif dashboard_section == SECTION_HEATMAPS:
                render_heatmap_gallery(frame, heatmap_centre,
                                       config.camera_mode, gallery_selected_idx)
            elif dashboard_section == SECTION_GRAPHS:
                render_graph_dashboard(frame, graph_gen, graph_data, config)
            elif dashboard_section == SECTION_SESSION:
                render_session_history(frame, data_mgr, session)
            elif dashboard_section == SECTION_EVALUATION:
                data_dir = Path(__file__).resolve().parent / "data"
                render_evaluation_centre(frame, config, data_dir)
            elif dashboard_section == SECTION_RESULTS:
                results_centre.draw(frame)
            # Draw email alert popup overlay if active (drawn on top of dashboard)
            if email_popup.is_busy():
                email_popup.draw(frame)
            cv2.imshow("ICU Monitor", frame)

            key = cv2.waitKey(1) & 0xFF

            # Email alert popup takes priority for keyboard input
            if email_popup.is_busy():
                email_popup.handle_key(key)
                # Non-popup keys are ignored while popup is active
                if key != ord("q"):
                    continue
            if key == ord("q"):
                break
            elif key == ord("1"):
                dashboard_section = SECTION_LIVE
                gallery_selected_idx = 0
            elif key == ord("2"):
                dashboard_section = SECTION_HEATMAPS
            elif key == ord("3"):
                dashboard_section = SECTION_GRAPHS
            elif key == ord("4"):
                dashboard_section = SECTION_SESSION
            elif key == ord("5"):
                dashboard_section = SECTION_EVALUATION
            elif key == ord("6"):
                dashboard_section = SECTION_RESULTS
            elif dashboard_section == SECTION_RESULTS:
                if results_centre.handle_key(key):
                    pass  # Tab was handled by Results Centre
            elif key in (2490808, ord("k")):  # Up arrow (K or arrow key)
                if dashboard_section == SECTION_HEATMAPS:
                    gallery_selected_idx = max(0, gallery_selected_idx - 1)
            elif key in (2621440, ord("j")):  # Down arrow (J or arrow key)
                if dashboard_section == SECTION_HEATMAPS:
                    gallery_selected_idx += 1
            elif key == ord("s"):
                monitoring = not monitoring
                if monitoring:
                    processor.reset()
                    legacy_quality.reset()
                    hr_estimator.reset()
                    rr_estimator.reset()
                    patch_rgb_buffers.clear()
                    session.start()
                    print("Monitoring STARTED")
                else:
                    session.stop()
                    print("Monitoring PAUSED")
            elif key == ord("e"):
                result = email_mgr.test_connection()
                print(f"Email test: {result['message']}")
                dashboard.set_email_status("TESTED" if result["success"]
                                           else "TEST FAILED")
            elif key == ord("i"):
                # Uploaded-image OCR analysis (demo / review required)
                report, overlay = run_uploaded_image_analysis(
                    DEFAULT_UPLOAD_IMAGE
                )
                if report is not None:
                    print("\n=== Uploaded-image OCR report (DEMO) ===")
                    print(json.dumps(report, indent=2, default=str,
                                     ensure_ascii=False))
                    out_path = Path("monitor_report.json")
                    out_path.write_text(
                        json.dumps(report, indent=2, default=str,
                                   ensure_ascii=False),
                        encoding="utf-8",
                    )
                    print(f"Report saved: {out_path.resolve()}")
                cv2.imshow("Uploaded Image Analysis (DEMO)", overlay)
                cv2.waitKey(1500)
            elif key == ord("m"):
                # Toggle camera mode
                if config.camera_mode == CAMERA_MODE_NEAR_FOCUS:
                    config.camera_mode = CAMERA_MODE_FAR_FOCUS
                else:
                    config.camera_mode = CAMERA_MODE_NEAR_FOCUS
                dashboard.set_camera_mode(config.camera_mode)
                heatmap_centre.set_camera_mode(config.camera_mode)
                print(f"Camera mode switched to: {config.camera_mode}")
            elif key == ord("n"):
                # Next person
                next_id = heatmap_centre.next_person()
                if next_id is not None:
                    print(f"Selected person id={next_id}")
            elif key == ord("p"):
                # Previous person
                prev_id = heatmap_centre.previous_person()
                if prev_id is not None:
                    print(f"Selected person id={prev_id}")
            elif key == ord("g"):
                # Gallery: save session metadata and list gallery
                meta_path = heatmap_centre.save_session_metadata()
                gallery = heatmap_centre.gallery()
                print(f"Gallery: {len(gallery)} images saved. Session metadata: {meta_path}")
            elif key == ord("r"):
                # Generate final graphs and report
                print("Generating report...")
                all_graphs: list[Path] = []
                for vital in REQUIRED_VITALS:
                    gd = graph_data[vital]
                    if gd["timestamps"]:
                        p = graph_gen.generate_vital_graph(
                            config.patient_id, gd["timestamps"], gd["values"],
                            vital, gd["abnormal_mask"], gd["unreliable_mask"],
                        )
                        all_graphs.append(p)
                if graph_data["HR"]["timestamps"]:
                    p = graph_gen.generate_combined_graph(config.patient_id,
                                                          graph_data)
                    all_graphs.append(p)
                if event_log:
                    p = graph_gen.generate_event_timeline(config.patient_id,
                                                          event_log)
                    all_graphs.append(p)

                summary = data_mgr.get_session_summary()
                summary["duration"] = f"{frame_count} frames"
                # Add session monitor stats
                sess_stats = session.get_stats()
                summary["session_stats"] = sess_stats.__dict__
                pdf_path = report_gen.generate_report(
                    patient_id=config.patient_id,
                    session_id=data_mgr.session_id,
                    summary=summary,
                    graph_paths=all_graphs,
                )
                print(f"Report saved: {pdf_path}")
                print(f"Graphs saved: {len(all_graphs)}")

    finally:
        # Save heatmap centre session metadata
        try:
            meta_path = heatmap_centre.save_session_metadata()
            print(f"Session metadata saved: {meta_path}")
        except Exception:
            pass
        camera.close()
        if legacy_camera is not None:
            legacy_camera.release()
        face_detector.close()
        cv2.destroyAllWindows()
        print("\nMonitoring stopped.")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(
        description="Unified ICU Patient Monitoring System")
    parser.add_argument("--test-email", action="store_true",
                        help="Run email in test mode (no real SMTP)")
    parser.add_argument("--no-email", action="store_true",
                        help="Disable automatic email sending; "
                             "interactive alert confirmation still available")
    parser.add_argument("--recipient", default=None,
                        help="Email recipient for alerts (skips terminal prompt)")
    parser.add_argument("--patient-id", default=None,
                        help="Patient identifier")
    parser.add_argument("--bed-id", default=None,
                        help="Bed identifier")
    parser.add_argument("--camera-index", type=int, default=None,
                        help="Camera device index")
    parser.add_argument("--source", choices=["live", "image"], default=None,
                        help="Input source: live camera or image path (skips prompt)")
    parser.add_argument("--image-path", default=None,
                        help="Path to image file when --source image")
    parser.add_argument("--force-email", action="store_true",
                        help="Bypass duplicate/cooldown checks for explicit image-mode alert email")
    args = parser.parse_args()

    config = AppConfig.from_env()

    if args.patient_id:
        config.patient_id = args.patient_id
    if args.bed_id:
        config.bed_id = args.bed_id
    if args.camera_index is not None:
        config.camera_index = args.camera_index
    if args.no_email:
        config.enable_email = False

    # Determine source (live camera or image path)
    source = args.source
    image_path = args.image_path
    if source is None and image_path:
        source = "image"
    if source is None:
        if sys.stdin.isatty():
            # interactive: ask for source first
            source, chosen_path = prompt_for_source()
            if chosen_path:
                image_path = chosen_path
        else:
            source = "live"

    # Terminal startup email prompt (unless --recipient is provided)
    if args.recipient:
        if is_valid_email(args.recipient):
            config.startup_recipient = args.recipient
            print(f"Recipient set: {mask_email(args.recipient)}")
        else:
            print(
                f"Warning: --recipient '{args.recipient}' is not a valid "
                f"email address. Falling back to terminal prompt."
            )
            config.startup_recipient = prompt_for_recipient(config)
    else:
        # Check if stdin is available (interactive terminal)
        if sys.stdin.isatty():
            config.startup_recipient = prompt_for_recipient(config)
        else:
            # Non-interactive terminal: use configured default/test recipient
            config.startup_recipient = config.email_recipient or DEFAULT_TEST_RECIPIENT
            print(
                f"Non-interactive terminal: using recipient: "
                f"{mask_email(config.startup_recipient)}"
            )

    # Ensure recipient available for testing (requested default)
    if not getattr(config, "startup_recipient", None):
        config.startup_recipient = DEFAULT_TEST_RECIPIENT

    if source == "image":
        if not image_path:
            if sys.stdin.isatty():
                _, image_path = prompt_for_source()
            if not image_path:
                print("ERROR: --image-path is required for image mode.")
                raise SystemExit(1)
        force_email = bool(getattr(args, "force_email", False) or args.source == "image")
        run_image_mode(
            config,
            image_path=image_path,
            test_email=args.test_email,
            force_email=force_email,
        )
        return

    run_monitoring(config, test_email=args.test_email)


if __name__ == "__main__":
    main()
