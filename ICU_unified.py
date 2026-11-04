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
import time
import cv2
import logging
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Set

# Existing project modules (preserved)
from monitor_parser import parse_monitor_readings
from alert_rules import evaluate_demo_alerts, DemoThresholds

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
from signal_processor import process_chrom, process_pos
from signal_quality import SignalQualityAnalyzer as PatchSignalQualityAnalyzer
from hr_estimator import HREstimator, HRMeasurement
from rr_estimator import REstimator, RRMeasurement
from quality_manager import QualityManager, Measurement, MeasurementStatus
from visualisation import VisualisationModule
from session_monitor import SessionMonitor
from heatmap_centre import HeatmapAnalysisCentre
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
        cv2.putText(overlay, "S: start/stop | Q: quit | E: email test | R: report | M: toggle mode",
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
    patch_quality = PatchSignalQualityAnalyzer()
    hr_estimator = HREstimator()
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

    print("\n=== ICU Unified Monitoring (research pipeline) ===")
    print(f"Patient: {config.patient_id} | Bed: {config.bed_id}")
    print(f"Camera mode: {config.camera_mode}")
    print(f"Face detection: {'available' if face_available else 'unavailable'}")
    print(f"Email: {'enabled' if config.enable_email else 'disabled'} "
          f"| Test mode: {test_email}")
    print("Controls: S=start/stop | Q=quit | E=email test | R=report | M=toggle mode")
    print()

    monitoring = False
    frame_count = 0
    last_ocr_time = 0.0
    ocr_interval = 5.0
    last_graph_time = 0.0
    graph_interval = 30.0
    ocr_readings: dict[str, Optional[float]] = {k: None for k in REQUIRED_VITALS}
    ocr_sources: dict[str, str] = {k: "none" for k in REQUIRED_VITALS}

    graph_data: dict[str, dict] = {
        k: {"timestamps": [], "values": [], "abnormal_mask": [],
            "unreliable_mask": []}
        for k in REQUIRED_VITALS
    }
    event_log: list[dict] = []

    # RGB sample buffers per patch (timestamp -> r,g,b)
    patch_rgb_buffers: dict[str, dict] = {}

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
            if face_available and cam_ok:
                ts_ms = int(ts * 1000)
                face_result = face_detector.detect(frame, ts_ms)
                face_detector.draw(frame, face_result)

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
                            hr_estimator.add_sample(
                                patch.patch_id, patch.region_type, ts, r, g, b,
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

                    # Detect chest region from person bbox (upper body)
                    det_for_face = next(
                        (d for d in detections if d.get("track_id") == face.track_id),
                        None,
                    )
                    if det_for_face:
                        x, y, w2, h2 = det_for_face["bbox"]
                        # Chest region: below the face, roughly 1-2 face heights down
                        chest_x = x
                        chest_y = y + h2
                        chest_w = w2
                        chest_h = int(h2 * 1.5)
                        chest_bbox = (chest_x, chest_y, chest_w, chest_h)
                        chest_visible = True

                    heatmap_centre.update_person(
                        person_id=face.track_id,
                        face_result=face_result,
                        roi_result=roi_result,
                        patch_metrics=person_metrics,
                        chest_bbox=chest_bbox,
                        chest_visible=chest_visible,
                        respiratory_motion=0.0,
                        ocr_boxes=[],
                        selected_patch_ids=set(p.patch_id for p in person_patches),
                        timestamp=ts,
                    )

            # Legacy whole-frame quality (preserved)
            legacy_sq = legacy_quality.analyze(frame)
            dashboard.set_signal_quality(legacy_sq["quality"])
            sq_result["quality"] = legacy_sq["quality"]
            sq_result["reliable"] = legacy_sq["reliable"]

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

            # Overlay OCR readings for vitals camera doesn't have
            # (BP, SpO2, TEMP from monitor; camera doesn't produce these)
            if now - last_ocr_time > ocr_interval:
                ocr_readings = ocr_readings_from_frame(frame)
                last_ocr_time = now
                ocr_sources = {k: "monitor" if v is not None else "none"
                              for k, v in ocr_readings.items()}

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
            if abn_result.status == "CRITICAL" and abn_result.sustained and monitoring:
                email_result = email_mgr.send_critical_alert(
                    patient_id=config.patient_id,
                    abnormal_readings=[{
                        "vital": a.vital, "value": a.value,
                        "threshold_type": a.threshold_type,
                        "threshold_value": a.threshold_value,
                        "severity": a.severity,
                    } for a in abn_result.sustained],
                    expected_ranges={
                        k: f"{CRITICAL_THRESHOLDS[k].get('low','-')}-{CRITICAL_THRESHOLDS[k].get('high','-')}"
                        for k in CRITICAL_THRESHOLDS
                    },
                    patient_presence=patient_state,
                    signal_quality=f"{legacy_sq['quality']:.2f}",
                )
                dashboard.set_email_status("SENT" if email_result["delivered"]
                                           else f"FAILED: {email_result.get('error','')}")
                if email_result["delivered"]:
                    data_mgr.record_email_alert(
                        patient_id=config.patient_id,
                        subject=email_result["subject"],
                        delivered=True,
                    )
                else:
                    data_mgr.record_email_alert(
                        patient_id=config.patient_id,
                        subject=email_result["subject"],
                        delivered=False,
                        error_message=email_result.get("error"),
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

            # --- Draw dashboard and show ---
            dashboard.set_monitoring(monitoring)
            dashboard.draw(frame)
            cv2.imshow("ICU Monitor", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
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
                        help="Disable email alerts")
    parser.add_argument("--patient-id", default=None,
                        help="Patient identifier")
    parser.add_argument("--bed-id", default=None,
                        help="Bed identifier")
    parser.add_argument("--camera-index", type=int, default=None,
                        help="Camera device index")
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

    run_monitoring(config, test_email=args.test_email)


if __name__ == "__main__":
    main()
