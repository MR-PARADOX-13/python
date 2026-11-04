#!/usr/bin/env python3
"""
ICU monitor photo OCR + demo-threshold email alerts.

Prototype only: not for clinical decisions or real patient monitoring.
OCR can misread values. Verify every reading with a qualified person.
Automatic email is OFF unless explicitly enabled in .env.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import smtplib
import ssl
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import cv2
import pytesseract
from dotenv import load_dotenv

# Prototype/demo thresholds only — not clinical guidance.
THRESHOLDS = {
    "HR": {"low": 50, "high": 120},
    "SPO2": {"low": 92},
    "RR": {"low": 8, "high": 30},
    "TEMP_C": {"low": 35.0, "high": 39.0},
    "BP_SYS": {"high": 180},
    "BP_DIA": {"high": 120},
}
REQUIRED = ("HR", "SPO2", "RR", "TEMP_C", "BP_SYS", "BP_DIA")
OUT_DIR = Path("monitor_output")
STATE_FILE = OUT_DIR / ".sent_demo_alerts.json"


def preprocess_variants(image_path: Path) -> list[Any]:
    """Make several full-image variants; no manual cropping required."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not open image: {image_path}")
    h, w = image.shape[:2]
    scale = max(1.0, min(3.0, 1600 / max(w, h)))
    if scale > 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    sharpen = cv2.addWeighted(clahe, 1.5, cv2.GaussianBlur(clahe, (0, 0), 2), -0.5, 0)
    _, otsu = cv2.threshold(sharpen, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return [gray, clahe, sharpen, otsu]


def run_ocr(image_path: Path) -> tuple[str, list[dict[str, Any]]]:
    variants = preprocess_variants(image_path)
    outputs: list[dict[str, Any]] = []
    for idx, img in enumerate(variants):
        # PSM 11 works reasonably for scattered labels/numbers on monitor screens.
        text = pytesseract.image_to_string(img, config="--oem 3 --psm 11")
        outputs.append({"variant": idx, "text": text})
    combined = "\n".join(x["text"] for x in outputs)
    return combined, outputs


def _find_number(patterns: list[str], text: str, flags: int = re.IGNORECASE) -> float | None:
    for pattern in patterns:
        matches = list(re.finditer(pattern, text, flags))
        if matches:
            raw = matches[-1].group(1).replace(",", ".")
            try:
                return float(raw)
            except ValueError:
                pass
    return None


def parse_readings(text: str) -> dict[str, Any]:
    """Extract labelled values from OCR text; intentionally conservative."""
    # Normalize common OCR confusions only in a temporary searchable string.
    t = text.replace("O", "0").replace("o", "0").replace("|", "1")
    readings: dict[str, Any] = {}

    readings["HR"] = _find_number([
        r"\bHR\b[^\d]{0,25}(\d{2,3})",
        r"HEART\s*RATE[^\d]{0,25}(\d{2,3})",
    ], t)
    readings["SPO2"] = _find_number([
        r"SPO\s*2[^\d]{0,20}(\d{2,3})\s*%?",
        r"SPO2[^\d]{0,20}(\d{2,3})",
    ], t)
    readings["RR"] = _find_number([
        r"\bRR\b[^\d]{0,20}(\d{1,2})",
        r"RESP(?:IRATION)?[^\d]{0,25}(\d{1,2})",
    ], t)
    temp = _find_number([
        r"\bTEMP(?:ERATURE)?\b[^\d]{0,30}(\d{2}(?:\.\d{1,2})?)",
        r"(\d{2}\.\d)\s*°?\s*C\b",
    ], t)
    # If OCR text explicitly includes Fahrenheit, convert to Celsius.
    if temp is not None and re.search(r"\bTEMP\b.{0,30}°?\s*F\b", t, re.I):
        temp = (temp - 32) * 5 / 9
    readings["TEMP_C"] = round(temp, 2) if temp is not None else None

    bp_matches = list(re.finditer(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b", t))
    if bp_matches:
        # Blood pressure is usually the only slash pair on the monitor.
        readings["BP_SYS"] = int(bp_matches[-1].group(1))
        readings["BP_DIA"] = int(bp_matches[-1].group(2))
    else:
        readings["BP_SYS"] = None
        readings["BP_DIA"] = None

    return readings


def validate(readings: dict[str, Any]) -> list[str]:
    errors = []
    for key in REQUIRED:
        value = readings.get(key)
        if value is None:
            errors.append(f"Missing or unreadable: {key}")
    bounds = {
        "HR": (20, 250), "SPO2": (0, 100), "RR": (1, 100),
        "TEMP_C": (25, 45), "BP_SYS": (30, 300), "BP_DIA": (20, 200),
    }
    for key, (lo, hi) in bounds.items():
        value = readings.get(key)
        if value is not None and not (lo <= value <= hi):
            errors.append(f"Implausible parsed value for {key}: {value}")
    sys_bp, dia_bp = readings.get("BP_SYS"), readings.get("BP_DIA")
    if sys_bp is not None and dia_bp is not None and sys_bp <= dia_bp:
        errors.append("Blood pressure systolic value is not greater than diastolic")
    return errors


def evaluate(readings: dict[str, Any], errors: list[str]) -> tuple[str, list[str]]:
    if errors:
        return "REVIEW_REQUIRED", []
    reasons = []
    for key in ("HR", "RR"):
        val = readings[key]
        limits = THRESHOLDS[key]
        if val < limits["low"]:
            reasons.append(f"{key} {val} below demo threshold {limits['low']}")
        if val > limits["high"]:
            reasons.append(f"{key} {val} above demo threshold {limits['high']}")
    if readings["SPO2"] < THRESHOLDS["SPO2"]["low"]:
        reasons.append(f"SPO2 {readings['SPO2']} below demo threshold {THRESHOLDS['SPO2']['low']}%")
    if readings["TEMP_C"] < THRESHOLDS["TEMP_C"]["low"] or readings["TEMP_C"] > THRESHOLDS["TEMP_C"]["high"]:
        reasons.append(f"TEMP {readings['TEMP_C']}°C outside demo thresholds 35.0–39.0°C")
    if readings["BP_SYS"] > THRESHOLDS["BP_SYS"]["high"]:
        reasons.append(f"BP systolic {readings['BP_SYS']} above demo threshold {THRESHOLDS['BP_SYS']['high']}")
    if readings["BP_DIA"] > THRESHOLDS["BP_DIA"]["high"]:
        reasons.append(f"BP diastolic {readings['BP_DIA']} above demo threshold {THRESHOLDS['BP_DIA']['high']}")
    return ("DEMO_ALERT" if reasons else "NO_DEMO_THRESHOLD_TRIGGERED"), reasons


def already_sent(fingerprint: str) -> bool:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(STATE_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        data = {}
    return fingerprint in data


def mark_sent(fingerprint: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(STATE_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        data = {}
    data[fingerprint] = datetime.now().astimezone().isoformat()
    # Keep only the newest 500 fingerprints.
    data = dict(list(data.items())[-500:])
    STATE_FILE.write_text(json.dumps(data, indent=2))


def send_email(subject: str, body: str) -> None:
    address = os.getenv("GMAIL_ADDRESS", "").strip()
    password = os.getenv("GMAIL_APP_PASSWORD", "").strip()
    recipient = os.getenv("ALERT_RECIPIENT", "").strip()
    if not all((address, password, recipient)):
        raise RuntimeError("Email settings missing: set GMAIL_ADDRESS, GMAIL_APP_PASSWORD, ALERT_RECIPIENT in .env")
    msg = EmailMessage()
    msg["From"] = address
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(body)
    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context, timeout=20) as smtp:
        smtp.login(address, password)
        smtp.send_message(msg)


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="ICU monitor photo OCR demo pipeline")
    parser.add_argument("--image", required=True, help="Path to a monitor image")
    parser.add_argument("--dry-run", action="store_true", help="Never send email")
    args = parser.parse_args()

    image_path = Path(args.image).expanduser().resolve()
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        raw_text, ocr_variants = run_ocr(image_path)
        readings = parse_readings(raw_text)
        errors = validate(readings)
        status, reasons = evaluate(readings, errors)
        fingerprint = hashlib.sha256(image_path.read_bytes()).hexdigest()
        email_status = "NOT_SENT"

        lines = [
            "ICU MONITOR PHOTO — SYNTHETIC/DEMO PROTOTYPE",
            f"Timestamp: {timestamp}",
            f"Image: {image_path.name}",
            "",
            "Extracted readings:",
        ]
        units = {"HR": "bpm", "SPO2": "%", "RR": "breaths/min", "TEMP_C": "°C",
                 "BP_SYS": "mmHg (systolic)", "BP_DIA": "mmHg (diastolic)"}
        for key in REQUIRED:
            lines.append(f"- {key}: {readings.get(key)} {units[key]}")
        lines += ["", f"Status: {status}", "Reasons: " + ("; ".join(reasons) if reasons else "None")]
        if errors:
            lines += ["Validation issues:"] + [f"- {e}" for e in errors]
        lines += [
            "",
            "Safety notice: OCR may misread values. This is a demo prototype, not a medical device.",
            "A human must verify all readings. Do not use this email as a clinical alarm.",
        ]
        body = "\n".join(lines)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        report = {
            "timestamp": timestamp,
            "image": str(image_path),
            "ocr_text_by_variant": ocr_variants,
            "readings": readings,
            "validation_errors": errors,
            "status": status,
            "reasons": reasons,
            "email_status": email_status,
            "safety_notice": "Demo only; human verification required.",
        }
        report_path = OUT_DIR / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        report_path.write_text(json.dumps(report, indent=2))

        print("\n".join(lines))
        print(f"\nReport saved: {report_path}")

        enabled = os.getenv("ALLOW_AUTOMATIC_DEMO_EMAIL", "false").strip().lower() == "true"
        if status == "DEMO_ALERT" and not args.dry_run and enabled:
            if already_sent(fingerprint):
                email_status = "SUPPRESSED_DUPLICATE_IMAGE"
                print("Email suppressed: this exact image was already sent.")
            else:
                try:
                    send_email("[DEMO ALERT] Monitor Reading Requires Review", body)
                    mark_sent(fingerprint)
                    email_status = "SENT"
                    print("Demo alert email sent.")
                except Exception as exc:
                    email_status = f"FAILED: {type(exc).__name__}: {exc}"
                    print(f"Email failed: {email_status}")
        elif status == "DEMO_ALERT":
            print("Demo alert detected, but email was not sent (dry-run or sending disabled).")
        else:
            print("No critical email sent. Review status and readings above.")

        report["email_status"] = email_status
        report_path.write_text(json.dumps(report, indent=2))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
