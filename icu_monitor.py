
import argparse
import hashlib
import json
import os
import smtplib
import ssl
import sys
import tempfile
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

import cv2

from abnormality_detector import AbnormalityDetector
from config import CRITICAL_THRESHOLDS, AppConfig
from email_alert_manager import EmailAlertManager
from monitor_image import process_monitor_image

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"
REPORT_FILE = PROJECT_DIR / "monitor_report.json"


def load_local_env():
    """Load KEY=VALUE settings from a local .env file."""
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


def capture_camera_image():
    """Capture one frame. Press SPACE to capture or Q to cancel."""
    camera_index = int(os.environ.get("CAMERA_INDEX", "0"))
    camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open camera index {camera_index}. "
            "Check webcam permissions or CAMERA_INDEX in .env."
        )

    captured = None
    print("Camera opened. Aim at the monitor screen.")
    print("Press SPACE to capture, or Q to cancel.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read a frame from the camera.")

            preview = frame.copy()
            cv2.putText(
                preview,
                "SPACE: capture | Q: cancel",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("ICU Monitor Demo - Camera", preview)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                captured = frame
                break
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    if captured is None:
        return None

    temp_path = PROJECT_DIR / "camera_capture.jpg"
    if not cv2.imwrite(str(temp_path), captured):
        raise RuntimeError("Could not save the captured image.")

    return temp_path


def send_demo_email(report):
    """Send one synthetic/demo alert email using Gmail SMTP SSL."""
    if os.environ.get("ALLOW_AUTOMATIC_DEMO_EMAIL", "").lower() != "true":
        print("Email not sent: automatic demo email is not enabled in .env.")
        return False

    sender = os.environ.get("GMAIL_ADDRESS", "").strip()
    recipient = os.environ.get("ALERT_RECIPIENT", "").strip()
    password = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "")

    if not sender or not recipient or not password:
        print(
            "Email not sent: set GMAIL_ADDRESS, ALERT_RECIPIENT, "
            "and GMAIL_APP_PASSWORD in .env."
        )
        return False

    readings = report.get("readings", {})
    alerts = report.get("demo_alert_evaluation", {}).get("alerts", [])

    lines = [
        "SYNTHETIC/RESEARCH DEMO ALERT",
        "NOT A CLINICAL ALARM. Do not use for medical decisions.",
        "",
        f"Processed at UTC: {report.get('processed_at_utc', 'unknown')}",
        f"Input image: {report.get('image', 'unknown')}",
        "",
        "OCR-extracted values (must be checked by a human):",
    ]

    for name, item in readings.items():
        value = item.get("value") if isinstance(item, dict) else item
        lines.append(f"{name}: {value}")

    lines.extend(["", "Configured demo threshold flags:"])
    lines.extend(f"- {alert}" for alert in alerts)
    lines.extend([
        "",
        "OCR can misread digits. Confirm all values against the monitor.",
        "These illustrative thresholds are not clinical recommendations.",
    ])

    message = EmailMessage()
    message["Subject"] = "[DEMO] Monitor threshold flag - review required"
    message["From"] = sender
    message["To"] = recipient
    message.set_content("\n".join(lines))

    with smtplib.SMTP_SSL(
        "smtp.gmail.com",
        465,
        timeout=20,
        context=ssl.create_default_context(),
    ) as smtp:
        smtp.login(sender, password)
        smtp.send_message(message)

    return True


def run_image_alert_cli(image_path: Path, recipient: str, test_email: bool = False) -> int:
    """Non-interactive: analyze image, detect sustained abnormalities, send alert."""
    load_local_env()
    if not image_path.is_file():
        print(f"ERROR: Image not found: {image_path}")
        return 1

    report = process_monitor_image(image_path)
    readings = {}
    for k in ("HR", "SPO2", "RR", "TEMP", "BP_SYS", "BP_DIA"):
        item = (report.get("readings") or {}).get(k)
        key = "TEMP_C" if k == "TEMP" else k
        readings[key] = item.get("value") if isinstance(item, dict) else None
    for k in ("HR", "SPO2", "RR", "TEMP_C", "BP_SYS", "BP_DIA"):
        readings.setdefault(k, None)

    detector = AbnormalityDetector()
    abn_res = None
    for _ in range(3):
        abn_res = detector.evaluate(readings, signal_quality=0.9)
    abnormal_list = ((abn_res.sustained or abn_res.abnormal) if abn_res else [])

    expected = {}
    for k, v in CRITICAL_THRESHOLDS.items():
        lo, hi = v.get("low"), v.get("high")
        if lo is None and hi is None:
            expected[k] = "N/A"
        elif lo is None:
            expected[k] = f"<= {hi}"
        elif hi is None:
            expected[k] = f">= {lo}"
        else:
            expected[k] = f"{lo}-{hi}"

    payload = [{
        "vital": a.vital, "value": a.value,
        "threshold_type": a.threshold_type,
        "threshold_value": a.threshold_value,
        "severity": a.severity,
    } for a in abnormal_list]

    print("\n=== ICU Monitor Image Alert (research/demo) ===")
    print(f"Image: {image_path}")
    print(f"Readings: {json.dumps(report.get('readings', {}), indent=2, default=str)}")
    print(f"Missing: {report.get('missing_measurements', [])}")

    result = {
        "delivered": False,
        "reason": "no_abnormal_readings",
        "abnormal_readings": payload,
    }
    report["email_sent"] = False
    report["abnormal_email_result"] = result

    if not payload:
        print("No abnormal readings detected (patient normal or unreadable as abnormal); email not sent.")
    else:
        cfg = AppConfig.from_env()
        cfg.email_recipient = recipient
        mgr = EmailAlertManager(cfg, test_mode=test_email)
        result = mgr.send_critical_alert(
            patient_id=cfg.patient_id or "PATIENT-001",
            abnormal_readings=payload,
            expected_ranges=expected,
            patient_presence="IMAGE_ANALYSIS",
            signal_quality=str(report.get("ocr_mean_token_confidence", "N/A")),
            recipient=recipient,
            force=True,
        )
        report["email_sent"] = bool(result.get("delivered"))
        report["abnormal_email_result"] = result
        print(f"Email result: {json.dumps(result, indent=2, default=str)}")

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"Report saved to: {REPORT_FILE}")
    print("Human review required: YES")
    return 0 if (not payload or result.get("delivered")) else 2


def main():
    load_local_env()
    parser = argparse.ArgumentParser(description="ICU Monitor OCR/alert demo")
    parser.add_argument("--image", "--image-path", dest="image_path", default=None,
                        help="Analyze image and (with --recipient) send abnormal alert")
    parser.add_argument("--recipient", default=None,
                        help="Recipient email for abnormal alert in non-interactive mode")
    parser.add_argument("--test-email", action="store_true",
                        help="Simulate email send (no SMTP)")
    args = parser.parse_args()

    if args.image_path and args.recipient:
        raise SystemExit(run_image_alert_cli(
            Path(args.image_path).expanduser(), args.recipient, args.test_email
        ))
    if args.image_path and not args.recipient and not sys.stdin.isatty():
        print("ERROR: --recipient is required with --image in non-interactive mode.")
        raise SystemExit(2)

    print("\n=== ICU Monitor OCR Demo ===")
    print("Research/demo use only; not for clinical decisions.")
    print("1. Process a saved image")
    print("2. Capture one image using the camera")

    choice = input("Choose 1 or 2: ").strip()

    if choice == "1":
        image_path = input("Enter image path: ").strip()
        if not image_path:
            raise SystemExit("No image path supplied.")
        image_path = Path(image_path).expanduser()
    elif choice == "2":
        image_path = capture_camera_image()
        if image_path is None:
            print("Camera capture cancelled. No email sent.")
            return
    else:
        raise SystemExit("Choose 1 or 2.")

    try:
        report = process_monitor_image(image_path)
    except (FileNotFoundError, ValueError, cv2.error, RuntimeError) as exc:
        raise SystemExit(f"Image processing failed: {exc}")

    report["review_required"] = True
    report["email_sent"] = False
    report["safety_note"] = (
        "Research/demo only. OCR may be wrong. Human review is required. "
        "No clinical decisions should be based on this output."
    )

    evaluation = report.get("demo_alert_evaluation", {})
    status = evaluation.get("status", "REVIEW_REQUIRED")

    print("\n=== OCR TEXT ===")
    print(report.get("raw_ocr_text") or "(No text detected)")

    print("\n=== EXTRACTED READINGS ===")
    print(json.dumps(report.get("readings", {}), indent=2))

    print("Missing:", report.get("missing_measurements", []))
    print("Warnings:", report.get("warnings", []))
    print("Errors:", report.get("errors", []))
    print("Demo status:", status)

    if status == "DEMO_ALERT":
        alert_key_data = {
            "readings": report.get("readings", {}),
            "alerts": evaluation.get("alerts", []),
        }
        alert_key = hashlib.sha256(
            json.dumps(alert_key_data, sort_keys=True, default=str).encode()
        ).hexdigest()

        sent_file = PROJECT_DIR / ".sent_demo_alerts.json"
        try:
            sent_keys = set(json.loads(sent_file.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            sent_keys = set()

        if alert_key in sent_keys:
            print("Email skipped: this unchanged demo alert was already sent.")
        else:
            try:
                sent = send_demo_email(report)
            except (smtplib.SMTPException, OSError, ValueError) as exc:
                print(f"Email failed: {type(exc).__name__}: {exc}")
                sent = False

            report["email_sent"] = sent
            if sent:
                sent_keys.add(alert_key)
                sent_file.write_text(
                    json.dumps(sorted(sent_keys), indent=2),
                    encoding="utf-8",
                )
                print("Demo email sent.")
    else:
        print("No automatic email sent.")
        print("Incomplete, invalid, or non-triggering readings need review.")

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"\nReport saved to: {REPORT_FILE}")
    print("Human review required: YES")


if __name__ == "__main__":
    main()
