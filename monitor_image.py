
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import pytesseract
from pytesseract import Output

from monitor_parser import parse_monitor_readings
from alert_rules import evaluate_demo_alerts


def process_monitor_image(image_path):
    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("Unable to decode image.")

    height, width = image.shape[:2]
    if width < 100 or height < 60:
        raise ValueError("Image is too small for OCR.")

    # Preprocess a copy; preserve the original image.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if width < 1200:
        scale = 1200 / width
        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

    enhanced = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    ).apply(gray)

    config = "--oem 3 --psm 6"

    raw_text = pytesseract.image_to_string(
        enhanced, config=config
    ).strip()

    ocr_data = pytesseract.image_to_data(
        enhanced,
        config=config,
        output_type=Output.DICT,
    )

    confidences = []
    for confidence in ocr_data["conf"]:
        try:
            confidence = float(confidence)
            if confidence >= 0:
                confidences.append(confidence)
        except (ValueError, TypeError):
            continue

    parsed = parse_monitor_readings(raw_text)

    # Keep the parser's validation errors and missing fields.
    parser_report = {
        "readings": parsed.readings,
        "missing_measurements": parsed.missing,
        "errors": parsed.errors,
    }

    # Threshold evaluation refuses invalid or incomplete readings.
    alert_result = evaluate_demo_alerts(parser_report)

    report = {
        "image": path.name,
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "image_dimensions": {
            "width": width,
            "height": height,
        },
        "raw_ocr_text": raw_text,
        "ocr_mean_token_confidence": (
            round(sum(confidences) / len(confidences), 2)
            if confidences else None
        ),
        "readings": parsed.readings,
        "missing_measurements": parsed.missing,
        "warnings": parsed.warnings,
        "errors": parsed.errors,
        "parser_accepted": parsed.accepted,
        "demo_alert_evaluation": alert_result,
        "review_required": True,
        "email_sent": False,
        "safety_note": (
            "Research/demo only. OCR confidence is not proof of correctness. "
            "Human review is required; no email was sent."
        ),
    }

    return report


def main():
    cli = argparse.ArgumentParser(
        description="OCR and demo alert evaluation for monitor photos."
    )
    cli.add_argument("image", help="Path to a monitor photograph")
    cli.add_argument(
        "--output",
        default="monitor_report.json",
        help="Output JSON filename",
    )
    args = cli.parse_args()

    try:
        report = process_monitor_image(args.image)
    except (
        FileNotFoundError,
        ValueError,
        cv2.error,
        pytesseract.TesseractError,
    ) as exc:
        raise SystemExit(f"ERROR: {exc}")

    output_path = Path(args.output)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("RAW OCR TEXT:")
    print(report["raw_ocr_text"] or "(No text detected)")

    print("\nREADINGS:")
    print(json.dumps(report["readings"], indent=2))

    print("\nMISSING:", report["missing_measurements"])
    print("WARNINGS:", report["warnings"])
    print("ERRORS:", report["errors"])
    print("PARSER ACCEPTED:", report["parser_accepted"])

    print("\nDEMO ALERT EVALUATION:")
    print(json.dumps(report["demo_alert_evaluation"], indent=2))

    print("\nREVIEW REQUIRED:", report["review_required"])
    print("EMAIL SENT:", report["email_sent"])
    print("REPORT SAVED:", output_path.resolve())


if __name__ == "__main__":
    main()
