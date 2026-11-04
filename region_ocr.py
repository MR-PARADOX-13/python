import json
import re
from pathlib import Path

import cv2
import pytesseract
from monitor_parser import parse_monitor_readings

REGIONS_FILE = Path("monitor_regions.json")
FIELDS = ["HR", "SPO2", "RR", "TEMP", "BP"]


def calibrate(image):
    regions = {}
    for field in FIELDS:
        print(f"Select ONLY the displayed {field} value.")
        x, y, w, h = cv2.selectROI(
            f"Calibrate {field}", image, False
        )
        cv2.destroyAllWindows()
        if w == 0 or h == 0:
            raise SystemExit("Calibration cancelled.")
        regions[field] = [int(x), int(y), int(w), int(h)]

    REGIONS_FILE.write_text(json.dumps(regions, indent=2))
    print(f"Saved calibration to {REGIONS_FILE}")
    return regions


def read_region(image, box, field):
    x, y, w, h = box
    crop = image[y:y+h, x:x+w]
    if crop.size == 0:
        return ""

    crop = cv2.resize(
        crop, None, fx=6, fy=6,
        interpolation=cv2.INTER_CUBIC
    )
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    whitelist = "0123456789." if field == "TEMP" else "0123456789/"
    psm = 7 if field == "TEMP" else 8

    text = pytesseract.image_to_string(
        gray,
        config=(
            f"--oem 3 --psm {psm} "
            f"-c tessedit_char_whitelist={whitelist}"
        )
    ).strip()

    # Do not silently correct OCR. Show raw text for verification.
    return re.sub(r"\s+", "", text)


def main():
    path = input("Image path: ").strip().strip("'\"")
    image = cv2.imread(path)
    if image is None:
        raise SystemExit(f"Cannot open image: {path}")

    if not REGIONS_FILE.exists():
        print("First run: calibrate the five regions.")
        regions = calibrate(image)
    else:
        regions = json.loads(REGIONS_FILE.read_text())
        print("Using saved calibration.")
        answer = input("Recalibrate? [y/N]: ").strip().lower()
        if answer == "y":
            regions = calibrate(image)

    raw = {
        field: read_region(image, regions[field], field)
        for field in FIELDS
    }

    print("\n=== REGION OCR (verify against image) ===")
    for field, value in raw.items():
        print(f"{field}: {value!r}")

    # Label the OCR text for the existing parser.
    lines = []
    if raw["HR"]:
        lines.append(f"HR {raw['HR']}")
    if raw["SPO2"]:
        lines.append(f"SpO2 {raw['SPO2']}")
    if raw["RR"]:
        lines.append(f"RR {raw['RR']}")
    if raw["TEMP"]:
        lines.append(f"TEMP {raw['TEMP']}")
    if raw["BP"]:
        lines.append(f"BP {raw['BP']}")

    text = "\n".join(lines)
    print("\n=== TEXT SENT TO PARSER ===")
    print(text or "(no text recognized)")

    result = parse_monitor_readings(text)
    print("\n=== PARSER RESULT ===")
    print("Readings:", result.readings)
    print("Missing:", result.missing)
    print("Warnings:", result.warnings)
    print("Errors:", result.errors)
    print("Accepted:", result.accepted)
    print("\nHuman verification is required before any action.")


if __name__ == "__main__":
    main()
