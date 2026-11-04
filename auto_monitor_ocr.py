import json
import re
import sys
from pathlib import Path

import cv2
import pytesseract
from monitor_parser import parse_monitor_readings

# Regions are normalized to the full photo dimensions.
# Calibrated for the PatientMonitor-1.jpg layout.
# These are automatic regions, not universal monitor detection.
REGIONS = {
    "HR":    (0.695, 0.100, 0.790, 0.190),
    "SPO2":  (0.690, 0.205, 0.745, 0.245),
    "RR":    (0.685, 0.265, 0.745, 0.305),
    "TEMP":  (0.775, 0.260, 0.825, 0.310),
    "BP":    (0.420, 0.300, 0.570, 0.350),
}

def extract(image, field, coords):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = coords
    crop = image[
        int(y1*h):int(y2*h),
        int(x1*w):int(x2*w)
    ]

    if crop.size == 0:
        return ""

    crop = cv2.resize(
        crop, None, fx=6, fy=6,
        interpolation=cv2.INTER_CUBIC
    )
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    whitelist = "0123456789." if field == "TEMP" else "0123456789/"
    psm = 7 if field == "TEMP" else 8

    raw = pytesseract.image_to_string(
        gray,
        config=f"--oem 3 --psm {psm} "
               f"-c tessedit_char_whitelist={whitelist}"
    )
    return re.sub(r"\s+", "", raw).strip()

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 auto_monitor_ocr.py IMAGE_PATH")
        raise SystemExit(2)

    path = Path(sys.argv[1]).expanduser()
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"Cannot read image: {path}")

    raw = {
        field: extract(image, field, coords)
        for field, coords in REGIONS.items()
    }

    print("\n=== AUTOMATIC OCR ===")
    print(json.dumps(raw, indent=2))

    # Keep uncertain OCR output visible; do not invent missing values.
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

    result = parse_monitor_readings("\n".join(lines))

    print("\n=== VALIDATION ===")
    print("Readings:", result.readings)
    print("Missing:", result.missing)
    print("Warnings:", result.warnings)
    print("Errors:", result.errors)
    print("Accepted:", result.accepted)
    print("\nHuman verification is still required.")
    print("No email was sent.")

if __name__ == "__main__":
    main()
