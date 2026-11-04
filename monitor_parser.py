
import re
from dataclasses import dataclass, asdict
from typing import Optional


# Broad technical limits for rejecting implausible OCR output.
# These are NOT clinical alarm thresholds.
LIMITS = {
    "HR": (1, 300),
    "SPO2": (1, 100),
    "TEMP": (25.0, 45.0),
    "RR": (1, 100),
    "BP_SYS": (1, 300),
    "BP_DIA": (1, 200),
}

REQUIRED = {"HR", "SPO2", "TEMP", "RR", "BP_SYS", "BP_DIA"}


@dataclass
class Reading:
    value: float
    source_text: str


@dataclass
class ParseResult:
    readings: dict
    missing: list
    errors: list
    warnings: list
    accepted: bool
    raw_text: str


def normalize_text(text: str) -> str:
    """Normalize common OCR variations without changing the original record."""
    text = text.replace("\u00a0", " ")
    text = text.replace("％", "%")
    text = text.replace("：", ":")
    text = text.replace("／", "/")
    return text


def parse_monitor_readings(text: str) -> ParseResult:
    """
    Parse labeled monitor readings.
    Duplicate conflicting values are rejected instead of silently choosing one.
    """
    raw_text = text
    text = normalize_text(text)

    candidates = {}

    # Labels are matched separately to reduce accidental matches in other text.
    patterns = {
        "HR": (
            r"(?i)(?<![A-Z0-9])(?:HR|HEART\s*RATE)\s*[:= -]?\s*"
            r"(\d{1,3})(?!\d)"
        ),
        "SPO2": (
            r"(?i)(?<![A-Z0-9])(?:SPO2|SPO₂|O2\s*SAT)\s*[:= -]?\s*"
            r"(\d{1,3})\s*%?"
        ),
        "TEMP": (
            r"(?i)(?<![A-Z0-9])(?:TEMP|TEMPERATURE)\s*[:= -]?\s*"
            r"(\d{2}(?:\.\d+)?)\s*°?\s*([CF])?"
        ),
        "RR": (
            r"(?i)(?<![A-Z0-9])(?:RR|RESP(?:IRATORY)?\s*RATE)\s*"
            r"[:= -]?\s*(\d{1,3})(?!\d)"
        ),
        "BP": (
            r"(?i)(?<![A-Z0-9])(?:BP|NIBP|BLOOD\s*PRESSURE)\s*"
            r"[:= -]?\s*(\d{2,3})\s*/\s*(\d{2,3})(?!\d)"
        ),
    }

    errors = []
    warnings = []
    readings = {}

    def add_candidate(name, value, source):
        candidates.setdefault(name, []).append(
            Reading(float(value), source.strip())
        )

    for name in ("HR", "SPO2", "TEMP", "RR"):
        for match in re.finditer(patterns[name], text):
            value = match.group(1)

            if name == "TEMP":
                unit = (match.group(2) or "").upper()
                value = float(value)

                # Convert Fahrenheit only when the unit is explicitly shown.
                if unit == "F":
                    value = (value - 32) * 5 / 9
            else:
                value = int(value)

            add_candidate(name, value, match.group(0))

    for match in re.finditer(patterns["BP"], text):
        add_candidate("BP_SYS", int(match.group(1)), match.group(0))
        add_candidate("BP_DIA", int(match.group(2)), match.group(0))

    # Reject conflicting duplicates instead of guessing which is correct.
    for name, entries in candidates.items():
        values = {entry.value for entry in entries}

        if len(values) > 1:
            errors.append(
                f"{name}: conflicting values found "
                f"({', '.join(str(v) for v in sorted(values))})"
            )
            continue

        readings[name] = {
            "value": entries[0].value,
            "source_text": entries[0].source_text,
        }

        if len(entries) > 1:
            warnings.append(f"{name}: repeated identical value")

    # Technical range validation.
    for name, item in readings.items():
        value = item["value"]
        low, high = LIMITS[name]

        if not low <= value <= high:
            errors.append(
                f"{name}: {value} outside technical range {low}–{high}"
            )

    # Validate blood pressure only when both components are present.
    systolic = readings.get("BP_SYS", {}).get("value")
    diastolic = readings.get("BP_DIA", {}).get("value")

    if systolic is not None and diastolic is not None:
        if systolic <= diastolic:
            errors.append("BP: systolic must exceed diastolic")

    missing = sorted(REQUIRED - set(readings))

    if missing:
        warnings.append("Missing measurements: " + ", ".join(missing))

    # Acceptance means no detected parsing/validation errors.
    # Missing fields remain visible and must not be treated as normal.
    accepted = not errors

    return ParseResult(
        readings=readings,
        missing=missing,
        errors=errors,
        warnings=warnings,
        accepted=accepted,
        raw_text=raw_text,
    )


if __name__ == "__main__":
    sample = """
    HR 78
    BP 120/80
    SpO2 98%
    TEMP 36.8 C
    RR 16
    """

    result = parse_monitor_readings(sample)

    print("READINGS")
    for name, item in result.readings.items():
        print(f"  {name}: {item['value']} (source: {item['source_text']})")

    print("\nMISSING:", result.missing)
    print("WARNINGS:", result.warnings)
    print("ERRORS:", result.errors)
    print("PARSER ACCEPTED:", result.accepted)
