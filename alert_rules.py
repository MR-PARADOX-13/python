
from dataclasses import dataclass


@dataclass
class DemoThresholds:
    # Illustrative demo thresholds only — not clinical recommendations.
    hr_low: float = 50
    hr_high: float = 120
    spo2_low: float = 92
    temp_low: float = 35.0
    temp_high: float = 39.0
    rr_low: float = 8
    rr_high: float = 30
    systolic_high: float = 180
    diastolic_high: float = 120


def evaluate_demo_alerts(report, thresholds=None):
    """
    Evaluate parser output using configurable demonstration thresholds.
    Never use these rules for real patient care.
    """
    thresholds = thresholds or DemoThresholds()
    alerts = []
    readings = report.get("readings", {})

    # Do not evaluate potentially invalid readings.
    if report.get("errors"):
        return {
            "status": "REVIEW_REQUIRED",
            "alerts": [],
            "reason": "Parsing or validation errors must be reviewed.",
        }

    if report.get("missing_measurements"):
        return {
            "status": "REVIEW_REQUIRED",
            "alerts": [],
            "reason": "Required measurements are missing.",
        }

    def value(name):
        item = readings.get(name)
        return item.get("value") if item is not None else None

    hr = value("HR")
    spo2 = value("SPO2")
    temp = value("TEMP")
    rr = value("RR")
    systolic = value("BP_SYS")
    diastolic = value("BP_DIA")

    checks = [
        (hr is not None and hr < thresholds.hr_low,
         "HR below configured demo threshold"),
        (hr is not None and hr > thresholds.hr_high,
         "HR above configured demo threshold"),
        (spo2 is not None and spo2 < thresholds.spo2_low,
         "SpO2 below configured demo threshold"),
        (temp is not None and temp < thresholds.temp_low,
         "Temperature below configured demo threshold"),
        (temp is not None and temp > thresholds.temp_high,
         "Temperature above configured demo threshold"),
        (rr is not None and rr < thresholds.rr_low,
         "Respiratory rate below configured demo threshold"),
        (rr is not None and rr > thresholds.rr_high,
         "Respiratory rate above configured demo threshold"),
        (systolic is not None and systolic > thresholds.systolic_high,
         "Systolic BP above configured demo threshold"),
        (diastolic is not None and diastolic > thresholds.diastolic_high,
         "Diastolic BP above configured demo threshold"),
    ]

    for triggered, message in checks:
        if triggered:
            alerts.append(message)

    return {
        "status": "DEMO_ALERT" if alerts else "NO_DEMO_THRESHOLD_TRIGGERED",
        "alerts": alerts,
        "reason": (
            "Illustrative software thresholds only; human review required."
        ),
    }


if __name__ == "__main__":
    sample_report = {
        "readings": {
            "HR": {"value": 145},
            "SPO2": {"value": 98},
            "TEMP": {"value": 36.8},
            "RR": {"value": 16},
            "BP_SYS": {"value": 120},
            "BP_DIA": {"value": 80},
        },
        "missing_measurements": [],
        "errors": [],
    }

    print(evaluate_demo_alerts(sample_report))
