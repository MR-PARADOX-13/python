# ICU Contactless Patient Monitoring System

Research-grade, camera-based physiological monitoring for ICU settings,
aligned as closely as technically possible with the IEEE 2024 reference
paper:

**"Contactless Patient Care Using Hospital IoT: CCTV-Camera-Based
Physiological Monitoring in ICU" — Haowen Wang et al.**

## ⚠️ IMPORTANT SAFETY NOTICE

This software is for **research and demonstration use only**.
It is **NOT a clinically validated medical device** and must NOT be used
for clinical decision-making, diagnosis, or treatment. Always verify every
reading with qualified medical personnel. Never rely on this software as a
replacement for ECG, pulse oximetry, blood pressure monitors, or clinical
judgement.

## Repository Structure

```
ICU_unified.py        # Main entry point (monitoring loop)
config.py             # Central configuration
camera_manager.py     # Legacy camera wrapper (preserved)
camera_acquisition.py # Threaded camera acquisition (new)
patient_detector.py   # HOG-based person detection
patient_tracker.py    # Patient presence state machine
face_detector.py      # MediaPipe face detection + tracking (new)
roi_extractor.py      # Multi-region skin patch ROI (new)
signal_processor.py   # CHROM + POS PPG algorithms (new)
signal_quality.py     # Per-patch SNR + heatmaps (new)
hr_estimator.py       # Heart-rate estimation with confidence (new)
rr_estimator.py       # Respiratory-rate estimation (new)
quality_manager.py    # Central VALID/LOW_CONFIDENCE/INVALID/NOT_AVAILABLE (new)
visualisation.py      # Heatmaps + separate image outputs (new)
session_monitor.py    # Long-term session statistics (new)
vital_signs_processor.py  # Legacy CHROM processor (preserved)
signal_quality_analyzer.py # Legacy whole-frame quality (preserved)
abnormality_detector.py     # Threshold-based abnormality detection
alert_rules.py            # Demo alert evaluation
monitor_parser.py         # OCR text parsing for monitor readings
email_alert_manager.py    # SMTP email alerts with cooldown
graph_generator.py        # Vital-sign history graphs
report_generator.py       # PDF report generation
patient_data_manager.py   # SQLite + CSV recording
monitor_image.py          # OCR on uploaded monitor images
region_ocr.py             # Interactive ROI calibration + OCR
auto_monitor_ocr.py       # Auto-region OCR
evaluation/               # Research evaluation framework (new)
  __init__.py
  metrics.py              # MAE, RMSE, MAPE, correlation, Bland–Altman
  compare.py              # Reference-data comparison script
docs/                     # Documentation (new)
  ARCHITECTURE.md
  REFERENCE_PAPER_GAP_ANALYSIS.md
test_*.py                 # Unit tests (102 tests)
requirements.txt          # Pinned dependencies
pyproject.toml            # pytest config + project metadata
.env.example              # Configuration template (no real credentials)
```

## Features

- **Camera-based PPG**: Heart-rate estimation from facial skin using CHROM and POS algorithms
- **Multi-region ROI**: Patch-based face/skin region extraction with quality scoring
- **Signal quality**: Per-patch SNR, spectral prominence, periodicity, motion heatmaps
- **Heart rate**: CHROM and POS baseline implementations, quality-weighted aggregation
- **Respiratory rate**: Chest/abdomen movement estimation (reports NOT_AVAILABLE when chest not visible)
- **Monitor OCR**: HR, SpO2, RR, TEMP, BP extraction from monitor screens
- **Patient tracking**: Anonymous tracking IDs, occlusion detection, multiple-person handling
- **Abnormality alerts**: Configurable thresholds, persistence, cooldown, duplicate suppression
- **Quality management**: VALID / LOW_CONFIDENCE / INVALID / NOT_AVAILABLE status per measurement
- **Visualisation**: Heatmaps, ROI overlays, OCR bounding boxes, separate image outputs
- **Long-term monitoring**: Session statistics, measurement availability, valid-data percentage
- **Evaluation framework**: MAE, RMSE, MAPE, correlation, Bland–Altman vs reference data
- **PDF reports**: Session summaries with graphs

## Installation

### Prerequisites

- Python 3.10+
- Tesseract OCR (`apt-get install tesseract-ocr` on Ubuntu/Debian)
- A working camera (laptop webcam or external USB camera)
- MediaPipe face landmarker model (already included: `models/face_landmarker.task`, 3.7MB)

### Setup

```bash
# Clone or use existing repository
cd /home/sunny/opencv-project

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your settings (email credentials optional)
```

## Running

### Live camera monitoring

```bash
source .venv/bin/activate
python ICU_unified.py
```

Controls:
- **S**: Start/stop monitoring
- **Q**: Quit
- **E**: Email test
- **R**: Generate PDF report
- **M**: Toggle camera mode (near-focus / far-focus)

### Command-line options

```
python ICU_unified.py --help
  --test-email       Run email in test mode (no real SMTP)
  --no-email         Disable email alerts
  --patient-id       Patient identifier (default: PATIENT-001)
  --bed-id           Bed identifier (default: BED-1)
  --camera-index     Camera device index (default: 0)
```

### OCR on uploaded monitor images

```bash
python monitor_image.py path/to/monitor_photo.jpg
```

### Evaluation (camera vs reference data)

```bash
python -m evaluation.compare \
  --camera camera_estimates.csv \
  --reference reference_measurements.csv \
  --output evaluation_report.json
```

## Camera Modes

| Mode | Focus | Optimised For |
|------|-------|---------------|
| Near-focus | Face and exposed skin | Heart-rate estimation |
| Far-focus | Upper body / chest | Respiratory movement |

**Note**: Laptop webcam performance is not equivalent to the paper's 18x optical zoom CCTV setup. Chest/abdomen respiratory ROI may not be visible with a face-only webcam.

## Testing

```bash
source .venv/bin/activate
pytest
```

All tests run without a real camera, without sending emails, and without
network access. Camera-dependent tests are separated and optional.

### Test organisation

- `test_*.py` — Unit tests (no hardware, no network)
- Hardware-dependent tests are not included by default (require physical camera)

## Evaluation Targets (Paper-Reported, Not Acceptance Claims)

The IEEE paper reports:
- Far-focus HR MAE: ~1.3 BPM
- Near-focus HR MAE: ~1.0 BPM
- Far-focus RR MAE: ~0.7 breaths/min
- Near-focus RR MAE: ~1.8 breaths/min

These are **comparison targets only**, not acceptance claims for this system.

## Documentation

- `docs/ARCHITECTURE.md` — System architecture
- `docs/REFERENCE_PAPER_GAP_ANALYSIS.md` — Gap analysis vs the IEEE paper

## License & Attribution

Research/demo use only. Not for clinical decisions.
