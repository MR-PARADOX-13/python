# ICU Monitoring System — Architecture

## Design Goals
- Research-grade, modular, reproducible implementation aligned with the IEEE 2024 reference paper.
- Preserve all existing working functionality (47 passing tests).
- Separate concerns: camera, detection, ROI, signal processing, quality, visualisation, OCR, alerts, reporting.
- Never claim clinical equivalence; always mark output as research/demo only.

## Layered Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  ICU_unified.py  —  Main entry point (orchestrates pipeline)│
├─────────────────────────────────────────────────────────────┤
│  ICDashboard.py  —  OpenCV overlay (GUI, read-only display)│
├─────────────────────────────────────────────────────────────┤
│  CameraManager        Threaded camera acquisition           │
│  FaceDetector         MediaPipe face detection + tracking   │
│  ROIDefector          Multi-region skin patch extraction    │
│  SignalProcessor      CHROM + POS per-patch                 │
│  SignalQuality        Per-patch SNR, heatmaps               │
×──  HREstimator        HR BPM + confidence + quality         │
│  REstimator           Respiratory rate from chest motion    │
│  QualityManager       Central VALID/LOW_CONFIDENCE/INVALID  │
│  SessionMonitor       Long-term stats + availability %      │
│  MonitorOCR           OCR source, clearly distinguished     │
│  AbnormalityDetector  Quality-gated alerts + cooldown       │
│  EmailAlertManager    SMTP with test mode                   │
│  GraphGenerator       Vital-sign history graphs             │
│  VisualisationModule  Heatmaps + separate outputs           │
│  PatientDataManager   SQLite + CSV recording                │
│  ReportGenerator      PDF reports                           │
├─────────────────────────────────────────────────────────────┤
│  config.py            Central configuration                 │
│  monitor_parser.py    OCR text parsing                      │
└─────────────────────────────────────────────────────────────┘
```

## Data Flow (Live Camera Mode)

1. `CameraManager` captures frames at configurable resolution/fps, timestamps each frame, detects drops, reconnects on loss.
2. `FaceDetector` finds faces (MediaPipe), assigns anonymous track IDs, handles occlusion/reappearance.
3. `ROIDefector` divides eligible skin regions into spatial patches, scores each patch, selects best patches.
4. `SignalProcessor` extracts RGB time series per patch, applies CHROM and POS independently, bandpass filters.
5. `SignalQuality` computes per-patch SNR, spectral prominence, motion contamination; generates heatmaps.
6. `HREstimator` aggregates quality-weighted pulse signal → HR BPM + confidence + SNR.
7. `REstimator` extracts chest/abdomen vertical motion → RR breaths/min + confidence.
8. `QualityManager` assigns VALID / LOW_CONFIDENCE / INVALID / NOT_AVAILABLE per measurement with rejection reason.
9. `MonitorOCR` extracts monitor readings independently, tagged as "monitor" source.
10. `AbnormalityDetector` evaluates quality-gated readings, suppresses duplicates, applies cooldown.
11. `ICDashboard` draws overlay showing camera vs monitor readings, mode, validity, alerts.
12. `PatientDataManager` records everything timestamped; `GraphGenerator` and `ReportGenerator` produce outputs.

## Data Flow (Still Image Mode)

1. Image loaded → `FaceDetector` / `HumanDetector` for localisation.
2. `ROIDefector` for face/skin localisation (no temporal signal).
3. `MonitorOCR` for monitor readings.
4. `VisualisationModule` generates heatmaps.
5. No HR/RR/PPG generated from single image.

## Key New Modules

| Module | Responsibility |
|---|---|
| `camera_acquisition.py` | Threaded capture, configurable resolution/fps, timestamps, drop detection, reconnection |
| `face_detector.py` | MediaPipe face detection, anonymous tracking, multi-person |
| `roi_extractor.py` | Patch-based skin ROI, quality scoring, selection |
| `signal_processor.py` | CHROM + POS per-patch, bandpass, detrending |
| `signal_quality.py` | Per-patch SNR, spectral prominence, motion, heatmaps |
| `hr_estimator.py` | HR BPM, confidence, quality-weighted aggregation |
| `rr_estimator.py` | Respiratory rate from chest motion, confidence |
| `quality_manager.py` | Central VALID/LOW_CONFIDENCE/INVALID/NOT_AVAILABLE |
| `session_monitor.py` | Long-term stats, availability %, gaps |
| `visualisation.py` | Heatmaps, separate image outputs |
| `monitor_ocr_source.py` | OCR with source tagging, perspective correction, confidence |

## Modules Preserved (unchanged interface where possible)

- `config.py` — extended with camera/filter/ROI/mode settings
- `camera_manager.py` — kept as lightweight wrapper; new `camera_acquisition.py` adds threading
- `patient_detector.py` — HOG person detection (kept for body-level detection)
- `patient_tracker.py` — person tracking state machine (kept)
- `vital_signs_processor.py` — kept as legacy/simple CHROM baseline
- `signal_quality_analyzer.py` — kept as whole-frame baseline
- `abnormality_detector.py` — kept, extended with source awareness
- `alert_rules.py` — kept
- `monitor_parser.py` — kept
- `email_alert_manager.py` — kept
- `graph_generator.py` — kept
- `report_generator.py` — kept
- `patient_data_manager.py` — kept, extended with quality/validity fields
- `monitor_image.py`, `region_ocr.py`, `auto_monitor_ocr.py` — kept as CLI tools

## Testing Strategy

- `test_*.py` unit tests only; no camera, no GUI, no network, no real email.
- Synthetic signals for CHROM/POS/HR/RR testing.
- Mock camera and email in integration tests.
- Hardware-dependent tests separated and optional.
- `pytest-timeout` prevents hangs.
- CI runs lint, type check, unit tests.

## Safety Constraints

- No facial recognition (anonymous track IDs only).
- No clinical claims; all output marked research/demo.
- No fabricated vital signs; missing = None.
- No real email in tests.
- No large model downloads without explanation (MediaPipe face_landmarker.task already present, 3.7MB).
