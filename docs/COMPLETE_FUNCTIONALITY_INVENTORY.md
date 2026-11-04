# ICU Monitoring System — Complete Functionality Inventory

**Project:** `/home/sunny/opencv-project`
**Main entry:** `ICU_unified.py`
**Audit date:** Based on full repository inspection
**Total passing tests:** 71 (prior to dashboard additions)

## Legend

| Column | Meaning |
|---|---|
| Module / Function | Where the feature lives |
| Implemented | Yes — code exists and executes; No — absent |
| Demo-ready | Can be demonstrated without a camera / patient / hospital |
| Connected to GUI | Exposed in `ICU_unified.py` OpenCV overlay or new dashboard |
| Required input | What must be provided |
| Expected output | What the feature produces |
| GUI status | CONNECTED / PARTIAL / NOT CONNECTED |

---

## 1. Camera Acquisition

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 1 | `camera_acquisition.py` `CameraAcquisition.open()` | Yes | No | PARTIAL | Camera device index | Opened `cv2.VideoCapture` |
| 2 | `camera_acquisition.py` `CameraAcquisition.read()` | Yes | No | PARTIAL | Open camera | `(ok, frame, timestamp)` |
| 3 | `camera_acquisition.py` `CameraAcquisition.close()` | Yes | No | PARTIAL | — | Released camera |
| 4 | `camera_acquisition.py` `CameraAcquisition.stats()` | Yes | No | PARTIAL | — | Frame counts, FPS, drops, reconnects |
| 5 | `camera_manager.py` `CameraManager.open/read/release` | Yes (legacy) | No | PARTIAL | Camera index | Legacy frame capture |
| 6 | Config: `CAMERA_WIDTH`, `CAMERA_HEIGHT`, `CAMERA_FPS` | Yes | Yes | PARTIAL | — | Resolution/fps settings |
| 7 | Config: `CAMERA_MODE_NEAR_FOCUS`, `CAMERA_MODE_FAR_FOCUS` | Yes | Yes | PARTIAL | — | Operating mode selection |

**Gap:** Camera disconnection recovery exists but frame-drop statistics are not exposed in a GUI dashboard.

---

## 2. Human / Patient Detection

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 8 | `patient_detector.py` `HumanDetector.detect()` | Yes | No | PARTIAL | Camera frame | Person bboxes + confidence |
| 9 | `patient_detector.py` `HumanDetector.draw()` | Yes | No | PARTIAL | Frame + detections | Annotated frame |
| 10 | `patient_tracker.py` `PatientTracker.update()` | Yes | No | PARTIAL | Detections + camera_ok | Track IDs + state |
| 11 | `patient_tracker.py` states: PRESENT/OCCLUDED/ABSENT/UNCERTAIN | Yes | No | PARTIAL | — | Patient state string |
| 12 | Anonymous track IDs (no facial recognition) | Yes | Yes | PARTIAL | — | Integer track IDs |

**Gap:** No human segmentation mask (no segmentation model integrated).

---

## 3. Face Detection

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 13 | `face_detector.py` `FaceDetector.detect()` | Yes | No | PARTIAL | Frame + timestamp_ms | Face regions (bbox, forehead, cheeks) |
| 14 | `face_detector.py` `FaceDetector.is_available()` | Yes | Yes | PARTIAL | — | Boolean (MediaPipe model loaded) |
| 15 | `face_detector.py` `FaceDetector.draw()` | Yes | No | PARTIAL | Frame + result | Annotated frame |
| 16 | MediaPipe face_landmarker.task model (3.7 MB) | Yes | Yes | PARTIAL | `models/face_landmarker.task` | Loaded landmarker |

**Gap:** Facial landmark points are computed but not visualised as individual dots (only boxes shown).

---

## 4. Multi-Region ROI Extraction

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 17 | `roi_extractor.py` `ROIDefector.extract()` | Yes | No | PARTIAL | Frame + face_result | Skin patches + selected patches |
| 18 | `roi_extractor.py` Patch grid division (3×3 per region) | Yes | Yes | PARTIAL | Face regions | Spatial patches |
| 19 | `roi_extractor.py` Skin-tone heuristic validation | Yes | Yes | PARTIAL | Patch crop | Valid/invalid skin |
| 20 | `roi_extractor.py` Forehead / left cheek / right cheek regions | Yes | Yes | PARTIAL | Face landmarks | Region bboxes |
| 21 | `roi_extractor.py` Patch quality tracking over time | Yes | Yes | PARTIAL | Patch updates | Quality/SNR history per patch |

**Gap:** Patch rejection reasons not exposed per-patch in GUI.

---

## 5. Signal Processing — CHROM & POS

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 22 | `signal_processor.py` `process_chrom()` | Yes | Yes | PARTIAL | timestamps + RGB | PPG result (bpm, signal, SNR, valid) |
| 23 | `signal_processor.py` `process_pos()` | Yes | Yes | PARTIAL | timestamps + RGB | PPG result (bpm, signal, SNR, valid) |
| 24 | Bandpass filtering (0.7–3.0 Hz HR) | Yes | Yes | PARTIAL | Signal + fs | Filtered signal |
| 25 | Temporal normalisation (mean-centred per channel) | Yes | Yes | PARTIAL | RGB | Normalised RGB |
| 26 | Periodogram frequency analysis | Yes | Yes | PARTIAL | Signal + fs | Freqs + power spectrum |
| 27 | DIS algorithm | No | — | NOT CONNECTED | — | — |

**Gap:** DIS not implemented. CHROM vs POS comparison not shown side-by-side in GUI.

---

## 6. Heart-Rate Estimation

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 28 | `hr_estimator.py` `HREstimator.estimate()` | Yes | Yes | PARTIAL | patch_metrics + timestamp | HRMeasurement (bpm, confidence, quality, SNR, ROI count, valid) |
| 29 | `hr_estimator.py` `HREstimator.add_sample()` | Yes | Yes | PARTIAL | patch_id + RGB + timestamp | Buffered sample |
| 30 | `vital_signs_processor.py` `VitalSignsProcessor` (legacy) | Yes | Yes | PARTIAL | RGB samples | HR + RR estimate |
| 31 | Quality-weighted CHROM/POS aggregation | Yes | Yes | PARTIAL | Multiple patch results | Aggregated HR |

**Gap:** Legacy single-forehead ROI path still primary in `ICU_unified.py`; multi-patch HR not yet the active path.

---

## 7. Respiratory-Rate Estimation

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 32 | `rr_estimator.py` `REstimator.estimate()` | Yes | Yes | PARTIAL | region_id + timestamps + motion + chest_visible | RRMeasurement (brpm, confidence, quality, valid) |
| 33 | `rr_estimator.py` `REstimator.estimate_from_face_motion()` | Yes | Yes | PARTIAL | motion signal + timestamps | RRMeasurement |
| 34 | Chest-not-visible → NOT_AVAILABLE | Yes | Yes | PARTIAL | — | Rejection reason |
| 35 | Chest/abdomen localisation approximated from face bbox | Yes (approx) | No | PARTIAL | Person bbox | Chest bbox (approximation) |

**Gap:** No dedicated chest/abdomen detector. Approximation clearly labelled.

---

## 8. Signal Quality & Heatmaps

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 36 | `signal_quality.py` `SignalQualityAnalyzer.evaluate_patch()` | Yes | Yes | PARTIAL | patch + signal + fs + frame | PatchQualityMetrics (SNR, prominence, periodicity, motion, stability) |
| 37 | `signal_quality.py` `generate_spatial_heatmap()` | Yes | Yes | PARTIAL | patches + metrics | BGR heatmap image |
| 38 | `signal_quality.py` `save_heatmap()` | Yes | Yes | PARTIAL | heatmap + name + timestamp | Saved PNG |
| 39 | `signal_quality_analyzer.py` legacy whole-frame quality | Yes | Yes | PARTIAL | Frame | Motion + quality score |
| 40 | `visualisation.py` 11 heatmap generator functions | Yes | Yes | PARTIAL | Various inputs | VisualisationOutput images |
| 41 | `heatmap_centre.py` `HeatmapAnalysisCentre` | Yes | Yes | PARTIAL | Viz module + session dir | Per-person heatmap groups |

**Gap:** Heatmaps not connected to main GUI dashboard before this task.

---

## 9. Quality Management

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 42 | `quality_manager.py` `QualityManager.classify()` | Yes | Yes | PARTIAL | vital + value + quality + confidence | Measurement (VALID/LOW_CONFIDENCE/INVALID/NOT_AVAILABLE) |
| 43 | Status enum: VALID / LOW_CONFIDENCE / INVALID / NOT_AVAILABLE | Yes | Yes | PARTIAL | — | Status string |
| 44 | Rejection reasons catalogued | Yes | Yes | PARTIAL | — | Reason strings |

---

## 10. Session Monitoring (Long-term)

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 45 | `session_monitor.py` `SessionMonitor.record()` | Yes | Yes | PARTIAL | Measurement | Recorded reading |
| 46 | `session_monitor.py` `SessionMonitor.get_stats()` | Yes | Yes | PARTIAL | — | SessionStats (duration, availability %, avg HR/RR, etc.) |
| 47 | `patient_data_manager.py` SQLite + CSV recording | Yes | Yes | PARTIAL | Readings | Database rows + CSV |

**Gap:** Session start/stop controls exist in `ICU_unified.py` but not in a GUI dashboard.

---

## 11. Monitor OCR

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 48 | `monitor_parser.py` `parse_monitor_readings()` | Yes | Yes | PARTIAL | OCR text | Parsed readings (HR, SpO2, RR, TEMP, BP_SYS, BP_DIA) |
| 49 | `monitor_parser.py` Conflicting-value rejection | Yes | Yes | PARTIAL | OCR text | Errors on conflicts |
| 50 | `monitor_parser.py` Technical range validation | Yes | Yes | PARTIAL | Parsed values | Accept/reject |
| 51 | `monitor_image.py` `process_monitor_image()` | Yes | Yes | PARTIAL | Image path | Full OCR report JSON |
| 52 | `auto_monitor_ocr.py` fixed regions | Yes | Yes | PARTIAL | Image path | Raw OCR per region |
| 53 | `region_ocr.py` interactive ROI calibration | Yes | Yes | PARTIAL | Image | Calibrated regions JSON |
| 54 | `ocr_readings_from_frame()` in `ICU_unified.py` | Yes | No | PARTIAL | Camera frame | Monitor readings dict |
| 55 | Tesseract OCR engine (`/usr/bin/tesseract`) | Yes | Yes | PARTIAL | Image | Text + confidence |

**Gap:** No perspective correction, no monitor display auto-detection, no GUI file picker.

---

## 12. Abnormality Detection & Alerts

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 56 | `abnormality_detector.py` `AbnormalityDetector.evaluate()` | Yes | Yes | PARTIAL | Readings + quality | AbnormalityResult |
| 57 | Configurable thresholds (`CRITICAL_THRESHOLDS`) | Yes | Yes | PARTIAL | — | Threshold map |
| 58 | Persistence frames (consecutive abnormal) | Yes | Yes | PARTIAL | — | Persistence count |
| 59 | Alert cooldown (60s) | Yes | Yes | PARTIAL | — | Cooldown timer |
| 60 | Duplicate-alert suppression | Yes | Yes | PARTIAL | Alert key | Duplicate detection |
| 61 | Severity classification | Yes | Yes | PARTIAL | — | warning/critical |
| 62 | `email_alert_manager.py` `EmailAlertManager` | Yes | Yes | PARTIAL | SMTP config | Email sent/delivered |
| 63 | Email test mode (no real SMTP) | Yes | Yes | PARTIAL | — | Test result |
| 64 | `alert_rules.py` `evaluate_demo_alerts()` | Yes | Yes | PARTIAL | Parser report | Demo alert status |

**Gap:** Alert history timeline not visualised in GUI. Email delivery status shown in overlay only.

---

## 13. Graphs & Reports

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 65 | `graph_generator.py` `generate_vital_graph()` | Yes | Yes | PARTIAL | timestamps + values | PNG graph |
| 66 | `graph_generator.py` `generate_combined_graph()` | Yes | Yes | PARTIAL | sessions dict | Combined PNG |
| 67 | `graph_generator.py` `generate_event_timeline()` | Yes | Yes | PARTIAL | events | Timeline PNG |
| 68 | `report_generator.py` `generate_report()` | Yes | Yes | PARTIAL | patient + session + graphs | PDF report |
| 69 | Vital-sign history graphs (periodic, every 30s) | Yes | No | PARTIAL | Monitoring data | PNG files |

**Gap:** Graphs not browsable from GUI; no CSV export from dashboard.

---

## 14. Evaluation Framework

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 70 | `evaluation/metrics.py` MAE, RMSE, MAPE, correlation, Bland–Altman | Yes | Yes | PARTIAL | camera + reference arrays | Metrics |
| 71 | `evaluation/compare.py` CSV comparison script | Yes | Yes | PARTIAL | Two CSVs | JSON report |
| 72 | `paper_comparison_targets()` — IEEE paper MAE targets | Yes | Yes | PARTIAL | — | Target values (comparison only) |

**Gap:** Evaluation not accessible from GUI; Bland–Altman plot not generated.

---

## 15. Visualisation / Dashboard

| # | Module / Function | Implemented | Demo-ready | GUI status | Required input | Expected output |
|---|---|---|---|---|---|---|
| 73 | `ICDashboard` OpenCV overlay in `ICU_unified.py` | Yes | No | CONNECTED | Frame + readings | Annotated frame |
| 74 | Vital sign cards with source tags [C]/[M] | Yes | No | CONNECTED | Readings | Coloured cards |
| 75 | Signal quality bar | Yes | No | CONNECTED | Quality float | Bar |
| 76 | Alerts panel | Yes | No | CONNECTED | Alerts | Text list |
| 77 | Camera mode indicator (NEAR/FAR) | Yes | No | CONNECTED | Mode | Text |
| 78 | Heatmap Analysis Centre (`heatmap_centre.py`) | Yes | Yes | PARTIAL | Viz module | Per-person heatmap groups |

---

## Summary Counts

| Category | Implemented | Demo-ready | Connected to GUI |
|---|---|---|---|
| Camera acquisition | 7 | 3 | PARTIAL |
| Human/patient detection | 5 | 1 | PARTIAL |
| Face detection | 4 | 1 | PARTIAL |
| ROI extraction | 5 | 2 | PARTIAL |
| Signal processing | 6 | 4 | PARTIAL |
| Heart-rate estimation | 4 | 2 | PARTIAL |
| Respiratory estimation | 4 | 1 | PARTIAL |
| Signal quality & heatmaps | 6 | 4 | PARTIAL |
| Quality management | 3 | 2 | PARTIAL |
| Session monitoring | 3 | 1 | PARTIAL |
| Monitor OCR | 8 | 3 | PARTIAL |
| Abnormality & alerts | 9 | 4 | PARTIAL |
| Graphs & reports | 5 | 2 | PARTIAL |
| Evaluation framework | 3 | 2 | PARTIAL |
| Visualisation/dashboard | 6 | 1 | CONNECTED |

**Most features are implemented in backend but NOT connected to a comprehensive GUI dashboard.** This task addresses that gap.
