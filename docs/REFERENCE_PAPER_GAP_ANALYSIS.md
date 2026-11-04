# Reference Paper Gap Analysis

**Paper:** "Contactless Patient Care Using Hospital IoT: CCTV-Camera-Based Physiological Monitoring in ICU" — Haowen Wang et al., IEEE 2024.

**Project:** `/home/sunny/opencv-project` — `ICU_unified.py` unified monitoring system.

**Status:** Late-stage working prototype. Gap analysis below classifies each paper feature against the actual implementation (verified by reading execution paths, not file/function names).

---

## Legend

| Classification | Meaning |
|---|---|
| ✅ Implemented | Feature exists and executes in the main pipeline; verified actual code path. |
| ⚠️ Partial | Feature exists but is incomplete, simplified, or not paper-aligned. |
| ❌ Missing | Feature not present in the repository. |
| ⚠️ Not Feasible | Not feasible with available camera/data (e.g. laptop webcam vs 18x optical zoom CCTV). |
| 🏥 Clinical Validation | Requires clinical data/validation before trust. |

---

## A. Camera Acquisition

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Configurable resolution & frame rate | Hardcoded 1280x720 in `camera_manager.py:32-33` | ⚠️ Partial | `camera_index` configurable via env; resolution/fps not configurable |
| Stable frame timestamps | System `time.monotonic()` in `ICU_unified.py:299` | ⚠️ Partial | No camera-native timestamp; no frame-drop detection |
| Frame-drop detection | Read-failure triggers reconnect in `camera_manager.py:45-54` | ⚠️ Partial | Detects failed reads but no drop-rate metric |
| Camera disconnection recovery | Reconnect logic in `camera_manager.py:56-62` | ✅ Implemented | Reconnects on read failure |
| Exposure/brightness monitoring | None | ❌ Missing | Not implemented |
| Frame-quality validation | Motion-based quality in `signal_quality_analyzer.py` | ⚠️ Partial | Whole-frame motion only, no per-patch quality |
| Non-blocking UI acquisition | Blocking `camera.read()` in main loop (`ICU_unified.py:298`) | ❌ Missing | UI and acquisition share the same thread |

---

## B. Patient and Face Detection

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Human/person detection | HOG + SVM in `patient_detector.py` | ✅ Implemented | OpenCV HOG people detector |
| Patient-region localisation | Bed region check in `patient_tracker.py:165-170` | ✅ Implemented | Configurable bed region |
| Face detection | None in main pipeline | ❌ Missing | MediaPipe face landmarking exists only in standalone scripts (`face_test.py`, `multi_face_roi.py`, `multi_face_signal.py`) — not integrated into `ICU_unified.py` |
| Face tracking between frames | Centroid matching in `patient_tracker.py:82-113` | ⚠️ Partial | Person-level tracking, not face-level |
| Multiple-person handling | HOG detects multiple; tracker assigns IDs | ⚠️ Partial | Person-level only; no face-level multi-person |
| Patient identity continuity (anonymous IDs) | `TrackedPerson.track_id` in `patient_tracker.py` | ✅ Implemented | Anonymous track IDs, no facial recognition |
| Partial occlusion | `PATIENT_TEMPORARILY_OCCLUDED` state | ✅ Implemented | 10-frame occlusion window |
| Patient movement | Motion intensity in `signal_quality_analyzer.py` | ⚠️ Partial | Whole-frame motion, not patient-specific |
| Lighting changes | CLAHE in OCR path only | ❌ Missing | No illumination normalization for PPG |
| Multiple people entering scene | HOG + tracker creates new tracks | ⚠️ Partial | Person-level, not face-level |

---

## C. Multi-Region ROI Extraction

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Face detection | None integrated | ❌ Missing | Only in standalone scripts |
| Skin-region extraction | None | ❌ Missing | No skin detection |
| Patch-based ROI division | None | ❌ Missing | No patch division |
| Patch suitability rejection | None | ❌ Missing | No patch rejection |
| Patch quality tracking | None | ❌ Missing | No per-patch quality |
| Dynamic best-patch selection | None | ❌ Missing | Single forehead hack only |
| Forehead ROI | Top 30% of person bbox in `ICU_unified.py:339-342` | ⚠️ Partial | Person bbox, not face bbox; no landmark guidance |
| Left/right cheek ROI | None | ❌ Missing | Not implemented |
| Other exposed skin regions | None | ❌ Missing | Not implemented |
| Reject clothing/background/shadows | None | ❌ Missing | No skin validation |

**Critical finding:** The main pipeline (`ICU_unified.py`) does NOT use face detection at all. It uses the top 30% of the *person* bounding box (from HOG) as a "forehead" ROI. This is not paper-aligned — the paper uses multiple small skin patches on the face.

---

## D. Temporal Signal Processing

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| RGB temporal signal extraction | `vital_signs_processor.py` buffers RGB | ✅ Implemented | Single ROI only |
| Temporal normalisation | Mean-normalization in `vital_signs_processor.py:80-83` | ✅ Implemented | Channel-wise |
| Motion-related signal extraction | None dedicated | ❌ Missing | No separate motion signal |
| Temporal concatenation/cumulative processing | None | ❌ Missing | Not implemented |
| Bandpass filtering | Butterworth bandpass in `vital_signs_processor.py:95-97` | ✅ Implemented | 0.7-3.0 Hz for HR |
| CHROM baseline | CHROM-style in `vital_signs_processor.py:87-104` | ✅ Implemented | `x = 3r - 2g`, `y = 1.5r + g - 1.5b` |
| POS algorithm | None | ❌ Missing | Not implemented |
| DIS algorithm | None | ❌ Missing | Not implemented |
| Signal detrending | `detrend="linear"` in periodogram | ✅ Implemented | In periodogram only |
| Noise rejection | Motion-based quality gate | ⚠️ Partial | Whole-frame only |
| Frequency-domain analysis | `scipy.signal.periodogram` | ✅ Implemented | Used for HR peak |
| Physiological frequency constraints | 0.7-3.0 Hz HR, 0.1-0.5 Hz RR | ✅ Implemented | Hardcoded, not configurable |
| Configurable sampling rate | Estimated from timestamps | ⚠️ Partial | Estimated, not configured |
| Configurable filter parameters | Hardcoded in `vital_signs_processor.py` | ⚠️ Partial | Not exposed via config |

---

## E. Signal Quality and SNR Heatmaps

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Per-patch SNR | None | ❌ Missing | No patch-level analysis |
| Spatial patch-quality heatmap | None | ❌ Missing | Not implemented |
| PPG SNR heatmap | None | ❌ Missing | Not implemented |
| Face/skin ROI heatmap | None | ❌ Missing | Not implemented |
| Motion-contamination heatmap | None | ❌ Missing | Not implemented |
| Selected-patch visualisation | None | ❌ Missing | Not implemented |
| Global physiological signal visualisation | Graph generator exists | ⚠️ Partial | Vital-sign history graphs only |
| Quality-weighted aggregation | None | ❌ Missing | Single ROI only |
| Low-quality patch rejection | None | ❌ Missing | Not implemented |
| Timestamped heatmap saving | None | ❌ Missing | Not implemented |

---

## F. Heart-Rate Estimation

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Best valid skin patches | Single person-bbox top-30% | ⚠️ Partial | Not face-based, no patch selection |
| Temporal colour variation extraction | RGB buffering in `vital_signs_processor.py` | ✅ Implemented | Single ROI |
| CHROM vs POS comparison | CHROM only | ⚠️ Partial | POS not implemented |
| DIS evaluation | None | ❌ Missing | Not implemented |
| Filtering | Butterworth bandpass | ✅ Implemented | 0.7-3.0 Hz |
| Pulse frequency estimation | Periodogram peak | ✅ Implemented | |
| Frequency to BPM conversion | `peak_hz * 60` | ✅ Implemented | |
| Signal quality calculation | SNR estimate in `vital_signs_processor.py:126-129` | ✅ Implemented | Pulse power / total power |
| Confidence tracking | None over time | ❌ Missing | No temporal confidence |
| Unreliable estimate rejection | `signal_quality < min_quality` gate | ⚠️ Partial | Whole-frame quality only |
| HR in BPM output | ✅ | ✅ Implemented | |
| Confidence score output | ❌ | ❌ Missing | Not output |
| SNR/quality score output | ✅ | ✅ Implemented | Internal only |
| Selected ROI count output | ❌ | ❌ Missing | Not tracked |
| Valid measurement status | ❌ | ❌ Missing | No status enum |
| Measurement timestamp | System time | ⚠️ Partial | `datetime.now(timezone.utc)` |

---

## G. Respiratory-Rate Estimation

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Chest/abdomen region detection | None | ❌ Missing | No upper-body/chest detection |
| Subtle respiratory movement tracking | Optical flow in standalone `face_motion_test.py` | ⚠️ Partial | Not integrated; face region only, not chest |
| Vertical motion signal extraction | Green channel low-pass (0.1-0.5 Hz) in `vital_signs_processor.py:116-124` | ⚠️ Partial | Uses face green channel, not chest movement |
| Remove irrelevant body movement | None | ❌ Missing | No motion separation |
| Configurable respiratory frequency limits | Hardcoded 0.1-0.5 Hz | ⚠️ Partial | Not configurable |
| Breathing cycle estimation | Periodogram peak in RR band | ✅ Implemented | From green channel |
| Respiratory rate calculation | `peak_rr_hz * 60` | ✅ Implemented | |
| Respiratory-motion heatmap | None | ❌ Missing | Not implemented |
| Confidence and signal quality | None for RR specifically | ❌ Missing | No RR-specific quality |
| Report "unavailable" when chest not visible | None | ❌ Missing | RR always attempted from face |

---

## H. Far-Focus / Near-Focus Modes

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Near-focus mode (face/skin ROIs, HR) | None | ❌ Missing | Not implemented |
| Far-focus mode (upper-body/chest, RR) | None | ❌ Missing | Not implemented |
| GUI mode switching | None | ❌ Missing | Not implemented |
| Active mode indication | None | ❌ Missing | Not implemented |
| Disclaimer about webcam vs CCTV zoom | None | ❌ Missing | Not implemented |

---

## I. Monitor OCR

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Live monitor camera input | `ocr_readings_from_frame()` in `ICU_unified.py:222-245` | ✅ Implemented | Full-frame OCR every 5s |
| Uploaded monitor images | `monitor_image.py` | ✅ Implemented | CLI tool |
| Monitor display detection | None | ❌ Missing | Full-frame OCR, no display region detection |
| Perspective correction | None | ❌ Missing | Not implemented |
| Display-region cropping | `auto_monitor_ocr.py` uses fixed normalized regions | ⚠️ Partial | Fixed regions, not auto-detected |
| OCR | `pytesseract` in multiple modules | ✅ Implemented | |
| Reading extraction | `monitor_parser.py` parses HR, SpO2, RR, TEMP, BP | ✅ Implemented | |
| Confidence evaluation | `monitor_image.py` computes mean token confidence | ⚠️ Partial | Not integrated into live pipeline |
| Unit validation | `monitor_parser.py` LIMITS | ✅ Implemented | Technical ranges only |
| Timestamped records | `patient_data_manager.py` records with timestamps | ✅ Implemented | |
| HR extraction | ✅ | ✅ Implemented | Via OCR parser |
| SpO2 extraction | ✅ | ✅ Implemented | Via OCR parser |
| RR extraction | ✅ | ✅ Implemented | Via OCR parser |
| Systolic BP extraction | ✅ | ✅ Implemented | Via OCR parser |
| Diastolic BP extraction | ✅ | ✅ Implemented | Via OCR parser |
| MAP extraction | None | ❌ Missing | Not in parser |
| Temperature extraction | ✅ | ✅ Implemented | Via OCR parser |
| No fabrication of missing readings | Parser returns missing fields | ✅ Implemented | |
| Value/unit/source/confidence/timestamp/validation per reading | Partial | ⚠️ Partial | Source text stored; confidence not stored per reading; no source tracking (camera vs monitor) |
| Distinguish camera-derived from monitor-derived | None — combined without source tags | ❌ Missing | `combined_readings` merges without source distinction |

---

## J. Patient Visualisation and Heatmap System

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Dedicated visualisation module | None | ❌ Missing | Dashboard draws on frame directly (`ICDashboard`) |
| Original camera frame | Shown in `cv2.imshow` | ✅ Implemented | |
| Human detection bounding boxes | `patient_detector.py:draw()` | ✅ Implemented | |
| Human segmentation mask | None | ❌ Missing | No segmentation model |
| Patient localisation heatmap | None | ❌ Missing | Not implemented |
| Face detection visualisation | None integrated | ❌ Missing | Only in standalone scripts |
| Skin ROI heatmap | None | ❌ Missing | Not implemented |
| Patch-level PPG SNR heatmap | None | ❌ Missing | Not implemented |
| Respiratory movement heatmap | None | ❌ Missing | Not implemented |
| Selected valid ROI visualisation | None | ❌ Missing | Not implemented |
| Monitor OCR bounding-box visualisation | None | ❌ Missing | Not implemented |
| OCR confidence heatmap | None | ❌ Missing | Not implemented |
| Still image: human detection allowed | `monitor_image.py` processes images | ✅ Implemented | |
| Still image: no temporal PPG/HR/RR | Enforced by design | ✅ Implemented | OCR only for still images |

---

## K. Quality Control and Measurement Validity

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Central measurement-quality manager | None | ❌ Missing | Quality checked ad-hoc in `abnormality_detector.py` |
| Measurement value | ✅ | ✅ Implemented | |
| Measurement source | ❌ | ❌ Missing | No source field (camera vs monitor) |
| Timestamp | ✅ | ✅ Implemented | `datetime.now(timezone.utc)` |
| Confidence | ❌ | ❌ Missing | Not computed per measurement |
| Signal quality | ✅ | ✅ Implemented | `signal_quality_analyzer.py` whole-frame |
| Valid/invalid status | ❌ | ❌ Missing | No status enum |
| Rejection reason | ❌ | ❌ Missing | Not tracked |
| VALID / LOW_CONFIDENCE / INVALID / NOT_AVAILABLE | ❌ | ❌ Missing | No status system |
| Never silently convert invalid to valid | Low-quality rejected in `abnormality_detector.py:56-61` | ✅ Implemented | But only whole-frame quality |

---

## L. Long-Term Monitoring

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Session start/stop | `S` key toggle in `ICU_unified.py:472-479` | ✅ Implemented | |
| Timestamped physiological readings | SQLite + CSV in `patient_data_manager.py` | ✅ Implemented | |
| Signal-quality history | Recorded per reading | ✅ Implemented | |
| Patient tracking continuity | `PatientTracker` | ✅ Implemented | |
| Temporary occlusion detection | `PATIENT_TEMPORARILY_OCCLUDED` state | ✅ Implemented | |
| Measurement availability percentage | None | ❌ Missing | Not computed |
| Measurement gaps | None | ❌ Missing | Not tracked |
| Long-term graphs | `GraphGenerator` | ✅ Implemented | Per-vital history |
| Session summaries | `PatientDataManager.get_session_summary()` | ✅ Implemented | |
| Valid measurement duration | None | ❌ Missing | Not computed |
| Total monitoring duration | Frame count only | ⚠️ Partial | `summary["duration"] = f"{frame_count} frames"` |
| Valid measurement percentage | None | ❌ Missing | Not computed |
| Average HR/RR when valid | None | ❌ Missing | Not computed |
| Min/max values | In abnormal events only | ⚠️ Partial | Abnormal events summary only |
| Signal-quality trends | None | ❌ Missing | Not tracked |
| Number of rejected measurements | None | ❌ Missing | Not tracked |
| Exclude invalid/occluded from valid stats | None | ❌ Missing | Not implemented |

---

## M. Abnormality Detection and Alerts

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Configurable thresholds | `CRITICAL_THRESHOLDS` in `config.py` | ✅ Implemented | |
| Persistence requirements | `PERSISTENCE_FRAMES` | ✅ Implemented | 3 consecutive readings |
| Quality-gated alerts | `signal_quality < min_quality` rejection | ✅ Implemented | Whole-frame quality |
| Duplicate-alert suppression | `EmailAlertManager._sent_keys` | ✅ Implemented | |
| Alert cooldown | `ALERT_COOLDOWN_SECONDS = 60` | ✅ Implemented | |
| Severity classification | `"warning"` / `"critical"` | ⚠️ Partial | All threshold breaches are "critical" |
| Alert history | `abnormal_events` table | ✅ Implemented | |
| Email delivery status | `delivered` field in result | ✅ Implemented | |
| Camera vs monitor source distinction | None | ❌ Missing | Not tracked |
| HR <50 or >120, RR <8 or >30 as demo reference | `CRITICAL_THRESHOLDS` matches | ✅ Implemented | Labeled as demo thresholds |
| No medical alarm from single noisy estimate | Persistence + quality gate | ✅ Implemented | |
| Single-image observation labeling | `review_required: True` in `monitor_image.py` | ✅ Implemented | |
| Not a replacement for medical devices | Warning in header and reports | ✅ Implemented | |

---

## N. Research Evaluation Framework

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| `evaluation/` directory | None | ❌ Missing | Not created |
| HR reference-data comparison | None | ❌ Missing | |
| RR reference-data comparison | None | ❌ Missing | |
| MAE/RMSE/MAPE | None | ❌ Missing | |
| Bland–Altman analysis | None | ❌ Missing | |
| Correlation analysis | None | ❌ Missing | |
| Measurement success rate | None | ❌ Missing | |
| Valid-data percentage | None | ❌ Missing | |
| Signal-quality analysis | None | ❌ Missing | |
| Per-session reports | None | ❌ Missing | |
| CSV exports | Vital signs CSV exists | ⚠️ Partial | Session CSV, not evaluation CSV |
| Reproducible evaluation scripts | None | ❌ Missing | |
| Synchronised reference import | None | ❌ Missing | |
| Synthetic signal tests | `test_vital_signs_processor.py` | ✅ Implemented | Basic synthetic HR test |
| Paper accuracy not claimed | Warning in code | ✅ Implemented | |
| Paper results as comparison targets only | Not documented | ❌ Missing | Not documented anywhere |

---

## O. Dashboard and GUI

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Live camera feed | `cv2.imshow("ICU Monitor", frame)` | ✅ Implemented | |
| Patient detection | HOG boxes drawn | ✅ Implemented | |
| Face/skin ROI visualisation | None | ❌ Missing | No face detection in pipeline |
| HR display | Vital card | ✅ Implemented | |
| RR display | Vital card | ✅ Implemented | |
| Monitor OCR readings | Combined without source | ⚠️ Partial | Shown but source not distinguished |
| Signal-quality indicator | Bar in dashboard | ✅ Implemented | Whole-frame quality |
| Active camera mode | None | ❌ Missing | Not implemented |
| Measurement validity | None | ❌ Missing | No validity indicator |
| Alert status | Alerts panel | ✅ Implemented | |
| Historical graphs | `GraphGenerator` | ✅ Implemented | Periodic generation |
| Heatmap gallery | None | ❌ Missing | Not implemented |
| Session start/stop | `S` key | ✅ Implemented | |
| Image upload and analysis | `monitor_image.py` CLI | ✅ Implemented | Not in GUI |
| PDF report export | `ReportGenerator` | ✅ Implemented | `R` key |
| Camera vs monitor visual indicators | None | ❌ Missing | Not implemented |
| Invalid/unavailable indicators | None | ❌ Missing | Not implemented |
| Separate analysis panel for research viz | None | ❌ Missing | Not implemented |

---

## P. Software Engineering and Testing

| Paper Requirement | Current Implementation | Status | Notes |
|---|---|---|---|
| Preserve existing virtual environment | `.venv/` exists | ✅ Implemented | |
| No global package installs | venv used | ✅ Implemented | |
| Pin dependencies in requirements file | None | ❌ Missing | No `requirements.txt` |
| Clear README | None | ❌ Missing | No `README.md` |
| Configuration examples | `.env` has real credentials | ⚠️ Partial | `.env` contains real Gmail credentials; no `.env.example` |
| `.env.example` without real credentials | None | ❌ Missing | |
| Logging | None (uses `print`) | ❌ Missing | No logging module |
| Structured error handling | Try/except in some places | ⚠️ Partial | Inconsistent |
| Type hints | Partial | ⚠️ Partial | Some functions typed, many not |
| Docstrings for important algorithms | Partial | ⚠️ Partial | Some modules have docstrings |
| Separate camera acquisition from signal processing | Partial | ⚠️ Partial | `CameraManager` separate but called inline in main loop |
| Separate GUI from backend | No | ❌ Missing | `ICDashboard` and processing in same loop |
| Avoid duplicated algorithm implementations | Yes | ✅ Implemented | No obvious duplication |
| Avoid unnecessary heavy dependencies | mediapipe + opencv + scipy + matplotlib | ⚠️ Partial | Reasonable set |
| Fix full-pytest hang | `pytest .` hangs on non-test files | ❌ Missing | Not fixed; `test_*.py` works fine |
| Tests don't open real camera | Test files don't | ✅ Implemented | |
| Tests don't send real emails | Test mode used | ✅ Implemented | |
| Tests don't depend on network | No network in tests | ✅ Implemented | |
| Tests don't wait indefinitely | No timeouts configured | ⚠️ Partial | No `pytest-timeout` |
| Tests don't require GUI display | No GUI in tests | ✅ Implemented | |
| Mock camera/email/network | Not needed for current tests | ✅ Implemented | |
| pytest timeouts | None | ❌ Missing | Not installed |
| Unit/integration/hardware test organisation | All in root as `test_*.py` | ⚠️ Partial | No subdirectory organisation |
| CI with GitHub Actions | None | ❌ Missing | No `.github/workflows` |

---

## Summary

**Already implemented correctly (retain):**
- Camera acquisition with reconnection
- HOG-based person detection + anonymous tracking
- Patient presence state machine (present/occluded/absent/uncertain)
- CHROM-style PPG from RGB samples
- Bandpass filtering (0.7-3.0 Hz HR, 0.1-0.5 Hz RR)
- Periodogram-based frequency estimation
- Whole-frame motion-based signal quality
- Monitor OCR parsing (HR, SpO2, RR, TEMP, BP_SYS, BP_DIA)
- OCR technical range validation and conflicting-value rejection
- Abnormality detection with persistence, cooldown, duplicate suppression
- Email alerts with test mode
- SQLite + CSV data recording
- Vital-sign history graphs and PDF reports
- 47 passing unit tests

**Partially implemented (needs upgrade):**
- Camera resolution/fps configurability (hardcoded)
- Face detection (exists in standalone scripts, not integrated)
- Multi-region ROI (single forehead hack from person bbox)
- Per-patch signal quality (whole-frame only)
- POS algorithm (CHROM only)
- Respiratory rate (face green channel, not chest movement)
- OCR confidence integration (computed but not stored/used)
- Source tracking (camera vs monitor readings merged)
- Configurable thresholds (exist but not all exposed)

**Missing (must implement):**
- Multi-region patch-based ROI pipeline
- Per-patch SNR and quality heatmaps
- POS algorithm implementation
- DIS algorithm (if feasible)
- Far-focus / near-focus camera modes
- Dedicated visualisation module with heatmaps
- Central measurement-quality manager with VALID/LOW_CONFIDENCE/INVALID/NOT_AVAILABLE status
- Long-term monitoring statistics (availability %, gaps, valid duration)
- Research evaluation framework (MAE, RMSE, Bland-Altman, etc.)
- requirements.txt, README.md, .env.example
- Logging, structured error handling, type hints
- pytest-timeout, CI configuration
- Test organisation (unit/integration/hardware)

**Not feasible with laptop webcam:**
- 18x optical zoom CCTV equivalence (must be documented as limitation)
- Chest/abdomen respiratory ROI (face-only webcam may not show chest)
