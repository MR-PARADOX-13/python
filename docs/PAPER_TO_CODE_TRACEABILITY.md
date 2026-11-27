# Paper-to-Code Traceability Matrix

**Paper:** "Contactless Patient Care Using Hospital IoT: CCTV-Camera-Based
Physiological Monitoring in ICU" — Haowen Wang, Jia Huang, Guowei Wang,
Hongzhou Lu, Wenjin Wang. *IEEE Internet of Things Journal*, Vol. 11, No. 4,
2024. DOI: 10.1109/JIOT.2023.3308477.

**Project:** `~/opencv-project` — unified ICU monitoring system (`ICU_unified.py`).

This matrix maps each relevant element of the reference paper to its concrete
implementation in this codebase, and classifies each item as:

- **A — Paper-described**: functionality explicitly described in the paper and
  implemented here following that description.
- **B — Engineering adaptation**: an adaptation required for this
  implementation (hardware, environment, or practicality) that departs from or
  simplifies the paper.
- **C — Additional**: functionality developed for this project that is beyond
  the paper's scope.

> **No reproduction claim.** An item marked "A" means the *method* is
> implemented, NOT that the paper's clinical accuracy has been reproduced.
> Accuracy here is demonstrated only on synthetic signals. Clinical validation
> would require the paper's authorized ICU dataset and procedure.

---

## 1. Camera Acquisition & Preprocessing

| Paper element | Classification | Module / Function | Notes |
|---|---|---|---|
| Real-time camera acquisition | A | `camera_acquisition.py` `CameraAcquisition` | Threaded, non-blocking capture |
| Configurable resolution / FPS | A | `camera_acquisition.py`, `config.py` | Env-configurable |
| Frame buffering + timestamps | A | `camera_acquisition.py` `Frame`, `CameraStats` | Monotonic timestamps, drop detection |
| Reconnection on frame loss | A | `camera_acquisition.py` | Auto-reconnect |
| Downsampling to 270×480 | B | configurable | Frame size configurable; 270×480 not hard-set by default |
| Near-/far-focus configurations | A | `config.py` `CAMERA_MODE_NEAR_FOCUS`/`FAR_FOCUS` | Mode toggle in live loop |
| Video-file input for testing | C | — | Camera index path; file input via OpenCV VideoCapture |

## 2. Multi-Scale Segmentation

| Paper element | Classification | Module / Function | Notes |
|---|---|---|---|
| Overlapping patches 28/48/70/100 px | A | `multi_scale_patcher.py` `PATCH_SIZES`, `MultiScalePatcher` | Exact paper sizes |
| Stride = patch_size / 2 | A | `multi_scale_patcher.py` `_generate_for_roi` | 50% overlap |
| Local signal extraction per patch | A | `multi_scale_patcher.py`, `hr_estimator.py` | Per-patch RGB buffers |
| Skin validation per patch | B | `multi_scale_patcher.py` `_is_valid_skin` | Heuristic skin gate (paper uses living-skin model) |
| Patch quality tracking | A | `multi_scale_patcher.py` `update_patch_quality`, `roi_extractor.py` | EMA smoothing |

## 3. Motion Estimation

| Paper element | Classification | Module / Function | Notes |
|---|---|---|---|
| Optical-flow motion extraction | A | `motion_extractor.py` `MotionExtractor.update` | Farneback dense flow |
| Horizontal / vertical motion | A | `motion_extractor.py` `MotionResult` | dx, dy per region |
| Temporal derivatives | A | `motion_extractor.py` `extract_patch_motion` | Frame differencing |
| Spatial gradients | B | via Farneback internally | Not exposed as separate PixFlow stage |
| PixFlow-style method | B | `motion_extractor.py` | Farneback used as practical equivalent |
| Local motion vectors | A | `motion_extractor.py` `PatchMotionResult` | Per-patch flow summary |

## 4. DIS-Based PPG Extraction

| Paper element | Classification | Module / Function | Notes |
|---|---|---|---|
| Decompositional Image Signal (DIS) | A | `signal_processor.py` `process_dis` | Core paper contribution |
| Normalized RGB derivatives | A | `process_dis` (ΔC/mean) | Per-channel temporal derivative |
| BVP signature projection [0.3, 0.8, 0.5] | A | `process_dis` `bvp_signature` | Normalized projection direction |
| RGB + motion fusion | A | `process_dis` `optical_flow_v` (OLS subtraction) | Motion regressed out |
| 4th-order Butterworth, 0.4–3.0 Hz | A | `process_dis` `order=4`, `low_hz=0.4` | Paper filter spec |
| Patch-level SNR | A | `signal_quality.py` `evaluate_patch`, `process_dis` `snr` | Periodogram SNR |
| Patch quality ranking | A | `hr_estimator.py` `estimate` | Quality-weighted selection |
| Global PPG reconstruction | A | `hr_estimator.py` `_aggregate` | Weighted combine |
| CHROM retained as benchmark | A | `signal_processor.py` `process_chrom` | Separately selectable |
| POS retained as benchmark | A | `signal_processor.py` `process_pos` | Separately selectable |

## 5. Face & Living-Skin Selection

| Paper element | Classification | Module / Function | Notes |
|---|---|---|---|
| Face detection | A | `face_detector.py` `FaceDetector` | MediaPipe Face Landmarker |
| Skin-region (forehead/cheek) selection | A | `face_detector.py`, `roi_extractor.py` | Landmark-based ROIs |
| Invalid-patch rejection | A | `roi_extractor.py` `_is_valid_skin_crop` | Skin/brightness gate |
| Occlusion handling | A | `face_detector.py` track decay, `patient_tracker.py` | Occlusion states |
| PPG quality heatmaps | A | `signal_quality.py` `generate_spatial_heatmap` | JET colormap |
| Living-skin classifier model | B | heuristic | Paper uses a learned living-skin model |

## 6. Heart-Rate Estimation

| Paper element | Classification | Module / Function | Notes |
|---|---|---|---|
| Global PPG → FFT frequency analysis | A | `signal_processor.py` `_estimate_frequency` | Periodogram |
| BPM estimation | A | `hr_estimator.py` `estimate` | peak_hz × 60 |
| Adaptive filtering ±25 BPM | A | `signal_processor.py` `process_adaptive_hr` | Second-pass narrowband |
| Signal confidence | A | `hr_estimator.py` `_aggregate` | Agreement + SNR |
| Motion-based rejection | A | `motion_rejection.py` + live loop | See §8 |
| No value when quality insufficient | A | `hr_estimator.py`, `quality_manager.py` | Returns None/INVALID |

## 7. Respiratory-Rate Estimation

| Paper element | Classification | Module / Function | Notes |
|---|---|---|---|
| Vertical optical-flow extraction | A | `motion_extractor.py`, live loop chest flow | `frame_flow[...,1]` |
| Chest region from face position | A | `ICU_unified.py` live loop (chest bbox from face) | Derived below face |
| Local respiratory signals | A | `rr_estimator.py` `add_motion_sample` | Chest motion buffer |
| Respiratory SNR | A | `rr_estimator.py` `estimate` | Periodogram SNR |
| FFT-based BR estimation | A | `rr_estimator.py` `estimate` | Band 0.13–0.5 Hz |
| Respiratory heatmaps | B | `heatmap_centre.py` respiratory_motion | Motion surfaced; dedicated heatmap panel partial |
| Face-box movement NOT used as RR | A | `rr_estimator.py` `estimate_from_face_motion` | Explicitly rejects face-only as RR |

## 8. Signal Quality & Motion Rejection

| Paper element | Classification | Module / Function | Notes |
|---|---|---|---|
| Motion intensity | A | `motion_extractor.py` `frame_motion_intensity` | Mean flow magnitude |
| 2-standard-deviation rejection | A | `motion_rejection.py` `MotionRejector` (`k_sigma=2.0`) | mean + 2σ threshold |
| Invalid measurement detection | A | `quality_manager.py` `classify` | VALID/INVALID/NOT_AVAILABLE |
| Missing-measurement tracking | A | `session_monitor.py`, `quality_manager.py` | NOT_AVAILABLE status |
| Confidence scores + timestamps | A | `quality_manager.py` `Measurement` | Full metadata |
| Preserve rejected estimates | A | `motion_rejection.py` `stats.rejected_values`, `raw_value_preserved` | For debugging |

## 9. Evaluation & Benchmarking

| Paper element | Classification | Module / Function | Notes |
|---|---|---|---|
| MAE / RMSE | A | `evaluation/metrics.py`, `benchmark.py` | |
| Pearson correlation | A | `evaluation/metrics.py` `correlation` | |
| Bland–Altman analysis | A | `evaluation/metrics.py` `bland_altman` | LoA ±1.96σ |
| HR ±5 BPM / BR ±3 tolerance | A | `benchmark.py` `HR_TOLERANCE_BPM`, `BR_TOLERANCE_BRPM` | Paper tolerances |
| DIS vs CHROM vs POS comparison | A | `benchmark.py` `run_benchmark` | Success/valid/rejection rate |
| FPS / latency | C | `benchmark.py` | Per-algorithm timing |
| Near-/far-focus comparison | B | `benchmark.py` trials | Supported via trial sets; not yet auto-swept |
| 25-ICU-patient clinical trial | — | NOT reproduced | Requires authorized dataset; not claimed |

## 10. Beyond the Paper (Project Additions — Class C)

| Feature | Module | Notes |
|---|---|---|
| Dynamic bedside-monitor detection | `bedside_monitor_detector.py` | Brand-independent CV detection + tracking |
| Monitor screen extraction + rectification | `monitor_screen_extractor.py` | Perspective correction, no hardcoded coords |
| Live monitor OCR + temporal tracking | `live_monitor_ocr.py` | Stale-reading detection, debounce |
| Saved-image OCR mode (Mode A) | `monitor_image.py`, `run_image_mode` | Independent operating mode |
| Intel CPU/GPU/NPU device management | `hardware_accelerator.py` | OpenVINO-optional, CPU fallback |
| Email alerts (SMTP, cooldown, dedup) | `email_alert_manager.py` | Interactive confirmation popup |
| SQLite + CSV session storage | `patient_data_manager.py` | |
| PDF / JSON reports | `report_generator.py` | |
| Unified OpenCV dashboard + Results Centre | `ICU_unified.py` | 11-tab results browser |

---

## Independence of Measurement Sources

Per the paper's separation of camera-derived physiology and (project-added)
monitor OCR, the two pipelines are kept strictly independent:

- **Pipeline A (camera-derived):** DIS/CHROM/POS → HR; optical flow → RR.
  Tagged `source="camera"`.
- **Pipeline B (monitor OCR):** detection → rectification → OCR → parse.
  Tagged `source="monitor_ocr"`.

Monitor OCR values fill only vitals the camera cannot produce (SpO2, BP, TEMP)
and **never overwrite** camera HR/RR. SpO2/BP/TEMP are always labelled as
monitor-displayed readings, never inferred from the RGB webcam.

---

## Validation Status

| Aspect | Status |
|---|---|
| Algorithm methods implemented | ✅ All paper methods above (Class A) |
| Unit/integration tests | ✅ 265 passing |
| Synthetic-signal accuracy (DIS) | ✅ MAE ≈ 1.1 BPM on clean synthetic HR |
| Real-patient accuracy | ❌ Not validated (no clinical dataset) |
| Real bedside-monitor footage | ❌ Not validated (synthetic frames only) |
| Intel GPU/NPU execution | ❌ Framework built; OpenVINO not installed in this env |
| Live camera end-to-end | ❌ Not validated (no webcam in build env) |

**This is a research/demo prototype. It is NOT a clinically validated medical
device and must not be used for clinical decisions.**
