"""Tests for dynamic bedside-monitor detection, screen extraction, and live OCR."""

import numpy as np
import pytest

from bedside_monitor_detector import (
    BedsideMonitorDetector,
    MonitorCandidate,
    TrackedMonitor,
    _order_corners,
    _iou,
    MONITOR_NOT_DETECTED,
    MONITOR_DETECTED,
)
from monitor_screen_extractor import MonitorScreenExtractor, ExtractedScreen
from live_monitor_ocr import (
    LiveMonitorOCR,
    TrackedReading,
    OCR_IDLE,
    READINGS_AVAILABLE,
    LOW_CONFIDENCE,
)


def _frame_with_bright_rect(fw=640, fh=480, rect=(200, 150, 260, 180), bright=200):
    """Dark frame with a bright rectangle simulating a monitor screen."""
    frame = np.full((fh, fw, 3), 20, dtype=np.uint8)
    x, y, w, h = rect
    frame[y:y + h, x:x + w] = bright
    return frame


# ------------------------------------------------------------------ #
# Geometry helpers
# ------------------------------------------------------------------ #

class TestGeometry:
    def test_order_corners(self):
        pts = np.array([[10, 10], [100, 12], [98, 90], [8, 88]], dtype=np.float32)
        ordered = _order_corners(pts)
        assert ordered.shape == (4, 2)
        # TL has smallest sum
        assert ordered[0][0] < 50 and ordered[0][1] < 50
        # BR has largest sum
        assert ordered[2][0] > 50 and ordered[2][1] > 50

    def test_iou_identical(self):
        assert _iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)

    def test_iou_disjoint(self):
        assert _iou((0, 0, 10, 10), (50, 50, 10, 10)) == 0.0

    def test_iou_partial(self):
        iou = _iou((0, 0, 10, 10), (5, 0, 10, 10))
        assert 0.0 < iou < 1.0


# ------------------------------------------------------------------ #
# BedsideMonitorDetector
# ------------------------------------------------------------------ #

class TestBedsideMonitorDetector:
    def test_import_and_init(self):
        d = BedsideMonitorDetector()
        assert d.overall_state() == MONITOR_NOT_DETECTED

    def test_empty_frame_no_candidates(self):
        d = BedsideMonitorDetector()
        assert d.detect_candidates(np.zeros((480, 640, 3), dtype=np.uint8)) == []

    def test_none_frame_safe(self):
        d = BedsideMonitorDetector()
        assert d.detect_candidates(None) == []

    def test_detects_bright_rectangle(self):
        d = BedsideMonitorDetector()
        frame = _frame_with_bright_rect()
        candidates = d.detect_candidates(frame)
        assert len(candidates) >= 1
        assert isinstance(candidates[0], MonitorCandidate)
        assert candidates[0].brightness > 60

    def test_rejects_dark_rectangle(self):
        # A dark (non-illuminated) rectangle should be rejected by brightness gate
        d = BedsideMonitorDetector()
        frame = _frame_with_bright_rect(bright=30)
        candidates = d.detect_candidates(frame)
        assert len(candidates) == 0

    def test_tracking_assigns_persistent_id(self):
        d = BedsideMonitorDetector()
        frame = _frame_with_bright_rect()
        tracks1 = d.update(frame, timestamp=0.0)
        assert len(tracks1) >= 1
        first_id = tracks1[0].monitor_id
        tracks2 = d.update(frame, timestamp=0.1)
        ids = [t.monitor_id for t in tracks2]
        assert first_id in ids  # same monitor keeps its ID

    def test_primary_monitor(self):
        d = BedsideMonitorDetector()
        frame = _frame_with_bright_rect()
        d.update(frame, timestamp=0.0)
        primary = d.primary_monitor()
        assert primary is not None
        assert primary.state == MONITOR_DETECTED

    def test_overall_state_detected(self):
        d = BedsideMonitorDetector()
        frame = _frame_with_bright_rect()
        d.update(frame, timestamp=0.0)
        assert d.overall_state() == MONITOR_DETECTED

    def test_disappearance_drops_track(self):
        d = BedsideMonitorDetector(max_missing_frames=3)
        frame = _frame_with_bright_rect()
        d.update(frame, timestamp=0.0)
        blank = np.full((480, 640, 3), 20, dtype=np.uint8)
        for i in range(5):
            d.update(blank, timestamp=0.1 * (i + 1))
        assert d.primary_monitor() is None

    def test_reset(self):
        d = BedsideMonitorDetector()
        d.update(_frame_with_bright_rect(), timestamp=0.0)
        d.reset()
        assert d.overall_state() == MONITOR_NOT_DETECTED

    def test_draw_does_not_crash(self):
        d = BedsideMonitorDetector()
        frame = _frame_with_bright_rect()
        tracks = d.update(frame, timestamp=0.0)
        out = d.draw(frame.copy(), tracks)
        assert out.shape == frame.shape


# ------------------------------------------------------------------ #
# MonitorScreenExtractor
# ------------------------------------------------------------------ #

class TestMonitorScreenExtractor:
    def test_import(self):
        assert MonitorScreenExtractor() is not None

    def test_extract_rectifies_screen(self):
        ex = MonitorScreenExtractor()
        frame = _frame_with_bright_rect(rect=(200, 150, 260, 180))
        corners = np.array([[200, 150], [460, 150], [460, 330], [200, 330]],
                           dtype=np.float32)
        screen = ex.extract(frame, corners)
        assert screen is not None
        assert isinstance(screen, ExtractedScreen)
        assert screen.valid
        assert screen.ocr_ready.ndim == 2  # grayscale

    def test_upscales_small_screen(self):
        ex = MonitorScreenExtractor(min_output_width=480)
        frame = _frame_with_bright_rect(rect=(100, 100, 80, 60))
        corners = np.array([[100, 100], [180, 100], [180, 160], [100, 160]],
                           dtype=np.float32)
        screen = ex.extract(frame, corners)
        assert screen is not None
        assert screen.width >= 480

    def test_degenerate_corners_return_none(self):
        ex = MonitorScreenExtractor()
        frame = _frame_with_bright_rect()
        corners = np.array([[10, 10], [11, 10], [11, 11], [10, 11]],
                           dtype=np.float32)
        screen = ex.extract(frame, corners)
        assert screen is None

    def test_wrong_corner_count_returns_none(self):
        ex = MonitorScreenExtractor()
        frame = _frame_with_bright_rect()
        assert ex.extract(frame, np.array([[0, 0], [1, 1]], dtype=np.float32)) is None

    def test_perspective_corrects_skewed_quad(self):
        ex = MonitorScreenExtractor()
        frame = _frame_with_bright_rect()
        # Skewed (non-rectangular) corners → should still rectify to rectangle
        corners = np.array([[210, 160], [455, 150], [460, 325], [205, 320]],
                           dtype=np.float32)
        screen = ex.extract(frame, corners)
        assert screen is not None
        assert screen.width > 0 and screen.height > 0


# ------------------------------------------------------------------ #
# LiveMonitorOCR
# ------------------------------------------------------------------ #

class TestLiveMonitorOCR:
    def test_import(self):
        assert LiveMonitorOCR() is not None

    def test_none_image_returns_idle(self):
        ocr = LiveMonitorOCR()
        result = ocr.process(None, timestamp=0.0)
        assert result.state == OCR_IDLE

    def test_empty_image_returns_idle(self):
        ocr = LiveMonitorOCR()
        result = ocr.process(np.array([]), timestamp=0.0)
        assert result.state == OCR_IDLE

    def test_low_confidence_marks_low(self, monkeypatch):
        ocr = LiveMonitorOCR(min_token_confidence=90.0)
        # Force OCR to return low confidence
        monkeypatch.setattr(ocr, "_ocr_image", lambda img: ("HR 72", 20.0))
        img = np.zeros((100, 200), dtype=np.uint8)
        result = ocr.process(img, timestamp=0.0)
        assert result.state == LOW_CONFIDENCE

    def test_debounce_requires_confirmations(self, monkeypatch):
        ocr = LiveMonitorOCR(min_token_confidence=10.0, min_confirmations=2)
        monkeypatch.setattr(ocr, "_ocr_image",
                            lambda img: ("HR 72 SPO2 98", 80.0))
        img = np.zeros((100, 200), dtype=np.uint8)
        # First pass: pending, not yet committed
        ocr.process(img, timestamp=0.0)
        assert "HR" not in ocr.current_values()
        # Second pass: confirmed → committed
        ocr.process(img, timestamp=0.5)
        assert ocr.current_values().get("HR") == 72.0

    def test_changed_value_new_provenance(self, monkeypatch):
        ocr = LiveMonitorOCR(min_token_confidence=10.0, min_confirmations=1)
        seq = iter([("HR 72", 80.0), ("HR 72", 80.0), ("HR 88", 80.0),
                    ("HR 88", 80.0)])
        monkeypatch.setattr(ocr, "_ocr_image", lambda img: next(seq))
        img = np.zeros((100, 200), dtype=np.uint8)
        ocr.process(img, timestamp=0.0)
        ocr.process(img, timestamp=0.5)
        r1 = ocr.current_values().get("HR")
        ocr.process(img, timestamp=1.0)
        ocr.process(img, timestamp=1.5)
        r2 = ocr.current_values().get("HR")
        assert r1 == 72.0
        assert r2 == 88.0

    def test_stale_marking(self, monkeypatch):
        ocr = LiveMonitorOCR(min_token_confidence=10.0, min_confirmations=1,
                             stale_after_seconds=2.0)
        monkeypatch.setattr(ocr, "_ocr_image", lambda img: ("HR 72", 80.0))
        img = np.zeros((100, 200), dtype=np.uint8)
        ocr.process(img, timestamp=0.0)
        ocr.process(img, timestamp=0.5)
        assert ocr.current_values().get("HR") == 72.0
        # No new confirmation for > stale window → marked stale, excluded
        monkeypatch.setattr(ocr, "_ocr_image", lambda img: ("", 0.0))
        ocr.process(None, timestamp=10.0)
        assert "HR" not in ocr.current_values(include_stale=False)
        assert "HR" in ocr.current_values(include_stale=True)

    def test_reading_source_is_monitor_ocr(self, monkeypatch):
        ocr = LiveMonitorOCR(min_token_confidence=10.0, min_confirmations=1)
        monkeypatch.setattr(ocr, "_ocr_image", lambda img: ("HR 72", 80.0))
        img = np.zeros((100, 200), dtype=np.uint8)
        ocr.process(img, timestamp=0.0)
        r = ocr.process(img, timestamp=0.5)
        hr = r.readings["HR"].to_dict()
        assert hr["source"] == "monitor_ocr"  # distinguished from camera

    def test_reset(self, monkeypatch):
        ocr = LiveMonitorOCR(min_token_confidence=10.0, min_confirmations=1)
        monkeypatch.setattr(ocr, "_ocr_image", lambda img: ("HR 72", 80.0))
        img = np.zeros((100, 200), dtype=np.uint8)
        ocr.process(img, timestamp=0.0)
        ocr.reset()
        assert ocr.current_values() == {}


# ------------------------------------------------------------------ #
# End-to-end pipeline
# ------------------------------------------------------------------ #

class TestEndToEnd:
    def test_detect_extract_pipeline(self):
        """Detector → extractor produces an OCR-ready image without crashing."""
        detector = BedsideMonitorDetector()
        extractor = MonitorScreenExtractor()
        frame = _frame_with_bright_rect(rect=(180, 120, 300, 200))
        tracks = detector.update(frame, timestamp=0.0)
        assert len(tracks) >= 1
        primary = detector.primary_monitor()
        assert primary is not None
        screen = extractor.extract(frame, primary.corners)
        assert screen is not None
        assert screen.ocr_ready.ndim == 2
