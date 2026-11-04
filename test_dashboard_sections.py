"""Tests for the unified dashboard navigation sections.

Tests that each dashboard section renders without crashing using
synthetic data. No camera, no network, no real email required.
"""

import cv2
import numpy as np
from pathlib import Path
import tempfile
import json

from ICU_unified import (
    SECTION_LIVE, SECTION_HEATMAPS, SECTION_GRAPHS,
    SECTION_SESSION, SECTION_EVALUATION,
    SECTION_TITLES, SECTION_KEYS,
    render_heatmap_gallery, render_graph_dashboard,
    render_session_history, render_evaluation_centre,
    _load_image_safe, _fit_thumbnail, _thumbnail_grid,
    _draw_header, _draw_footer,
)
from config import CAMERA_MODE_NEAR_FOCUS, CAMERA_MODE_FAR_FOCUS


def _blank_frame(w=1280, h=720):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_section_constants():
    """Section constants and titles are defined."""
    assert SECTION_LIVE == "live"
    assert SECTION_HEATMAPS == "heatmaps"
    assert SECTION_GRAPHS == "graphs"
    assert SECTION_SESSION == "session"
    assert SECTION_EVALUATION == "evaluation"
    assert SECTION_TITLES[SECTION_LIVE] == "LIVE MONITORING"
    assert SECTION_TITLES[SECTION_HEATMAPS] == "HEATMAP GALLERY"
    assert SECTION_TITLES[SECTION_GRAPHS] == "SIGNAL GRAPHS"
    assert SECTION_TITLES[SECTION_SESSION] == "SESSION HISTORY"
    assert SECTION_TITLES[SECTION_EVALUATION] == "EVALUATION CENTRE"


def test_section_keys():
    """Section key mappings are defined."""
    assert ord("1") in SECTION_KEYS
    assert ord("2") in SECTION_KEYS
    assert ord("3") in SECTION_KEYS
    assert ord("4") in SECTION_KEYS
    assert ord("5") in SECTION_KEYS
    assert SECTION_KEYS[ord("1")] == SECTION_LIVE
    assert SECTION_KEYS[ord("2")] == SECTION_HEATMAPS
    assert SECTION_KEYS[ord("3")] == SECTION_GRAPHS
    assert SECTION_KEYS[ord("4")] == SECTION_SESSION
    assert SECTION_KEYS[ord("5")] == SECTION_EVALUATION


def test_load_image_safe_nonexistent():
    """_load_image_safe returns None for missing files."""
    assert _load_image_safe("/nonexistent/path.png") is None


def test_fit_thumbnail():
    """_fit_thumbnail resizes preserving aspect ratio."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    thumb = _fit_thumbnail(img, 100, 100)
    assert thumb is not None
    h, w = thumb.shape[:2]
    assert w <= 100 and h <= 100


def test_fit_thumbnail_none():
    """_fit_thumbnail returns None for None input."""
    assert _fit_thumbnail(None, 100, 100) is None


def test_thumbnail_grid_empty():
    """_thumbnail_grid handles empty items."""
    panel = _thumbnail_grid([], cols=3, cell_w=200, cell_h=150)
    assert panel is not None
    assert panel.shape[2] == 3


def test_thumbnail_grid_with_images():
    """_thumbnail_grid arranges images in a grid."""
    img1 = np.zeros((100, 200, 3), dtype=np.uint8)
    img2 = np.zeros((50, 100, 3), dtype=np.uint8)
    items = [(img1, "label1"), (img2, "label2"), (None, "missing")]
    panel = _thumbnail_grid(items, cols=2, cell_w=200, cell_h=150)
    assert panel is not None
    assert panel.shape[2] == 3


def test_draw_header_footer():
    """_draw_header and _draw_footer draw without crashing."""
    frame = _blank_frame()
    _draw_header(frame, "TEST TITLE", "test subtitle", 1, 5)
    _draw_footer(frame, "test hint")
    # Frame should be modified (non-black pixels in header area)
    assert frame[30, 20].sum() > 0


def test_render_heatmap_gallery_empty():
    """Heatmap gallery renders with no saved heatmaps."""
    frame = _blank_frame()

    class FakeHeatmapCentre:
        session_dir = Path(tempfile.mkdtemp()) / "heatmap_centre"
        session_dir.mkdir(parents=True, exist_ok=True)

    hc = FakeHeatmapCentre()
    result = render_heatmap_gallery(frame, hc, CAMERA_MODE_NEAR_FOCUS, 0)
    assert result is not None
    assert result.shape == frame.shape


def test_render_heatmap_gallery_with_image():
    """Heatmap gallery renders a saved heatmap image."""
    frame = _blank_frame()
    tmpdir = Path(tempfile.mkdtemp())
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img_path = tmpdir / "ppg_snr_heatmap_id0_20260101_000000.png"
    cv2.imwrite(str(img_path), img)
    meta = {
        "heatmap_type": "ppg_snr_heatmap",
        "person_id": 0,
        "camera_mode": CAMERA_MODE_NEAR_FOCUS,
    }
    meta_path = img_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta))

    class FakeHeatmapCentre:
        session_dir = tmpdir

    hc = FakeHeatmapCentre()
    result = render_heatmap_gallery(frame, hc, CAMERA_MODE_NEAR_FOCUS, 0)
    assert result is not None
    assert result.shape == frame.shape


def test_render_heatmap_gallery_far_focus():
    """Heatmap gallery renders in far-focus mode."""
    frame = _blank_frame()

    class FakeHeatmapCentre:
        session_dir = Path(tempfile.mkdtemp()) / "heatmap_centre"
        session_dir.mkdir(parents=True, exist_ok=True)

    hc = FakeHeatmapCentre()
    result = render_heatmap_gallery(frame, hc, CAMERA_MODE_FAR_FOCUS, 0)
    assert result is not None


def test_render_graph_dashboard_empty():
    """Graph dashboard renders with no saved graphs."""
    frame = _blank_frame()

    class FakeGraphGen:
        output_dir = Path(tempfile.mkdtemp()) / "graphs"
        output_dir.mkdir(parents=True, exist_ok=True)

    graph_data = {k: {"timestamps": [], "values": [],
                       "abnormal_mask": [], "unreliable_mask": []}
                  for k in ("HR", "SPO2", "RR", "TEMP_C", "BP_SYS", "BP_DIA")}

    class FakeConfig:
        camera_mode = CAMERA_MODE_NEAR_FOCUS

    result = render_graph_dashboard(frame, FakeGraphGen(), graph_data, FakeConfig())
    assert result is not None
    assert result.shape == frame.shape


def test_render_graph_dashboard_with_image():
    """Graph dashboard renders a saved graph image."""
    frame = _blank_frame()
    tmpdir = Path(tempfile.mkdtemp())
    img = np.zeros((200, 400, 3), dtype=np.uint8)
    img_path = tmpdir / "PATIENT-001_hr_20260101_000000.png"
    cv2.imwrite(str(img_path), img)

    class FakeGraphGen:
        output_dir = tmpdir

    graph_data = {"HR": {"timestamps": [], "values": [],
                          "abnormal_mask": [], "unreliable_mask": []},
                  "SPO2": {"timestamps": [], "values": [],
                           "abnormal_mask": [], "unreliable_mask": []},
                  "RR": {"timestamps": [], "values": [],
                         "abnormal_mask": [], "unreliable_mask": []},
                  "TEMP_C": {"timestamps": [], "values": [],
                             "abnormal_mask": [], "unreliable_mask": []},
                  "BP_SYS": {"timestamps": [], "values": [],
                             "abnormal_mask": [], "unreliable_mask": []},
                  "BP_DIA": {"timestamps": [], "values": [],
                             "abnormal_mask": [], "unreliable_mask": []}}

    class FakeConfig:
        camera_mode = CAMERA_MODE_NEAR_FOCUS

    result = render_graph_dashboard(frame, FakeGraphGen(), graph_data, FakeConfig())
    assert result is not None
    assert result.shape == frame.shape


def test_render_session_history():
    """Session history renders from SQLite/CSV data."""
    frame = _blank_frame()

    class FakeDataManager:
        session_id = "test_session_001"
        def get_session_summary(self):
            return {
                "total_readings": 10,
                "start_time": "2026-01-01T00:00:00",
                "end_time": "2026-01-01T00:10:00",
                "abnormal_events": [],
            }

    class FakeSession:
        def get_stats(self):
            class Stats:
                session_id = "test_session_001"
                patient_id = "PATIENT-001"
                start_time = "2026-01-01T00:00:00"
                end_time = "2026-01-01T00:10:00"
                total_duration_seconds = 600.0
                total_readings = 10
                valid_readings = 8
                low_confidence_readings = 1
                invalid_readings = 0
                not_available_readings = 1
                valid_measurement_percentage = 80.0
                average_hr = 75.0
                average_rr = 16.0
                min_hr = 70.0
                max_hr = 80.0
                min_rr = 14.0
                max_rr = 18.0
                rejected_measurements = 1
                occlusion_intervals = 0
                measurement_gaps = 0
            return Stats()

    result = render_session_history(frame, FakeDataManager(), FakeSession())
    assert result is not None
    assert result.shape == frame.shape


def test_render_evaluation_centre():
    """Evaluation centre renders offline research UI."""
    frame = _blank_frame()

    class FakeConfig:
        patient_id = "PATIENT-001"

    data_dir = Path(tempfile.mkdtemp())
    result = render_evaluation_centre(frame, FakeConfig(), data_dir)
    assert result is not None
    assert result.shape == frame.shape


def test_render_evaluation_centre_with_csv():
    """Evaluation centre renders with a reference CSV present."""
    frame = _blank_frame()
    tmpdir = Path(tempfile.mkdtemp())
    csv_path = tmpdir / "vitals_reference.csv"
    csv_path.write_text("timestamp,HR,RR\n2026-01-01T00:00:00,75,16\n")

    class FakeConfig:
        patient_id = "PATIENT-001"

    result = render_evaluation_centre(frame, FakeConfig(), tmpdir)
    assert result is not None
    assert result.shape == frame.shape


def test_all_sections_have_titles():
    """Every section has a title."""
    for section in (SECTION_LIVE, SECTION_HEATMAPS, SECTION_GRAPHS,
                     SECTION_SESSION, SECTION_EVALUATION):
        assert section in SECTION_TITLES
        assert SECTION_TITLES[section]


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
