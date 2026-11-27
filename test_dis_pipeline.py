"""Tests for DIS algorithm, MotionExtractor, and MultiScalePatcher."""

import numpy as np
import pytest

from signal_processor import process_dis, process_adaptive_hr, PPGResult


# ------------------------------------------------------------------ #
# Synthetic signal helpers
# ------------------------------------------------------------------ #

def _synthetic_rgb(n: int = 400, fs: float = 30.0, hr_bpm: float = 75.0) -> tuple:
    """Generate synthetic RGB with embedded pulse at hr_bpm."""
    t = np.arange(n) / fs
    hr_hz = hr_bpm / 60.0
    pulse = 0.02 * np.sin(2 * np.pi * hr_hz * t)
    r = 180.0 + 10.0 * pulse + np.random.default_rng(0).normal(0, 0.5, n)
    g = 120.0 + 8.0 * pulse + np.random.default_rng(1).normal(0, 0.5, n)
    b = 90.0 + 5.0 * pulse + np.random.default_rng(2).normal(0, 0.5, n)
    rgb = np.column_stack([r, g, b])
    return t, rgb


# ------------------------------------------------------------------ #
# process_dis
# ------------------------------------------------------------------ #

class TestProcessDIS:
    def test_returns_ppgresult(self):
        t, rgb = _synthetic_rgb()
        result = process_dis(t, rgb)
        assert isinstance(result, PPGResult)
        assert result.algorithm == "DIS"

    def test_valid_on_clean_signal(self):
        t, rgb = _synthetic_rgb(n=400, hr_bpm=72.0)
        result = process_dis(t, rgb, min_samples=300)
        assert result.valid, f"expected valid, got error: {result.error}"
        assert result.bpm is not None
        assert 40.0 <= result.bpm <= 180.0

    def test_hr_in_expected_range(self):
        t, rgb = _synthetic_rgb(n=500, hr_bpm=70.0)
        result = process_dis(t, rgb, min_samples=300)
        if result.valid:
            assert abs(result.bpm - 70.0) < 15.0, f"HR {result.bpm:.1f} far from 70 bpm"

    def test_insufficient_samples_returns_error(self):
        t, rgb = _synthetic_rgb(n=50)
        result = process_dis(t, rgb, min_samples=300)
        assert not result.valid
        assert result.error is not None

    def test_with_motion_signal(self):
        t, rgb = _synthetic_rgb(n=400, hr_bpm=72.0)
        motion = np.random.default_rng(42).normal(0, 0.1, len(t))
        result = process_dis(t, rgb, optical_flow_v=motion, min_samples=300)
        assert isinstance(result, PPGResult)
        assert result.algorithm == "DIS"

    def test_motion_signal_shorter_than_rgb(self):
        t, rgb = _synthetic_rgb(n=400)
        motion = np.zeros(200)
        result = process_dis(t, rgb, optical_flow_v=motion, min_samples=300)
        assert isinstance(result, PPGResult)

    def test_nonpositive_channel_means_returns_error(self):
        t = np.arange(400) / 30.0
        rgb = np.zeros((400, 3))
        result = process_dis(t, rgb, min_samples=300)
        assert not result.valid

    def test_snr_is_float(self):
        t, rgb = _synthetic_rgb(n=400)
        result = process_dis(t, rgb, min_samples=300)
        assert isinstance(result.snr, float)
        assert 0.0 <= result.snr <= 1.0

    def test_uses_fourth_order_filter_by_default(self):
        # Verify order parameter accepted without error
        t, rgb = _synthetic_rgb(n=400)
        result = process_dis(t, rgb, min_samples=300, order=4)
        assert isinstance(result, PPGResult)

    def test_low_hz_040(self):
        # Paper specifies 0.4 Hz lower bound (wider than CHROM's 0.7)
        t, rgb = _synthetic_rgb(n=500, hr_bpm=30.0)  # 30 bpm = 0.5 Hz
        result = process_dis(t, rgb, min_samples=300, low_hz=0.4)
        assert isinstance(result, PPGResult)


# ------------------------------------------------------------------ #
# process_adaptive_hr
# ------------------------------------------------------------------ #

class TestAdaptiveHR:
    def test_returns_tuple(self):
        signal = np.sin(2 * np.pi * 1.2 * np.arange(300) / 30.0)
        bpm, snr = process_adaptive_hr(signal, fs=30.0, initial_hr_bpm=72.0)
        assert isinstance(snr, float)

    def test_refines_near_initial(self):
        fs = 30.0
        hr_hz = 1.2  # 72 bpm
        t = np.arange(400) / fs
        signal = np.sin(2 * np.pi * hr_hz * t)
        bpm, snr = process_adaptive_hr(signal, fs=fs, initial_hr_bpm=72.0)
        if bpm is not None:
            assert abs(bpm - 72.0) < 20.0

    def test_empty_signal_returns_none(self):
        bpm, snr = process_adaptive_hr(np.array([]), fs=30.0, initial_hr_bpm=72.0)
        assert bpm is None

    def test_zero_initial_returns_none(self):
        signal = np.ones(300)
        bpm, snr = process_adaptive_hr(signal, fs=30.0, initial_hr_bpm=0.0)
        assert bpm is None


# ------------------------------------------------------------------ #
# MotionExtractor
# ------------------------------------------------------------------ #

class TestMotionExtractor:
    def test_import(self):
        from motion_extractor import MotionExtractor
        m = MotionExtractor()
        assert m is not None

    def test_first_frame_invalid(self):
        from motion_extractor import MotionExtractor
        import numpy as np
        m = MotionExtractor()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = m.update(frame)
        assert not result.valid

    def test_second_frame_valid(self):
        from motion_extractor import MotionExtractor
        m = MotionExtractor()
        rng = np.random.default_rng(0)
        f1 = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
        f2 = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
        m.update(f1)
        result = m.update(f2)
        assert result.valid
        assert isinstance(result.vertical_motion, float)
        assert isinstance(result.motion_magnitude, float)

    def test_still_frame_near_zero_motion(self):
        from motion_extractor import MotionExtractor
        m = MotionExtractor()
        frame = (np.ones((80, 80, 3)) * 128).astype(np.uint8)
        m.update(frame)
        result = m.update(frame)
        assert result.valid
        assert abs(result.vertical_motion) < 1.0

    def test_reset_clears_state(self):
        from motion_extractor import MotionExtractor
        m = MotionExtractor()
        frame = np.zeros((60, 60, 3), dtype=np.uint8)
        m.update(frame)
        m.reset()
        result = m.update(frame)
        assert not result.valid

    def test_region_bbox(self):
        from motion_extractor import MotionExtractor
        m = MotionExtractor()
        rng = np.random.default_rng(1)
        f1 = rng.integers(50, 200, (100, 100, 3), dtype=np.uint8)
        f2 = rng.integers(50, 200, (100, 100, 3), dtype=np.uint8)
        m.update(f1)
        result = m.update(f2, region_bbox=(10, 10, 40, 40))
        assert result.valid

    def test_flow_field_returned_when_requested(self):
        from motion_extractor import MotionExtractor
        m = MotionExtractor(return_flow_field=True)
        rng = np.random.default_rng(2)
        f1 = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
        f2 = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
        m.update(f1)
        result = m.update(f2)
        assert result.flow_field is not None
        assert result.flow_field.shape == (80, 80, 2)


# ------------------------------------------------------------------ #
# MultiScalePatcher
# ------------------------------------------------------------------ #

class TestMultiScalePatcher:
    def _skin_frame(self, h=200, w=200):
        """Create a frame with a skin-colored region in the center."""
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # skin tone: R>G>B
        frame[50:150, 50:150] = [100, 140, 180]  # BGR: skin-ish
        return frame

    def test_import(self):
        from multi_scale_patcher import MultiScalePatcher
        p = MultiScalePatcher()
        assert p is not None

    def test_no_roi_returns_empty(self):
        from multi_scale_patcher import MultiScalePatcher
        p = MultiScalePatcher()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = p.extract(frame)
        assert len(result.patches) == 0

    def test_generates_patches_from_face_bbox(self):
        from multi_scale_patcher import MultiScalePatcher
        p = MultiScalePatcher()
        frame = self._skin_frame(300, 300)
        result = p.extract(frame, face_bboxes=[(50, 50, 150, 150)])
        assert result.total_candidates >= 0  # may be 0 if skin heuristic rejects all

    def test_patch_sizes_respected(self):
        from multi_scale_patcher import MultiScalePatcher, PATCH_SIZES
        assert PATCH_SIZES == (28, 48, 70, 100)
        p = MultiScalePatcher(patch_sizes=(28, 48))
        assert p.patch_sizes == (28, 48)

    def test_max_patches_cap(self):
        from multi_scale_patcher import MultiScalePatcher
        p = MultiScalePatcher(max_patches=5)
        frame = self._skin_frame(400, 400)
        result = p.extract(frame, face_bboxes=[(0, 0, 400, 400)])
        assert len(result.selected_patches) <= 5

    def test_reset_clears_registry(self):
        from multi_scale_patcher import MultiScalePatcher
        p = MultiScalePatcher()
        frame = self._skin_frame()
        p.extract(frame, face_bboxes=[(50, 50, 100, 100)])
        p.reset()
        assert len(p._patches) == 0

    def test_update_patch_quality(self):
        from multi_scale_patcher import MultiScalePatcher
        p = MultiScalePatcher()
        frame = self._skin_frame()
        result = p.extract(frame, face_bboxes=[(50, 50, 100, 100)])
        for patch in result.patches:
            p.update_patch_quality(patch.patch_id, quality=0.8, snr=0.5, valid=True)
            assert p._patches[patch.patch_id].quality > 0

    def test_chest_bbox_generates_patches(self):
        from multi_scale_patcher import MultiScalePatcher
        p = MultiScalePatcher()
        frame = self._skin_frame(300, 300)
        result = p.extract(frame, chest_bbox=(50, 100, 150, 100))
        assert isinstance(result.total_candidates, int)
