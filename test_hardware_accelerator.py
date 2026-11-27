"""Tests for Intel hardware-acceleration device management.

These tests must pass whether or not OpenVINO is installed. CPU is always a
valid fallback target.
"""

import pytest

from hardware_accelerator import (
    HardwareAccelerator,
    get_accelerator,
    AcceleratorStatus,
    DeviceInfo,
    DEVICE_CPU,
    DEVICE_GPU,
    DEVICE_NPU,
    DEVICE_AUTO,
    WORKLOAD_PREFERENCES,
)


class TestDetection:
    def test_init_does_not_raise(self):
        mgr = HardwareAccelerator()
        assert mgr.status is not None

    def test_cpu_always_available(self):
        mgr = HardwareAccelerator()
        assert mgr.is_available(DEVICE_CPU)

    def test_status_has_devices(self):
        mgr = HardwareAccelerator()
        assert len(mgr.status.devices) >= 1

    def test_device_names_includes_cpu(self):
        mgr = HardwareAccelerator()
        assert DEVICE_CPU in mgr.status.device_names()


class TestDeviceSelection:
    def test_select_falls_back_to_cpu(self):
        mgr = HardwareAccelerator()
        # Whatever the workload, selection must return an available device
        dev = mgr.select_device("monitor_detection")
        assert mgr.is_available(dev) or dev == DEVICE_AUTO

    def test_unavailable_preferred_falls_back(self):
        mgr = HardwareAccelerator()
        # If GPU absent, requesting it should not crash and returns a valid device
        dev = mgr.select_device("generic", preferred=DEVICE_GPU)
        assert mgr.is_available(dev) or dev == DEVICE_AUTO

    def test_cpu_preferred_returns_cpu(self):
        mgr = HardwareAccelerator()
        assert mgr.select_device("generic", preferred=DEVICE_CPU) == DEVICE_CPU

    def test_unknown_workload_returns_cpu(self):
        mgr = HardwareAccelerator()
        assert mgr.select_device("nonexistent_workload") == DEVICE_CPU

    def test_all_workloads_end_in_cpu(self):
        for order in WORKLOAD_PREFERENCES.values():
            assert order[-1] == DEVICE_CPU


class TestCompileModel:
    def test_compile_without_openvino_returns_none(self):
        mgr = HardwareAccelerator()
        # Nonexistent model path; must not raise
        result = mgr.compile_model("/nonexistent/model.xml")
        # Either None (CPU-only) or raises-safe None on read failure
        assert result is None


class TestReporting:
    def test_summary_is_string(self):
        mgr = HardwareAccelerator()
        s = mgr.summary()
        assert isinstance(s, str)
        assert "Intel Hardware Acceleration" in s

    def test_to_dict_structure(self):
        mgr = HardwareAccelerator()
        d = mgr.to_dict()
        assert "openvino_available" in d
        assert "devices" in d
        assert "cpu_only" in d
        assert isinstance(d["devices"], list)

    def test_cpu_only_flag_consistent(self):
        mgr = HardwareAccelerator()
        d = mgr.to_dict()
        # If cpu_only, no GPU/NPU should be available
        if d["cpu_only"]:
            assert not mgr.is_available(DEVICE_GPU)
            assert not mgr.is_available(DEVICE_NPU)


class TestSingleton:
    def test_get_accelerator_returns_same_instance(self):
        a = get_accelerator()
        b = get_accelerator()
        assert a is b

    def test_singleton_is_accelerator(self):
        assert isinstance(get_accelerator(), HardwareAccelerator)


class TestDataclasses:
    def test_device_info_defaults(self):
        d = DeviceInfo(name="CPU")
        assert d.name == "CPU"
        assert d.available is False

    def test_accelerator_status_defaults(self):
        s = AcceleratorStatus()
        assert s.cpu_only is True
        assert s.openvino_available is False
