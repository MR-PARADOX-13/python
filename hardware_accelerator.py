"""Intel heterogeneous-computing device management (CPU / GPU / NPU).

Detects available Intel inference devices via OpenVINO and selects the best
one for a given workload, with automatic fallback to CPU.

Design rules (per project spec):
- The application MUST remain fully functional using CPU alone.
- OpenVINO is OPTIONAL — if not installed, this cleanly reports CPU-only mode.
- NEVER introduce CUDA / NVIDIA-specific dependencies.
- Do not assume every model/operator supports GPU or NPU execution; validate
  and fall back.

Target hardware: Intel Core Ultra 7 258V, Intel Arc 140V iGPU, Intel NPU.

Typical usage::

    mgr = HardwareAccelerator()
    print(mgr.summary())
    device = mgr.select_device(preferred="GPU")   # falls back to CPU if absent
    compiled = mgr.compile_model(onnx_or_ir_path, device)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# Device identifiers (OpenVINO naming)
DEVICE_CPU = "CPU"
DEVICE_GPU = "GPU"
DEVICE_NPU = "NPU"
DEVICE_AUTO = "AUTO"

# Workload → preferred device order (first available wins, CPU always last)
WORKLOAD_PREFERENCES: dict[str, list[str]] = {
    # Neural object detection (YOLO monitor detection) → GPU preferred
    "monitor_detection": [DEVICE_GPU, DEVICE_NPU, DEVICE_CPU],
    # Neural OCR, if used → GPU then NPU
    "neural_ocr": [DEVICE_GPU, DEVICE_NPU, DEVICE_CPU],
    # Low-power sustained inference → NPU preferred
    "low_power_inference": [DEVICE_NPU, DEVICE_GPU, DEVICE_CPU],
    # Generic classification → AUTO lets OpenVINO decide
    "generic": [DEVICE_GPU, DEVICE_CPU],
}


@dataclass
class DeviceInfo:
    """Information about a single inference device."""
    name: str                       # "CPU", "GPU", "NPU"
    full_name: str = ""             # human-readable device name
    available: bool = False
    supported_properties: dict = field(default_factory=dict)


@dataclass
class AcceleratorStatus:
    """Overall accelerator availability snapshot."""
    openvino_available: bool = False
    openvino_version: Optional[str] = None
    devices: list[DeviceInfo] = field(default_factory=list)
    cpu_only: bool = True

    def device_names(self) -> list[str]:
        return [d.name for d in self.devices if d.available]


class HardwareAccelerator:
    """Detects Intel inference devices and selects the best with CPU fallback.

    The accelerator never fails hard: if OpenVINO is unavailable, it reports a
    CPU-only status and all selection calls return CPU.
    """

    def __init__(self) -> None:
        self._core = None
        self._status: Optional[AcceleratorStatus] = None
        self._detect()

    # ------------------------------------------------------------------ #
    # Detection
    # ------------------------------------------------------------------ #

    def _detect(self) -> None:
        """Probe OpenVINO and enumerate devices. Safe if OpenVINO absent."""
        status = AcceleratorStatus()
        try:
            import openvino as ov  # lazy, optional
            status.openvino_available = True
            status.openvino_version = getattr(ov, "__version__", "unknown")
            self._core = ov.Core()
            available = list(self._core.available_devices)
            for dev in available:
                # Normalise "GPU.0" → "GPU" family name for preference matching
                family = dev.split(".")[0]
                full_name = ""
                try:
                    full_name = self._core.get_property(dev, "FULL_DEVICE_NAME")
                except Exception:
                    full_name = dev
                status.devices.append(DeviceInfo(
                    name=family,
                    full_name=str(full_name),
                    available=True,
                ))
            status.cpu_only = not any(
                d.name in (DEVICE_GPU, DEVICE_NPU) for d in status.devices
            )
        except Exception:
            # OpenVINO not installed or failed → CPU-only software mode.
            status.openvino_available = False
            status.devices = [DeviceInfo(name=DEVICE_CPU, full_name="CPU (software)",
                                         available=True)]
            status.cpu_only = True
            self._core = None

        # Guarantee CPU is always present as a fallback target
        if not any(d.name == DEVICE_CPU for d in status.devices):
            status.devices.append(DeviceInfo(name=DEVICE_CPU, full_name="CPU",
                                             available=True))
        self._status = status

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @property
    def status(self) -> AcceleratorStatus:
        assert self._status is not None
        return self._status

    def is_available(self, device: str) -> bool:
        """True if the named device family is available."""
        return any(
            d.name == device and d.available for d in self.status.devices
        )

    def select_device(
        self,
        workload: str = "generic",
        preferred: Optional[str] = None,
    ) -> str:
        """Select the best available device for a workload, falling back to CPU.

        Parameters
        ----------
        workload:
            Key into WORKLOAD_PREFERENCES (e.g. "monitor_detection").
        preferred:
            Explicit device override ("GPU"/"NPU"/"CPU"/"AUTO"). If available,
            it is used; otherwise the workload preference order applies.

        Returns
        -------
        An available device name. CPU is always a valid last resort.
        """
        if preferred:
            if preferred == DEVICE_AUTO and self._core is not None:
                return DEVICE_AUTO
            if self.is_available(preferred):
                return preferred

        order = WORKLOAD_PREFERENCES.get(workload, [DEVICE_CPU])
        for dev in order:
            if self.is_available(dev):
                return dev
        return DEVICE_CPU

    def compile_model(self, model_path: str, device: Optional[str] = None,
                      workload: str = "generic"):
        """Compile an OpenVINO IR / ONNX model for a device, with CPU fallback.

        Returns the compiled model, or None if OpenVINO is unavailable
        (caller should then use its own CPU code path).
        """
        if self._core is None:
            return None  # CPU-only software mode; caller uses native fallback

        target = device or self.select_device(workload)
        try:
            model = self._core.read_model(model_path)
            return self._core.compile_model(model, target)
        except Exception:
            # Device/op unsupported → fall back to CPU
            try:
                model = self._core.read_model(model_path)
                return self._core.compile_model(model, DEVICE_CPU)
            except Exception:
                return None

    def summary(self) -> str:
        """Human-readable device summary for logs / dashboard."""
        s = self.status
        lines = ["Intel Hardware Acceleration:"]
        if not s.openvino_available:
            lines.append("  OpenVINO: not installed → CPU-only software mode")
        else:
            lines.append(f"  OpenVINO: {s.openvino_version}")
        for d in s.devices:
            if d.available:
                lines.append(f"  - {d.name}: {d.full_name}")
        lines.append(f"  CPU-only: {s.cpu_only}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        s = self.status
        return {
            "openvino_available": s.openvino_available,
            "openvino_version": s.openvino_version,
            "devices": [
                {"name": d.name, "full_name": d.full_name, "available": d.available}
                for d in s.devices
            ],
            "cpu_only": s.cpu_only,
        }


# Module-level singleton for convenient reuse
_default_accelerator: Optional[HardwareAccelerator] = None


def get_accelerator() -> HardwareAccelerator:
    """Return a shared HardwareAccelerator instance (detect once)."""
    global _default_accelerator
    if _default_accelerator is None:
        _default_accelerator = HardwareAccelerator()
    return _default_accelerator


if __name__ == "__main__":
    print(get_accelerator().summary())
