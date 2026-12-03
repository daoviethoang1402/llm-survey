"""Resource probes read from the OS, and the machine fingerprint."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _proc_status(field: str) -> float | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(f"{field}:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def peak_rss_mb() -> float | None:
    """Peak host RAM of this process (VmHWM), in MB.

    VmHWM only grows, so it is the peak over the whole process lifetime — which is why
    every model runs in its own process (`harness/cli.py`).
    """
    return _proc_status("VmHWM") or _proc_status("VmRSS")


def total_ram_mb() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _nvidia_smi(*query: str) -> list[str]:
    try:
        result = subprocess.run(
            ["nvidia-smi", *query, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def gpu_name() -> str | None:
    lines = _nvidia_smi("--query-gpu=name")
    return lines[0] if lines else None


def device_used_mb() -> float | None:
    lines = _nvidia_smi("--query-gpu=memory.used")
    try:
        return float(lines[0]) if lines else None
    except ValueError:
        return None


def process_used_mb(pid: int) -> float | None:
    """VRAM used by `pid` according to the driver; `None` when not listed.

    Inside containers (e.g. Kaggle) the driver often cannot map PIDs, so the process
    is missing from the list; the sampler then falls back to the device delta.
    """
    for line in _nvidia_smi("--query-compute-apps=pid,used_memory"):
        parts = [item.strip() for item in line.split(",")]
        if len(parts) == 2 and parts[0] == str(pid):
            try:
                return float(parts[1])
            except ValueError:
                return None
    return None


def current_rss_mb() -> float | None:
    """Host RAM of this process right now (VmRSS), in MB."""
    return _proc_status("VmRSS")


@dataclass
class PhasePeak:
    """The poll with the highest RAM + VRAM in one phase, with both parts read at that poll."""

    total_mb: float
    ram_mb: float
    vram_mb: float


class MemorySampler:
    """Poll current RAM (VmRSS) and VRAM together; keep the highest sum per phase.

    The Orin Nano has one memory pool, so what matters is how much is in use at the same
    moment: RAM and VRAM are read in the same poll and added, and the poll with the largest
    sum is kept (the peak of the sum, not the sum of two peaks taken at different times).
    Phases: `load` (weights read and moved to the GPU: a short spike, the host copy is freed
    afterwards) and `gen` (warm-up + measured pass: the steady footprint).

    VRAM, preferred: per-process `used_memory` from the driver. Fallback when the process is
    not visible (containers): device `memory.used` minus the baseline taken before loading,
    exact as long as nothing else uses the GPU (one model per process). Without a GPU
    (`gpu=False`) VRAM is 0 and the total is RAM alone.

    A poll costs one or two `nvidia-smi` calls (tens of ms) plus one read of
    /proc/self/status; it runs in a background thread, outside the timed `generate()`.
    """

    POLL_S = 0.1
    PHASES = ("load", "gen")

    def __init__(self, gpu: bool, interval: float = POLL_S) -> None:
        self.gpu = gpu
        self.interval = interval
        self.baseline_mb: float | None = None
        self.phase = "load"
        self.peaks: dict[str, PhasePeak] = {}
        self.peak_vram_mb: float | None = None
        self.methods: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _vram(self) -> tuple[float | None, str | None]:
        if not self.gpu:
            return 0.0, None
        own = process_used_mb(os.getpid())
        if own is not None:
            return own, "per_process"
        device = device_used_mb()
        if device is not None and self.baseline_mb is not None:
            return max(0.0, device - self.baseline_mb), "device_delta"
        return None, None

    def sample(self) -> None:
        vram, method = self._vram()
        ram = current_rss_mb()  # read right after the driver answers: same poll, ~tens of ms apart
        if ram is None or vram is None:
            return
        with self._lock:
            if method:
                self.methods.add(method)
                self.peak_vram_mb = max(self.peak_vram_mb or 0.0, vram)
            peak = self.peaks.get(self.phase)
            if peak is None or ram + vram > peak.total_mb:
                self.peaks[self.phase] = PhasePeak(total_mb=ram + vram, ram_mb=ram, vram_mb=vram)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample()

    def start(self) -> "MemorySampler":
        if self.gpu:
            self.baseline_mb = device_used_mb()
        self.sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def set_phase(self, phase: str) -> None:
        """Close the current phase with one last poll, then start `phase`."""
        if phase not in self.PHASES:
            raise ValueError(f"unknown phase {phase!r}; known {self.PHASES}")
        self.sample()
        with self._lock:
            self.phase = phase
        self.sample()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=10.0)
            self._thread = None
        self.sample()

    def peak(self, phase: str) -> PhasePeak | None:
        return self.peaks.get(phase)

    @property
    def method(self) -> str | None:
        """How VRAM was read; `mixed` if the driver listed the process only in some polls."""
        if len(self.methods) > 1:
            return "mixed"
        return next(iter(self.methods), None)


def gpu_state() -> dict:
    """SM clock, max SM clock and temperature now: shows throttling (Kaggle T4s may throttle)."""
    lines = _nvidia_smi("--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu")
    if not lines:
        return {}
    try:
        sm, sm_max, temp = (float(item) for item in lines[0].split(","))
    except ValueError:
        return {}
    return {"gpu_sm_clock_mhz": sm, "gpu_sm_clock_max_mhz": sm_max, "gpu_temp_c": temp}


def git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
            timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "no-git"
    return result.stdout.strip()


def fingerprint(num_threads: int, extra: dict | None = None) -> dict:
    """Identity of a run: which machine, when, which versions."""
    data = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "gpu": gpu_name(),
        "cpu_count": os.cpu_count(),
        "num_threads": num_threads,
        "total_ram_mb": round(total_ram_mb(), 1),
        "python": sys.version.split()[0],
        "git_sha": git_sha(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **gpu_state(),
    }
    if extra:
        data.update(extra)
    return data
