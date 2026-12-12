"""Local resource telemetry for Apple Silicon.

Apple Silicon uses *unified* memory: CPU and GPU share one physical pool. We therefore
report a single system pool (total/available/swap/pressure) and process RSS for the
Ollama server + runner processes and this Python process. We do NOT report separate
"VRAM", Metal allocations or KV-cache occupancy: none of these are exposed by the
instrumentation available here. (Note: GPU-resident model weights mapped by the
Ollama runner may or may not be counted in its RSS; treat runner RSS as a lower bound.)
Cloud-side memory is always recorded as unavailable.
"""
from __future__ import annotations

import os
import platform
import re
import subprocess
import time
from dataclasses import asdict, dataclass

import psutil


@dataclass
class MemorySnapshot:
    t: float
    total_bytes: int
    available_bytes: int
    used_percent: float
    swap_used_bytes: int
    pressure_level: str | None            # from `memory_pressure` (macOS), if available
    free_percent_reported: float | None
    ollama_rss_bytes: int | None
    ollama_runner_rss_bytes: int | None
    python_rss_bytes: int
    n_runner_processes: int

    def to_dict(self):
        return asdict(self)


def _ollama_procs():
    server, runners = [], []
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            name = (p.info["name"] or "").lower()
            cmd = " ".join(p.info["cmdline"] or []).lower()
            if "ollama" not in name and "ollama" not in cmd:
                continue
            if "runner" in cmd:
                runners.append(p)
            elif "serve" in cmd or name == "ollama":
                server.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return server, runners


def _rss(procs) -> int | None:
    tot, seen = 0, False
    for p in procs:
        try:
            tot += p.memory_info().rss
            seen = True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return tot if seen else None


_pressure_cache: tuple[float, str | None, float | None] = (0.0, None, None)


def memory_pressure() -> tuple[str | None, float | None]:
    """macOS `memory_pressure -Q` (cached for 5 s)."""
    global _pressure_cache
    now = time.time()
    if now - _pressure_cache[0] < 5:
        return _pressure_cache[1], _pressure_cache[2]
    level = free = None
    if platform.system() == "Darwin":
        try:
            out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=5).stdout
            m = re.search(r"free percentage:\s*(\d+)%", out)
            free = float(m.group(1)) if m else None
            level = "normal" if free is None or free >= 25 else "warn" if free >= 10 else "critical"
        except Exception:
            pass
    _pressure_cache = (now, level, free)
    return level, free


def snapshot() -> MemorySnapshot:
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    server, runners = _ollama_procs()
    level, free = memory_pressure()
    return MemorySnapshot(
        t=time.time(), total_bytes=vm.total, available_bytes=vm.available, used_percent=vm.percent,
        swap_used_bytes=sw.used, pressure_level=level, free_percent_reported=free,
        ollama_rss_bytes=_rss(server), ollama_runner_rss_bytes=_rss(runners),
        python_rss_bytes=psutil.Process(os.getpid()).memory_info().rss, n_runner_processes=len(runners),
    )


def hardware_summary() -> dict:
    return {
        "machine": platform.machine(), "system": platform.system(), "mac_ver": platform.mac_ver()[0],
        "processor": platform.processor(), "cpu_count": psutil.cpu_count(),
        "unified_memory_bytes": psutil.virtual_memory().total, "apple_silicon": platform.machine() == "arm64"
        and platform.system() == "Darwin",
    }
