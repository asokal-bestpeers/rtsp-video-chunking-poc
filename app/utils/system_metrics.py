"""System CPU, RAM, and per-process resource snapshot helpers (`psutil`).

Why this file exists:
    Allows StreamManager to check whether the host has enough CPU and memory
    before starting another FFmpeg `libx264` encoder, and lets status APIs
    report per-process FFmpeg resource usage.
"""

from __future__ import annotations

import logging
import os

import psutil

from app.models.domain import HostMetrics, ProcessMetrics

logger = logging.getLogger(__name__)

_BYTES_PER_MB = 1024 * 1024


def get_host_metrics() -> HostMetrics:
    """
    Collect a non-blocking snapshot of host CPU %, RAM, and 1-minute load.

    Returns:
        `HostMetrics` dataclass containing current resource values.
    """
    memory = psutil.virtual_memory()

    load_avg_1m: float | None = None
    if hasattr(os, "getloadavg"):
        try:
            load_avg_1m = round(os.getloadavg()[0], 2)
        except OSError:
            load_avg_1m = None

    # interval=None returns immediately without blocking the event loop.
    return HostMetrics(
        cpu_percent=round(psutil.cpu_percent(interval=None), 2),
        ram_total_mb=round(memory.total / _BYTES_PER_MB, 2),
        ram_available_mb=round(memory.available / _BYTES_PER_MB, 2),
        ram_percent=round(memory.percent, 2),
        cpu_count=psutil.cpu_count(logical=True) or 1,
        load_avg_1m=load_avg_1m,
    )


def get_process_metrics(pid: int) -> ProcessMetrics | None:
    """
    Collect CPU % and RAM usage for a specific process ID.

    Args:
        pid: Operating-system process ID (for example, an FFmpeg PID).

    Returns:
        `ProcessMetrics` if the process is running and readable, else `None`.
    """
    try:
        process = psutil.Process(pid)
        # oneshot() fetches multiple process values in one system call.
        with process.oneshot():
            memory_info = process.memory_info()
            cpu_percent = process.cpu_percent(interval=None)
            status = process.status()
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        logger.debug("Process metrics unavailable. pid=%s", pid)
        return None

    return ProcessMetrics(
        pid=pid,
        cpu_percent=round(cpu_percent, 2),
        rss_mb=round(memory_info.rss / _BYTES_PER_MB, 2),
        status=status,
    )
