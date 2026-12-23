"""T01: Per-Component Latency, Resource & Error Profiler.

Instruments vision, depth, tracking, clinical KG, and safety shield stages to measure:
  - Wall-clock latency distribution: mean, std, p50, p95, p99, max (ms)
  - GPU VRAM allocated & peak (MB) via PyTorch CUDA (graceful CPU fallback)
  - Process CPU utilization (%) via os.times / resource
  - Effective throughput (FPS)
  - Step-response reaction time (ms): time from input step change to filter/tracker convergence
"""

from __future__ import annotations

import csv
import json
import os
import resource
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore


@dataclass
class StageStats:
    name: str
    count: int
    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    vram_allocated_mb: float
    vram_peak_mb: float
    cpu_percent: float
    effective_fps: float

    def to_dict(self) -> dict:
        return {
            "stage": self.name,
            "count": self.count,
            "mean_ms": round(self.mean_ms, 4),
            "std_ms": round(self.std_ms, 4),
            "p50_ms": round(self.p50_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "p99_ms": round(self.p99_ms, 4),
            "max_ms": round(self.max_ms, 4),
            "vram_allocated_mb": round(self.vram_allocated_mb, 2),
            "vram_peak_mb": round(self.vram_peak_mb, 2),
            "cpu_percent": round(self.cpu_percent, 2),
            "effective_fps": round(self.effective_fps, 2),
        }


class ComponentProfiler:
    """Lightweight per-stage latency, VRAM, CPU, FPS, and step-response profiler."""

    def __init__(self, cuda_sync: bool = False) -> None:
        self.cuda_sync = cuda_sync
        self._latencies_ms: Dict[str, List[float]] = defaultdict(list)
        self._vram_alloc_mb: Dict[str, List[float]] = defaultdict(list)
        self._vram_peak_mb: Dict[str, List[float]] = defaultdict(list)
        self._cpu_pct: Dict[str, List[float]] = defaultdict(list)
        self._frame_times_ms: List[float] = []
        self._step_reactions_ms: List[float] = []

    def _sync_cuda(self) -> None:
        if self.cuda_sync and torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()

    @staticmethod
    def _sample_vram_mb() -> tuple[float, float]:
        if torch is not None and torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
            peak = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            return float(alloc), float(peak)
        return 0.0, 0.0

    @staticmethod
    def _proc_cpu_time() -> float:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return float(ru.ru_utime + ru.ru_stime)

    @contextmanager
    def stage(self, name: str):
        """Context manager timing one execution of `name`."""
        self._sync_cuda()
        t0 = time.perf_counter()
        c0 = self._proc_cpu_time()
        try:
            yield
        finally:
            self._sync_cuda()
            dt_s = max(time.perf_counter() - t0, 1e-9)
            dc_s = max(self._proc_cpu_time() - c0, 0.0)
            dt_ms = dt_s * 1000.0
            cpu_pct = min(100.0 * (dc_s / dt_s), 100.0 * (os.cpu_count() or 1))
            alloc_mb, peak_mb = self._sample_vram_mb()

            self._latencies_ms[name].append(dt_ms)
            self._vram_alloc_mb[name].append(alloc_mb)
            self._vram_peak_mb[name].append(peak_mb)
            self._cpu_pct[name].append(cpu_pct)

    def record_stage_ms(
        self,
        name: str,
        elapsed_ms: float,
        vram_alloc_mb: Optional[float] = None,
        vram_peak_mb: Optional[float] = None,
        cpu_pct: float = 0.0,
    ) -> None:
        if elapsed_ms < 0:
            raise ValueError(f"elapsed_ms must be >= 0, got {elapsed_ms}")
        if vram_alloc_mb is None or vram_peak_mb is None:
            a, p = self._sample_vram_mb()
            vram_alloc_mb = a if vram_alloc_mb is None else vram_alloc_mb
            vram_peak_mb = p if vram_peak_mb is None else vram_peak_mb
        self._latencies_ms[name].append(float(elapsed_ms))
        self._vram_alloc_mb[name].append(float(vram_alloc_mb))
        self._vram_peak_mb[name].append(float(vram_peak_mb))
        self._cpu_pct[name].append(float(cpu_pct))

    def record_frame_ms(self, total_frame_ms: float) -> None:
        if total_frame_ms < 0:
            raise ValueError("total_frame_ms must be >= 0")
        self._frame_times_ms.append(float(total_frame_ms))

    def measure_step_response_ms(
        self,
        response_series: Sequence[float],
        target_value: float,
        dt_ms: float,
        tol_fraction: float = 0.10,
        initial_value: float = 0.0,
    ) -> float:
        """Compute 90%-settling step-response reaction time (ms) from a discrete trajectory."""
        if dt_ms <= 0:
            raise ValueError("dt_ms must be > 0")
        if not response_series:
            return float("inf")
        step_mag = abs(target_value - initial_value)
        if step_mag < 1e-9:
            return 0.0
        tol = tol_fraction * step_mag
        for idx, val in enumerate(response_series):
            if abs(val - target_value) <= tol:
                rt = idx * dt_ms
                self._step_reactions_ms.append(rt)
                return float(rt)
        rt = len(response_series) * dt_ms
        self._step_reactions_ms.append(rt)
        return float(rt)

    def stage_summary(self, name: str) -> StageStats:
        vals = self._latencies_ms.get(name, [])
        if not vals:
            return StageStats(name, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        arr = np.asarray(vals, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        return StageStats(
            name=name,
            count=int(arr.size),
            mean_ms=mean_ms,
            std_ms=float(np.std(arr)),
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
            max_ms=float(np.max(arr)),
            vram_allocated_mb=float(np.mean(self._vram_alloc_mb[name])) if self._vram_alloc_mb[name] else 0.0,
            vram_peak_mb=float(np.max(self._vram_peak_mb[name])) if self._vram_peak_mb[name] else 0.0,
            cpu_percent=float(np.mean(self._cpu_pct[name])) if self._cpu_pct[name] else 0.0,
            effective_fps=1000.0 / mean_ms if mean_ms > 1e-6 else 0.0,
        )

    def total_pipeline_latency_s(self, quantile: float = 95.0) -> float:
        """Compute total system latency dt_sys (seconds) by summing stage latencies at `quantile`."""
        if self._frame_times_ms:
            return float(np.percentile(self._frame_times_ms, quantile)) / 1000.0
        total_ms = 0.0
        for name, vals in self._latencies_ms.items():
            if vals:
                total_ms += float(np.percentile(vals, quantile))
        return total_ms / 1000.0

    def summary(self) -> dict:
        stages = {name: self.stage_summary(name).to_dict() for name in sorted(self._latencies_ms.keys())}
        e2e_ms = self._frame_times_ms
        if e2e_ms:
            arr = np.asarray(e2e_ms, dtype=np.float64)
            e2e = {
                "count": int(arr.size),
                "mean_ms": round(float(np.mean(arr)), 4),
                "p50_ms": round(float(np.percentile(arr, 50)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "p99_ms": round(float(np.percentile(arr, 99)), 4),
                "effective_fps": round(1000.0 / max(float(np.mean(arr)), 1e-6), 2),
            }
        else:
            sum_p50 = sum(s["p50_ms"] for s in stages.values())
            sum_p95 = sum(s["p95_ms"] for s in stages.values())
            sum_p99 = sum(s["p99_ms"] for s in stages.values())
            sum_mean = sum(s["mean_ms"] for s in stages.values())
            e2e = {
                "count": max((s["count"] for s in stages.values()), default=0),
                "mean_ms": round(sum_mean, 4),
                "p50_ms": round(sum_p50, 4),
                "p95_ms": round(sum_p95, 4),
                "p99_ms": round(sum_p99, 4),
                "effective_fps": round(1000.0 / max(sum_mean, 1e-6), 2) if sum_mean > 0 else 0.0,
            }
        return {
            "stages": stages,
            "end_to_end": e2e,
            "dt_sys_p95_s": round(self.total_pipeline_latency_s(95.0), 6),
            "step_response_mean_ms": round(float(np.mean(self._step_reactions_ms)), 3) if self._step_reactions_ms else None,
        }

    def export_json(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.summary(), f, indent=2)
        return path

    def export_csv(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        summ = self.summary()["stages"]
        fieldnames = [
            "stage", "count", "mean_ms", "std_ms", "p50_ms", "p95_ms",
            "p99_ms", "max_ms", "vram_allocated_mb", "vram_peak_mb",
            "cpu_percent", "effective_fps",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in summ.values():
                writer.writerow(row)
        return path

    def reset(self) -> None:
        self._latencies_ms.clear()
        self._vram_alloc_mb.clear()
        self._vram_peak_mb.clear()
        self._cpu_pct.clear()
        self._frame_times_ms.clear()
        self._step_reactions_ms.clear()
