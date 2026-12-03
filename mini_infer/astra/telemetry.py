"""Live telemetry collector for ASTRA adaptive control and dashboard streaming."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass


@dataclass(slots=True)
class StepTelemetry:
    """Single-step execution and resource snapshot."""

    step_id: int
    timestamp: float
    step_duration_ms: float
    prefill_tokens: int
    decode_tokens: int
    running_count: int
    waiting_count: int
    swapped_count: int
    prefilling_count: int
    kv_blocks_used: int
    kv_blocks_total: int
    prefix_hit_rate: float
    vram_used_mb: float
    vram_free_mb: float
    ram_available_mb: float
    controller_overhead_ms: float = 0.0

    @property
    def kv_utilization(self) -> float:
        if self.kv_blocks_total <= 0:
            return 0.0
        return self.kv_blocks_used / self.kv_blocks_total

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kv_utilization"] = round(self.kv_utilization, 4)
        return d


class TelemetryCollector:
    """Maintains rolling step history and EWMA latency/throughput statistics."""

    def __init__(self, history_size: int = 120) -> None:
        self.history: deque[StepTelemetry] = deque(maxlen=history_size)
        self.total_steps: int = 0
        self.total_generated_tokens: int = 0
        self.total_prefill_tokens: int = 0
        self.ewma_tpot_ms: float = 12.0
        self.ewma_ttft_ms: float = 45.0
        self.ewma_throughput_tps: float = 0.0
        self.ewma_controller_ms: float = 0.05
        self.peak_vram_mb: float = 0.0
        self._start_time: float = time.time()

    def record_step(self, snap: StepTelemetry) -> None:
        self.history.append(snap)
        self.total_steps += 1
        self.total_generated_tokens += snap.decode_tokens
        self.total_prefill_tokens += snap.prefill_tokens
        if snap.vram_used_mb > self.peak_vram_mb:
            self.peak_vram_mb = snap.vram_used_mb

        alpha = 0.25
        if snap.decode_tokens > 0 and snap.step_duration_ms > 0:
            step_tpot = snap.step_duration_ms / max(1, snap.running_count)
            self.ewma_tpot_ms = (1 - alpha) * self.ewma_tpot_ms + alpha * step_tpot
            inst_tps = (snap.decode_tokens / snap.step_duration_ms) * 1000.0
            self.ewma_throughput_tps = (1 - alpha) * self.ewma_throughput_tps + alpha * inst_tps
        if snap.prefill_tokens > 0 and snap.step_duration_ms > 0:
            self.ewma_ttft_ms = (1 - alpha) * self.ewma_ttft_ms + alpha * snap.step_duration_ms
        if snap.controller_overhead_ms > 0:
            self.ewma_controller_ms = (1 - alpha) * self.ewma_controller_ms + alpha * snap.controller_overhead_ms

    def latest(self) -> StepTelemetry | None:
        return self.history[-1] if self.history else None

    def summary(self) -> dict:
        last = self.latest()
        return {
            "uptime_s": round(time.time() - self._start_time, 1),
            "total_steps": self.total_steps,
            "total_generated_tokens": self.total_generated_tokens,
            "total_prefill_tokens": self.total_prefill_tokens,
            "ewma_tpot_ms": round(self.ewma_tpot_ms, 2),
            "ewma_ttft_ms": round(self.ewma_ttft_ms, 2),
            "ewma_throughput_tps": round(self.ewma_throughput_tps, 2),
            "ewma_controller_ms": round(self.ewma_controller_ms, 4),
            "peak_vram_mb": round(self.peak_vram_mb, 1),
            "latest": last.to_dict() if last is not None else None,
        }
