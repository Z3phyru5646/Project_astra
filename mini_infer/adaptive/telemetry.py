"""
Telemetry Collection for ASTRA Adaptive Engine.

Collects, aggregates, and exposes system-level metrics for the adaptive controller
and digital twin predictor.
"""

from __future__ import annotations

import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import torch

if TYPE_CHECKING:
    from ..core.config import EngineConfig
    from ..runtime.scheduler import Scheduler
    from ..cache.kv_cache import KVCacheManager
    from .controller import TelemetrySnapshot, StrategyConfig


@dataclass(slots=True)
class RequestMetrics:
    """Per-request metrics."""
    request_id: str
    prompt_len: int
    output_len: int = 0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    start_time: float = field(default_factory=time.time)
    first_token_time: float | None = None
    end_time: float | None = None
    finished: bool = False


@dataclass(slots=True)
class SystemMetrics:
    """Aggregated system metrics."""
    # Throughput
    total_tokens_generated: int = 0
    total_requests_completed: int = 0
    total_requests_failed: int = 0
    # Latency
    ttft_samples: list[float] = field(default_factory=list)
    tpot_samples: list[float] = field(default_factory=list)
    e2e_latency_samples: list[float] = field(default_factory=list)
    # Memory
    peak_gpu_memory_allocated: int = 0
    peak_gpu_memory_reserved: int = 0
    # Controller
    controller_decisions: int = 0
    controller_switches: int = 0
    controller_total_overhead_ms: float = 0.0
    # Speculation
    spec_draft_tokens: int = 0
    spec_accepted_tokens: int = 0


class TelemetryCollector:
    """
    Collects and aggregates telemetry from the inference engine.

    Designed for minimal overhead: uses lock-free operations where possible,
    batches metric updates, and provides efficient percentile computation.
    """

    def __init__(
        self,
        config: "EngineConfig",
        scheduler: "Scheduler",
        kv_cache: "KVCacheManager",
        sample_interval: float = 1.0,  # seconds
        max_samples: int = 1000,
    ):
        self.config = config
        self.scheduler = scheduler
        self.kv_cache = kv_cache
        self.sample_interval = sample_interval
        self.max_samples = max_samples

        # Request tracking
        self._active_requests: dict[str, RequestMetrics] = {}
        self._completed_requests: deque[RequestMetrics] = deque(maxlen=max_samples)

        # System metrics
        self.system_metrics = SystemMetrics()

        # Sampling
        self._last_sample_time = time.time()
        self._sample_lock = threading.Lock()

        # GPU memory tracking
        self._peak_allocated = 0
        self._peak_reserved = 0

        # Callbacks for external consumers (controller, digital twin, UI)
        self._telemetry_callbacks: list[Callable[["TelemetrySnapshot"], None]] = []

    def register_callback(self, callback: Callable[["TelemetrySnapshot"], None]) -> None:
        """Register a callback to receive telemetry snapshots."""
        self._telemetry_callbacks.append(callback)

    def on_request_start(self, request_id: str, prompt_token_ids: list[int]) -> None:
        """Called when a request starts prefill."""
        self._active_requests[request_id] = RequestMetrics(
            request_id=request_id,
            prompt_len=len(prompt_token_ids),
            start_time=time.time(),
        )

    def on_first_token(self, request_id: str) -> None:
        """Called when first token is generated for a request."""
        if request_id in self._active_requests:
            req = self._active_requests[request_id]
            req.first_token_time = time.time()
            req.ttft_ms = (req.first_token_time - req.start_time) * 1000

    def on_token_generated(self, request_id: str) -> None:
        """Called for each generated token."""
        if request_id in self._active_requests:
            req = self._active_requests[request_id]
            req.output_len += 1
            self.system_metrics.total_tokens_generated += 1

    def on_request_finish(self, request_id: str, finish_reason: str = "stop") -> None:
        """Called when a request finishes."""
        if request_id not in self._active_requests:
            return

        req = self._active_requests.pop(request_id)
        req.end_time = time.time()
        req.finished = True

        # Compute TPOT
        if req.first_token_time and req.output_len > 1:
            total_decode_time = (req.end_time - req.first_token_time) * 1000
            req.tpot_ms = total_decode_time / (req.output_len - 1)
        elif req.first_token_time:
            req.tpot_ms = 0.0

        # E2E latency
        req.e2e_latency_ms = (req.end_time - req.start_time) * 1000

        # Store completed request
        self._completed_requests.append(req)
        self.system_metrics.total_requests_completed += 1

        # Update latency samples (keep last 1000)
        self.system_metrics.ttft_samples.append(req.ttft_ms)
        if req.tpot_ms > 0:
            self.system_metrics.tpot_samples.append(req.tpot_ms)
        self.system_metrics.e2e_latency_samples.append(req.e2e_latency_ms)

        for lst in [self.system_metrics.ttft_samples,
                    self.system_metrics.tpot_samples,
                    self.system_metrics.e2e_latency_samples]:
            if len(lst) > self.max_samples:
                lst.pop(0)

    def on_request_fail(self, request_id: str) -> None:
        """Called when a request fails."""
        self._active_requests.pop(request_id, None)
        self.system_metrics.total_requests_failed += 1

    def on_speculation_step(self, draft_tokens: int, accepted_tokens: int) -> None:
        """Record speculative decoding metrics."""
        self.system_metrics.spec_draft_tokens += draft_tokens
        self.system_metrics.spec_accepted_tokens += accepted_tokens

    def on_controller_decision(self, switched: bool, overhead_ms: float) -> None:
        """Record controller decision."""
        self.system_metrics.controller_decisions += 1
        if switched:
            self.system_metrics.controller_switches += 1
        self.system_metrics.controller_total_overhead_ms += overhead_ms

    def maybe_sample(self) -> "TelemetrySnapshot | None":
        """
        Collect a telemetry snapshot if sample interval has elapsed.
        Returns snapshot or None if not time yet.
        """
        now = time.time()
        if now - self._last_sample_time < self.sample_interval:
            return None

        with self._sample_lock:
            self._last_sample_time = now
            return self._collect_snapshot()

    def _collect_snapshot(self) -> "TelemetrySnapshot":
        """Collect current telemetry snapshot."""
        # Scheduler state
        num_waiting = self.scheduler.num_waiting()
        num_running = self.scheduler.num_running()
        num_prefilling = self.scheduler.num_prefilling()
        num_swapped = self.scheduler.num_swapped()

        # Running requests stats
        running_states = self.scheduler.get_running_states()
        avg_prompt_len = 0.0
        avg_output_len = 0.0
        if running_states:
            avg_prompt_len = sum(len(s.prompt_token_ids) for s in running_states) / len(running_states)
            avg_output_len = sum(len(s.generated_token_ids) for s in running_states) / len(running_states)

        # KV cache state
        free_blocks = self.kv_cache.num_free_blocks()
        total_blocks = self.config.num_gpu_blocks

        # GPU memory
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
            self._peak_allocated = max(self._peak_allocated, allocated)
            self._peak_reserved = max(self._peak_reserved, reserved)
            peak_usage = allocated / max(1, reserved) if reserved > 0 else 0.0
        else:
            peak_usage = 0.0

        # Latency percentiles
        ttft_p50 = self._percentile(self.system_metrics.ttft_samples, 50)
        ttft_p95 = self._percentile(self.system_metrics.ttft_samples, 95)
        tpot_p50 = self._percentile(self.system_metrics.tpot_samples, 50)
        tpot_p95 = self._percentile(self.system_metrics.tpot_samples, 95)

        # Throughput (tokens/sec over last sample interval)
        # This is approximate; real implementation would track tokens per interval
        recent_completed = [r for r in self._completed_requests
                           if r.end_time and r.end_time > now - self.sample_interval * 2]
        recent_tokens = sum(r.output_len for r in recent_completed)
        throughput = recent_tokens / max(0.1, self.sample_interval * 2)

        # Speculation acceptance rate
        spec_acceptance = 0.0
        if self.system_metrics.spec_draft_tokens > 0:
            spec_acceptance = self.system_metrics.spec_accepted_tokens / self.system_metrics.spec_draft_tokens

        snapshot = TelemetrySnapshot(
            num_waiting=num_waiting,
            num_running=num_running,
            num_prefilling=num_prefilling,
            num_swapped=num_swapped,
            avg_prompt_len=avg_prompt_len,
            avg_output_len=avg_output_len,
            arrival_rate=self._estimate_arrival_rate(),
            current_ttft_ms=ttft_p50,
            current_tpot_ms=tpot_p50,
            current_throughput=throughput,
            free_gpu_blocks=free_blocks,
            total_gpu_blocks=total_blocks,
            peak_memory_usage=peak_usage,
            spec_acceptance_rate=spec_acceptance,
            controller_overhead_ms=0.0,  # Filled by controller
            monitor_overhead_ms=0.0,  # Filled by caller
            switch_cost_ms=0.0,
        )

        # Notify callbacks
        for cb in self._telemetry_callbacks:
            try:
                cb(snapshot)
            except Exception:
                pass  # Don't let callback errors break telemetry

        return snapshot

    def _estimate_arrival_rate(self) -> float:
        """Estimate request arrival rate from completed requests."""
        now = time.time()
        recent = [r for r in self._completed_requests if r.end_time and r.end_time > now - 10.0]
        if len(recent) < 2:
            return 0.0
        time_span = recent[-1].end_time - recent[0].end_time
        if time_span <= 0:
            return 0.0
        return len(recent) / time_span

    def _percentile(self, data: list[float], p: float) -> float:
        """Compute percentile of data."""
        if not data:
            return 0.0
        sorted_data = sorted(data)
        idx = int(len(sorted_data) * p / 100)
        idx = min(idx, len(sorted_data) - 1)
        return sorted_data[idx]

    def get_system_metrics(self) -> SystemMetrics:
        """Get aggregated system metrics."""
        return self.system_metrics

    def get_recent_requests(self, n: int = 100) -> list[RequestMetrics]:
        """Get last N completed requests."""
        return list(self._completed_requests)[-n:]

    def get_latency_percentiles(self) -> dict[str, float]:
        """Get latency percentiles."""
        return {
            "ttft_p50": self._percentile(self.system_metrics.ttft_samples, 50),
            "ttft_p95": self._percentile(self.system_metrics.ttft_samples, 95),
            "ttft_p99": self._percentile(self.system_metrics.ttft_samples, 99),
            "tpot_p50": self._percentile(self.system_metrics.tpot_samples, 50),
            "tpot_p95": self._percentile(self.system_metrics.tpot_samples, 95),
            "tpot_p99": self._percentile(self.system_metrics.tpot_samples, 99),
            "e2e_p50": self._percentile(self.system_metrics.e2e_latency_samples, 50),
            "e2e_p95": self._percentile(self.system_metrics.e2e_latency_samples, 95),
            "e2e_p99": self._percentile(self.system_metrics.e2e_latency_samples, 99),
        }

    def get_throughput_stats(self) -> dict[str, float]:
        """Get throughput statistics."""
        return {
            "total_tokens": self.system_metrics.total_tokens_generated,
            "total_requests": self.system_metrics.total_requests_completed,
            "failed_requests": self.system_metrics.total_requests_failed,
            "spec_acceptance_rate": (
                self.system_metrics.spec_accepted_tokens / self.system_metrics.spec_draft_tokens
                if self.system_metrics.spec_draft_tokens > 0 else 0.0
            ),
        }

    def get_controller_stats(self) -> dict[str, float]:
        """Get controller statistics."""
        return {
            "decisions": self.system_metrics.controller_decisions,
            "switches": self.system_metrics.controller_switches,
            "total_overhead_ms": self.system_metrics.controller_total_overhead_ms,
            "avg_overhead_ms": (
                self.system_metrics.controller_total_overhead_ms / max(1, self.system_metrics.controller_decisions)
            ),
        }

    def get_memory_stats(self) -> dict[str, int]:
        """Get GPU memory statistics."""
        return {
            "peak_allocated_bytes": self._peak_allocated,
            "peak_reserved_bytes": self._peak_reserved,
            "current_allocated_bytes": torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
            "current_reserved_bytes": torch.cuda.memory_reserved() if torch.cuda.is_available() else 0,
        }

    def reset(self) -> None:
        """Reset all metrics."""
        self._active_requests.clear()
        self._completed_requests.clear()
        self.system_metrics = SystemMetrics()
        self._peak_allocated = 0
        self._peak_reserved = 0
        self._last_sample_time = time.time()