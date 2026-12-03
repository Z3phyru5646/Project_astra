"""Proactive KV-cache pressure and workload-shift predictor (ASTRA Novel Feature 2)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .telemetry import StepTelemetry


@dataclass(slots=True)
class WorkloadForecast:
    """Short-horizon forecast of KV-cache pressure and workload shape."""

    horizon_steps: int
    predicted_blocks_used: float
    predicted_utilization: float
    pressure_level: str  # "normal" | "elevated" | "critical"
    avg_waiting_prompt_len: float
    recommended_admission_cap: int
    proactive_chunk_trigger: bool


class WorkloadPredictor:
    """
    Forecasts upcoming KV-cache pressure before VRAM exhaustion occurs.

    Combines active decode block-growth velocity with queued prefill prompt lengths
    so the scheduler can throttle admission or enable chunked prefill proactively.
    """

    def __init__(self, horizon_steps: int = 12, elevated_thresh: float = 0.75, critical_thresh: float = 0.88) -> None:
        self.horizon_steps = horizon_steps
        self.elevated_thresh = elevated_thresh
        self.critical_thresh = critical_thresh
        self._prev_blocks_used: int = 0
        self._ewma_block_velocity: float = 0.0
        self._ewma_prompt_len: float = 128.0

    def forecast(
        self,
        telemetry: StepTelemetry,
        waiting_prompt_lens: list[int],
        block_size: int,
        max_batch_size: int,
    ) -> WorkloadForecast:
        delta_blocks = max(0, telemetry.kv_blocks_used - self._prev_blocks_used)
        self._prev_blocks_used = telemetry.kv_blocks_used
        self._ewma_block_velocity = 0.7 * self._ewma_block_velocity + 0.3 * float(delta_blocks)

        if waiting_prompt_lens:
            mean_prompt = sum(waiting_prompt_lens) / len(waiting_prompt_lens)
            self._ewma_prompt_len = 0.7 * self._ewma_prompt_len + 0.3 * mean_prompt
        else:
            mean_prompt = self._ewma_prompt_len

        queued_blocks = sum(math.ceil(max(1, plen) / max(1, block_size)) for plen in waiting_prompt_lens[:max_batch_size])
        decode_growth_blocks = (telemetry.running_count * self.horizon_steps) / max(1, block_size)
        predicted_blocks = min(
            float(telemetry.kv_blocks_total),
            telemetry.kv_blocks_used + 0.5 * self._ewma_block_velocity * self.horizon_steps + queued_blocks + decode_growth_blocks,
        )
        total = max(1, telemetry.kv_blocks_total)
        pred_util = predicted_blocks / total

        if pred_util >= self.critical_thresh:
            pressure = "critical"
            admission_cap = max(1, max_batch_size // 4)
            proactive_chunk = True
        elif pred_util >= self.elevated_thresh:
            pressure = "elevated"
            admission_cap = max(2, max_batch_size // 2)
            proactive_chunk = mean_prompt >= max(256.0, block_size * 0.75)
        else:
            pressure = "normal"
            admission_cap = max_batch_size
            proactive_chunk = mean_prompt >= 512.0

        return WorkloadForecast(
            horizon_steps=self.horizon_steps,
            predicted_blocks_used=round(predicted_blocks, 2),
            predicted_utilization=round(pred_util, 4),
            pressure_level=pressure,
            avg_waiting_prompt_len=round(mean_prompt, 1),
            recommended_admission_cap=admission_cap,
            proactive_chunk_trigger=proactive_chunk,
        )
