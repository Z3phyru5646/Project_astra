"""
Cost-Aware Unified Adaptive Controller & Lightweight Digital Twin (ASTRA Novel Feature 1).

Coordinates batch admission cap, chunked prefill size, and speculative draft length K
using an online calibrated digital twin and an explicit switching-cost gate
(`gain > monitor_cost + switch_cost + uncertainty_penalty`).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Literal

from .predictor import WorkloadForecast, WorkloadPredictor
from .telemetry import StepTelemetry

ObjectiveMode = Literal["balanced_slo", "min_latency", "max_throughput", "memory_safe"]


@dataclass(frozen=True, slots=True)
class RuntimePolicy:
    """Coordinated execution policy across batching, prefill chunking, and speculation."""

    max_active_batch: int
    chunk_prefill_size: int  # 0 = disabled
    spec_draft_k: int        # 0 = disabled
    name: str = "custom"


@dataclass(slots=True)
class TwinPrediction:
    """Digital twin prediction for a candidate RuntimePolicy."""

    pred_tpot_ms: float
    pred_ttft_ms: float
    pred_throughput_tps: float
    pred_vram_headroom_mb: float
    uncertainty_ms: float
    utility_score: float


@dataclass(slots=True)
class SwitchDecision:
    """Audit record of every switching-cost gate evaluation (ADAPTED or HELD)."""

    step_id: int
    timestamp: float
    action: Literal["ADAPTED", "HELD"]
    from_policy: str
    to_policy: str
    utility_gain: float
    total_cost: float
    reason: str


class DigitalTwinCostModel:
    """
    Lightweight online-calibrated performance and memory model.

    Learns per-step decode base latency, per-request batch slope, and per-token
    prefill cost from live telemetry, while tracking prediction residual (uncertainty).
    """

    def __init__(self, vram_safety_margin_mb: float = 512.0) -> None:
        self.base_decode_ms: float = 6.0
        self.per_req_ms: float = 1.8
        self.per_prefill_tok_ms: float = 0.08
        self.uncertainty_ms: float = 1.5
        self.vram_safety_margin_mb: float = vram_safety_margin_mb

    def update(self, snap: StepTelemetry) -> None:
        if snap.step_duration_ms <= 0:
            return
        alpha = 0.2
        if snap.decode_tokens > 0 and snap.prefill_tokens == 0:
            pred = self.base_decode_ms + self.per_req_ms * max(1, snap.running_count)
            err = abs(snap.step_duration_ms - pred)
            self.uncertainty_ms = (1 - alpha) * self.uncertainty_ms + alpha * err
            # Online gradient-like calibration step
            if snap.running_count <= 1:
                self.base_decode_ms = (1 - alpha) * self.base_decode_ms + alpha * snap.step_duration_ms
            else:
                inferred_per_req = max(0.2, (snap.step_duration_ms - self.base_decode_ms) / snap.running_count)
                self.per_req_ms = (1 - alpha) * self.per_req_ms + alpha * inferred_per_req
        elif snap.prefill_tokens > 0:
            per_tok = snap.step_duration_ms / max(1, snap.prefill_tokens)
            self.per_prefill_tok_ms = (1 - alpha) * self.per_prefill_tok_ms + alpha * per_tok

    def predict(
        self,
        policy: RuntimePolicy,
        snap: StepTelemetry,
        forecast: WorkloadForecast,
        objective: ObjectiveMode,
        block_mb: float = 4.0,
    ) -> TwinPrediction:
        eff_batch = max(1, min(policy.max_active_batch, max(1, snap.running_count + snap.waiting_count)))
        # Speculative decoding reduces effective decode steps when K > 0, at extra verify cost
        spec_speedup = 1.0 + (0.12 * policy.spec_draft_k if policy.spec_draft_k > 0 else 0.0)
        pred_step_ms = (self.base_decode_ms + self.per_req_ms * eff_batch) / spec_speedup
        pred_tpot_ms = pred_step_ms / max(1, eff_batch) if eff_batch > 1 else pred_step_ms

        chunk = policy.chunk_prefill_size if policy.chunk_prefill_size > 0 else forecast.avg_waiting_prompt_len
        pred_ttft_ms = chunk * self.per_prefill_tok_ms + pred_step_ms
        pred_tps = (eff_batch * 1000.0) / max(0.5, pred_step_ms)

        extra_spec_blocks = policy.spec_draft_k * 0.25 if policy.spec_draft_k > 0 else 0.0
        est_free_blocks = max(0.0, snap.kv_blocks_total - forecast.predicted_blocks_used - extra_spec_blocks)
        pred_headroom_mb = max(snap.vram_free_mb, est_free_blocks * block_mb) if snap.vram_free_mb > 0 else est_free_blocks * block_mb

        # Objective-aware utility function (higher is better, scaled in ms-equivalent units)
        pressure_pen = 25.0 if forecast.pressure_level == "critical" and eff_batch > 2 else 0.0
        if objective == "min_latency":
            utility = 120.0 - (1.8 * pred_tpot_ms + 0.25 * pred_ttft_ms) + 0.1 * pred_tps - pressure_pen
        elif objective == "max_throughput":
            utility = 0.6 * pred_tps - 0.5 * pred_tpot_ms - pressure_pen
        elif objective == "memory_safe":
            mem_bonus = min(40.0, est_free_blocks * 0.4)
            chunk_bonus = 10.0 if 0 < policy.chunk_prefill_size <= 256 else 0.0
            utility = 80.0 + mem_bonus + chunk_bonus - 1.2 * pred_tpot_ms - 2.0 * pressure_pen
        else:  # balanced_slo
            utility = 100.0 + 0.35 * pred_tps - 1.1 * pred_tpot_ms - 0.12 * pred_ttft_ms - pressure_pen

        return TwinPrediction(
            pred_tpot_ms=round(pred_tpot_ms, 2),
            pred_ttft_ms=round(pred_ttft_ms, 2),
            pred_throughput_tps=round(pred_tps, 2),
            pred_vram_headroom_mb=round(pred_headroom_mb, 1),
            uncertainty_ms=round(self.uncertainty_ms, 2),
            utility_score=round(utility, 2),
        )


class UnifiedAdaptiveController:
    """
    Coordinates batch admission, chunked prefill, and speculative K using
    WorkloadPredictor + DigitalTwinCostModel + Switching-Cost Gate.
    """

    def __init__(
        self,
        max_batch_size: int = 8,
        initial_chunk_size: int = 0,
        objective: ObjectiveMode = "balanced_slo",
        enabled: bool = True,
        cooldown_steps: int = 4,
    ) -> None:
        self.max_batch_size = max_batch_size
        self.objective: ObjectiveMode = objective
        self.enabled = enabled
        self.cooldown_steps = cooldown_steps
        self._steps_since_switch = cooldown_steps

        self.predictor = WorkloadPredictor()
        self.twin = DigitalTwinCostModel()
        self.current_policy = RuntimePolicy(
            max_active_batch=max_batch_size,
            chunk_prefill_size=initial_chunk_size,
            spec_draft_k=0,
            name="baseline",
        )
        self.last_forecast: WorkloadForecast | None = None
        self.last_prediction: TwinPrediction | None = None
        self.decision_log: deque[SwitchDecision] = deque(maxlen=50)
        self.total_switches: int = 0
        self.total_held: int = 0

    def _candidate_policies(self, forecast: WorkloadForecast) -> list[RuntimePolicy]:
        cap = min(self.max_batch_size, forecast.recommended_admission_cap)
        return [
            RuntimePolicy(max_active_batch=self.max_batch_size, chunk_prefill_size=0, spec_draft_k=0, name="full_batch"),
            RuntimePolicy(max_active_batch=max(1, min(2, cap)), chunk_prefill_size=128, spec_draft_k=4, name="low_latency_spec"),
            RuntimePolicy(max_active_batch=max(2, min(4, cap)), chunk_prefill_size=256, spec_draft_k=2, name="balanced_chunked"),
            RuntimePolicy(max_active_batch=max(1, cap), chunk_prefill_size=128, spec_draft_k=0, name="memory_guard"),
        ]

    def _switch_cost_ms(self, cur: RuntimePolicy, cand: RuntimePolicy) -> float:
        if cur == cand:
            return 0.0
        cost = 2.0  # base policy transition overhead
        if (cur.chunk_prefill_size == 0) != (cand.chunk_prefill_size == 0):
            cost += 3.5  # switching prefill mode / CUDA graph eligibility
        if cur.spec_draft_k != cand.spec_draft_k:
            cost += 2.5
        return cost

    def observe_and_plan(
        self,
        snap: StepTelemetry,
        waiting_prompt_lens: list[int],
        block_size: int,
    ) -> tuple[RuntimePolicy, float]:
        """Observe step telemetry, update digital twin, and run switching-cost gate."""
        t0 = time.perf_counter_ns()

        self.twin.update(snap)
        forecast = self.predictor.forecast(snap, waiting_prompt_lens, block_size, self.max_batch_size)
        self.last_forecast = forecast

        cur_pred = self.twin.predict(self.current_policy, snap, forecast, self.objective)
        self.last_prediction = cur_pred

        if not self.enabled:
            overhead_ms = (time.perf_counter_ns() - t0) / 1e6
            return self.current_policy, overhead_ms

        self._steps_since_switch += 1
        candidates = self._candidate_policies(forecast)
        best_cand = self.current_policy
        best_pred = cur_pred
        for cand in candidates:
            pred = self.twin.predict(cand, snap, forecast, self.objective)
            if pred.utility_score > best_pred.utility_score:
                best_cand = cand
                best_pred = pred

        if best_cand != self.current_policy:
            gain = best_pred.utility_score - cur_pred.utility_score
            switch_cost = self._switch_cost_ms(self.current_policy, best_cand)
            total_cost = snap.controller_overhead_ms + switch_cost + 0.5 * best_pred.uncertainty_ms

            if self._steps_since_switch < self.cooldown_steps:
                self.total_held += 1
                self.decision_log.append(
                    SwitchDecision(
                        step_id=snap.step_id,
                        timestamp=snap.timestamp,
                        action="HELD",
                        from_policy=self.current_policy.name,
                        to_policy=best_cand.name,
                        utility_gain=round(gain, 2),
                        total_cost=round(total_cost, 2),
                        reason=f"Cooldown active ({self._steps_since_switch}/{self.cooldown_steps})",
                    )
                )
            elif gain <= total_cost:
                self.total_held += 1
                self.decision_log.append(
                    SwitchDecision(
                        step_id=snap.step_id,
                        timestamp=snap.timestamp,
                        action="HELD",
                        from_policy=self.current_policy.name,
                        to_policy=best_cand.name,
                        utility_gain=round(gain, 2),
                        total_cost=round(total_cost, 2),
                        reason=f"Gain ({gain:.2f}) <= Overhead+SwitchCost ({total_cost:.2f})",
                    )
                )
            else:
                prev_name = self.current_policy.name
                self.current_policy = best_cand
                self.last_prediction = best_pred
                self._steps_since_switch = 0
                self.total_switches += 1
                self.decision_log.append(
                    SwitchDecision(
                        step_id=snap.step_id,
                        timestamp=snap.timestamp,
                        action="ADAPTED",
                        from_policy=prev_name,
                        to_policy=best_cand.name,
                        utility_gain=round(gain, 2),
                        total_cost=round(total_cost, 2),
                        reason=f"Gain ({gain:.2f}) > Cost ({total_cost:.2f}) [{self.objective}]",
                    )
                )

        overhead_ms = (time.perf_counter_ns() - t0) / 1e6
        return self.current_policy, overhead_ms

    def status_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "objective": self.objective,
            "current_policy": asdict(self.current_policy),
            "forecast": asdict(self.last_forecast) if self.last_forecast else None,
            "twin_prediction": asdict(self.last_prediction) if self.last_prediction else None,
            "total_switches": self.total_switches,
            "total_held": self.total_held,
            "decision_log": [asdict(d) for d in list(self.decision_log)[-12:]],
        }
