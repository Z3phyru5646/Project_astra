"""
ASTRA Adaptive Inference Engine — Main integration.

Wraps the base LLMEngine with:
1. Unified Cost-Aware Multi-Objective Controller (novel feature #1)
2. Lightweight Digital Twin Predictor (novel feature #3)
3. Comprehensive Telemetry Collection

This is the main entry point for the adaptive inference runtime.
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from ..core.config import EngineConfig
    from ..core.request import Request, RequestState, SamplingParams
    from ..runtime.engine import LLMEngine
    from ..runtime.scheduler import Scheduler
    from ..cache.kv_cache import KVCacheManager
    from .controller import (
        UnifiedCostAwareController,
        ControllerDecision,
        StrategyConfig,
        OptimizationObjective,
        ObjectiveWeights,
    )
    from .digital_twin import DigitalTwinPredictor, WorkloadForecast
    from .telemetry import TelemetryCollector, TelemetrySnapshot, SystemMetrics, RequestMetrics


@dataclass(slots=True)
class ASTRAConfig:
    """Configuration for ASTRA adaptive engine."""
    # Base engine config
    engine_config: "EngineConfig"

    # Adaptive controller
    enable_adaptive: bool = True
    objective: OptimizationObjective = OptimizationObjective.BALANCED
    decision_interval: int = 10  # engine steps between controller decisions

    # Digital twin
    enable_proactive: bool = True
    forecast_horizons: list[float] = None  # e.g., [1.0, 5.0, 30.0]

    # Telemetry
    telemetry_interval: float = 1.0  # seconds
    enable_telemetry: bool = True

    # Speculative decoding (if available)
    enable_speculation: bool = False
    draft_model_path: str | None = None
    spec_K: int = 4

    def __post_init__(self):
        if self.forecast_horizons is None:
            self.forecast_horizons = [1.0, 5.0, 30.0]


class ASTRAEngine:
    """
    ASTRA Adaptive Inference Engine.

    Integrates:
    - Base LLMEngine (continuous batching, paged KV cache, etc.)
    - Unified Cost-Aware Controller (jointly optimizes batching, KV, speculation, prefill)
    - Digital Twin Predictor (proactive workload forecasting with uncertainty)
    - Telemetry Collector (comprehensive metrics for monitoring and analysis)
    """

    def __init__(self, config: ASTRAConfig):
        self.config = config
        self.engine_config = config.engine_config

        # Import here to avoid circular imports
        from ..runtime.engine import LLMEngine
        from ..runtime.scheduler import Scheduler
        from ..cache.kv_cache import KVCacheManager

        # Create base engine
        self.engine = LLMEngine(config.engine_config)
        self.scheduler: Scheduler = self.engine.scheduler
        self.kv_cache: KVCacheManager = self.engine.kv_cache

        # Adaptive components
        self.controller: UnifiedCostAwareController | None = None
        self.digital_twin: DigitalTwinPredictor | None = None
        self.telemetry: TelemetryCollector | None = None

        # State
        self._running = False
        self._step_count = 0
        self._last_telemetry_time = time.time()
        self._last_proactive_check = 0
        self._proactive_check_interval = 5  # steps

        # Initialize adaptive components
        if config.enable_adaptive:
            self._init_controller()

        if config.enable_proactive:
            self._init_digital_twin()

        if config.enable_telemetry:
            self._init_telemetry()

        # Connect telemetry to controller and digital twin
        if self.telemetry and self.controller:
            self.telemetry.register_callback(self._on_telemetry_snapshot)
        if self.telemetry and self.digital_twin:
            self.telemetry.register_callback(self.digital_twin.update)

    def _init_controller(self) -> None:
        """Initialize the unified cost-aware controller."""
        from .controller import UnifiedCostAwareController, OptimizationObjective

        self.controller = UnifiedCostAwareController(
            config=self.engine_config,
            scheduler=self.scheduler,
            kv_cache=self.kv_cache,
            objective=self.config.objective,
            decision_interval=self.config.decision_interval,
        )

    def _init_digital_twin(self) -> None:
        """Initialize the digital twin predictor."""
        from .digital_twin import DigitalTwinPredictor

        self.digital_twin = DigitalTwinPredictor(self.engine_config)

    def _init_telemetry(self) -> None:
        """Initialize telemetry collector."""
        from .telemetry import TelemetryCollector

        self.telemetry = TelemetryCollector(
            config=self.engine_config,
            scheduler=self.scheduler,
            kv_cache=self.kv_cache,
            sample_interval=self.config.telemetry_interval,
        )

    def _on_telemetry_snapshot(self, snapshot: TelemetrySnapshot) -> None:
        """Handle telemetry snapshot for controller."""
        if self.controller:
            self.controller.collect_telemetry()

    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int = 128,
        priorities: list[int] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> list[str]:
        """Batch generation with adaptive control."""
        # Track requests in telemetry
        if self.telemetry:
            for prompt in prompts:
                req_id = f"req_{self._step_count}_{id(prompt)}"
                self.telemetry.on_request_start(req_id, self.engine._tokenize(prompt))

        outputs = self.engine.generate(
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            priorities=priorities,
            temperature=temperature,
            top_p=top_p,
        )

        # Track completion
        if self.telemetry:
            for i, prompt in enumerate(prompts):
                req_id = f"req_{self._step_count}_{id(prompt)}"
                self.telemetry.on_request_finish(req_id)

        return outputs

    def step(self) -> dict[str, list[str]]:
        """
        Single step with adaptive control.
        This is the main loop entry point for async/streaming use.
        """
        self._step_count += 1

        # Run base engine step
        new_tokens = self.engine.step()

        # Track tokens in telemetry
        if self.telemetry:
            for rid, tokens in new_tokens.items():
                for token_text in tokens:
                    self.telemetry.on_token_generated(rid)
                    if token_text and not token_text.startswith(" "):
                        # First token approximation
                        self.telemetry.on_first_token(rid)

        # Periodic adaptive control
        if self.controller and self._step_count % self.config.decision_interval == 0:
            decision = self.controller.maybe_decide()
            if decision:
                self._apply_controller_decision(decision)
                if self.telemetry:
                    self.telemetry.on_controller_decision(decision.should_switch, decision.estimated_cost)

        # Periodic proactive check
        if (self.digital_twin and self.controller and
            self._step_count % self._proactive_check_interval == 0):
            self._check_proactive()

        # Periodic telemetry sampling
        if self.telemetry:
            self.telemetry.maybe_sample()

        return new_tokens

    def _apply_controller_decision(self, decision: ControllerDecision) -> None:
        """Apply controller decision to engine."""
        changes = self.controller.apply_decision(decision)

        if changes.get("changed"):
            # Log the change
            print(f"[ASTRA] Strategy switch: {changes['changes']}")
            print(f"[ASTRA] Reasoning: {decision.reasoning}")

            # Some changes require engine restart or reconfiguration
            # For now, we track what would need to change
            self._pending_strategy_changes = changes["changes"]

    def _check_proactive(self) -> None:
        """Check for proactive recommendations from digital twin."""
        if not self.digital_twin or not self.controller:
            return

        current_strategy = self.controller.current_strategy
        action, forecast = self.digital_twin.get_proactive_recommendation(current_strategy)

        if action and forecast:
            print(f"[ASTRA] Proactive recommendation: {action}")
            print(f"[ASTRA] Forecast (horizon={forecast.horizon_s}s): "
                  f"TTFT={forecast.predicted_ttft_ms:.1f}ms, "
                  f"Memory={forecast.predicted_memory_usage:.1%}, "
                  f"Confidence={forecast.uncertainty.confidence():.1%}")

            # Record forecast for accuracy tracking
            self.digital_twin.record_forecast(forecast)

            # Could automatically trigger controller re-evaluation here
            # For now, just log

    # Async/streaming interface (delegates to base engine)
    def add_request(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        priority: int = 0,
        request_id: str | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> str:
        """Add request for streaming generation."""
        rid = self.engine.add_request(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            priority=priority,
            request_id=request_id,
            temperature=temperature,
            top_p=top_p,
        )

        if self.telemetry:
            self.telemetry.on_request_start(rid, self.engine._tokenize(prompt))

        return rid

    def has_unfinished_requests(self) -> bool:
        return self.engine.has_unfinished_requests()

    def is_finished(self, request_id: str) -> bool:
        return self.engine.is_finished(request_id)

    def get_finish_reason(self, request_id: str) -> str | None:
        return self.engine.get_finish_reason(request_id)

    def cleanup_request(self, request_id: str) -> None:
        self.engine.cleanup_request(request_id)
        if self.telemetry:
            self.telemetry.on_request_finish(request_id)

    def cancel_request(self, request_id: str) -> bool:
        result = self.engine.cancel_request(request_id)
        if result and self.telemetry:
            self.telemetry.on_request_fail(request_id)
        return result

    # Status and monitoring
    def get_status(self) -> dict[str, Any]:
        """Get comprehensive engine status."""
        status = {
            "engine": {
                "model": self.engine_config.model_name,
                "device": self.engine_config.device,
                "dtype": self.engine_config.dtype,
                "max_batch_size": self.engine_config.max_batch_size,
                "max_model_len": self.engine_config.max_model_len,
                "dry_run": self.engine_config.dry_run,
            },
            "scheduler": {
                "waiting": self.scheduler.num_waiting(),
                "running": self.scheduler.num_running(),
                "prefilling": self.scheduler.num_prefilling(),
                "swapped": self.scheduler.num_swapped(),
            },
            "kv_cache": {
                "free_blocks": self.kv_cache.num_free_blocks(),
                "total_blocks": self.engine_config.num_gpu_blocks,
                "block_size": self.engine_config.block_size,
            },
            "step_count": self._step_count,
        }

        if self.controller:
            status["controller"] = self.controller.get_status()

        if self.digital_twin:
            status["digital_twin"] = {
                "forecast_accuracy": self.digital_twin.get_forecast_accuracy(),
            }

        if self.telemetry:
            status["telemetry"] = {
                "latency_percentiles": self.telemetry.get_latency_percentiles(),
                "throughput": self.telemetry.get_throughput_stats(),
                "controller": self.telemetry.get_controller_stats(),
                "memory": self.telemetry.get_memory_stats(),
            }

        return status

    def set_objective(self, objective: OptimizationObjective) -> None:
        """Change optimization objective at runtime."""
        if self.controller:
            self.controller.objective = objective
            self.controller.weights = ObjectiveWeights.for_objective(objective)
            self.config.objective = objective
            print(f"[ASTRA] Objective changed to: {objective.value}")

    def enable_adaptive(self, enable: bool) -> None:
        """Enable/disable adaptive control."""
        self.config.enable_adaptive = enable
        print(f"[ASTRA] Adaptive control: {'enabled' if enable else 'disabled'}")

    def enable_proactive(self, enable: bool) -> None:
        """Enable/disable proactive forecasting."""
        self.config.enable_proactive = enable
        print(f"[ASTRA] Proactive forecasting: {'enabled' if enable else 'disabled'}")

    def reset_metrics(self) -> None:
        """Reset all metrics."""
        if self.telemetry:
            self.telemetry.reset()
        self._step_count = 0


# Convenience function for quick setup
def create_astra_engine(
    model_name: str,
    device: str = "cuda:0",
    dtype: str = "float16",
    max_batch_size: int = 8,
    max_model_len: int = 2048,
    num_gpu_blocks: int = 200,
    block_size: int = 256,
    dry_run: bool = False,
    objective: OptimizationObjective = OptimizationObjective.BALANCED,
    enable_adaptive: bool = True,
    enable_proactive: bool = True,
    chunk_prefill_size: int = 0,
    use_cuda_graph: bool = False,
    quant_mode: str = "",
) -> ASTRAEngine:
    """Create ASTRA engine with common configuration."""
    from ..core.config import EngineConfig
    from .controller import OptimizationObjective

    engine_config = EngineConfig(
        model_name=model_name,
        device=device,
        dtype=dtype,
        max_batch_size=max_batch_size,
        max_model_len=max_model_len,
        num_gpu_blocks=num_gpu_blocks,
        block_size=block_size,
        dry_run=dry_run,
        chunk_prefill_size=chunk_prefill_size,
        use_cuda_graph=use_cuda_graph,
        quant_mode=quant_mode,
    )

    astra_config = ASTRAConfig(
        engine_config=engine_config,
        enable_adaptive=enable_adaptive,
        objective=objective,
        enable_proactive=enable_proactive,
    )

    return ASTRAEngine(astra_config)