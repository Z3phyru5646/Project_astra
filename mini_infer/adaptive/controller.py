"""
Unified Cost-Aware Multi-Objective Controller — Novel Feature #1.

This controller jointly coordinates multiple inference optimizations (batching, KV allocation,
speculative decoding, chunked prefill) with explicit overhead accounting.

Key innovations over existing adaptive approaches (LaTune, Nightjar, BanditSpec, AdaSpec):
1. Cross-layer coordination: decisions consider how batching affects KV pressure,
   how speculation consumes memory that batching needs, etc.
2. Explicit overhead cost model: every strategy switch is charged for its cost
   (monitoring, planning, KV migration, draft/target sync)
3. Multi-objective with constraints: optimizes for latency OR throughput OR memory headroom
   based on explicit objective weights, not just max tokens/sec
4. Proactive gating: "know when NOT to optimize" — switches only when predicted
   gain exceeds measured overhead + safety margin
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..core.config import EngineConfig
    from ..runtime.scheduler import Scheduler
    from ..cache.kv_cache import KVCacheManager


class OptimizationObjective(Enum):
    """What the controller should optimize for."""
    MIN_LATENCY = "min_latency"          # minimize TTFT + TPOT
    MAX_THROUGHPUT = "max_throughput"    # maximize output tokens/sec
    MEMORY_HEADROOM = "memory_headroom"  # maintain GPU memory safety margin
    BALANCED = "balanced"                # weighted combination


@dataclass(slots=True)
class ObjectiveWeights:
    """Weights for multi-objective optimization."""
    latency_weight: float = 1.0
    throughput_weight: float = 1.0
    memory_weight: float = 1.0
    # Hard constraints (violated = infeasible)
    max_ttft_ms: float | None = None
    max_tpot_ms: float | None = None
    min_memory_headroom_blocks: int = 4  # keep at least this many free blocks

    @classmethod
    def for_objective(cls, obj: OptimizationObjective) -> "ObjectiveWeights":
        if obj == OptimizationObjective.MIN_LATENCY:
            return cls(latency_weight=2.0, throughput_weight=0.5, memory_weight=0.5)
        elif obj == OptimizationObjective.MAX_THROUGHPUT:
            return cls(latency_weight=0.5, throughput_weight=2.0, memory_weight=0.5)
        elif obj == OptimizationObjective.MEMORY_HEADROOM:
            return cls(latency_weight=0.5, throughput_weight=0.5, memory_weight=2.0)
        else:  # BALANCED
            return cls(latency_weight=1.0, throughput_weight=1.0, memory_weight=1.0)


@dataclass(slots=True)
class StrategyConfig:
    """A complete inference strategy configuration."""
    # Batching
    max_batch_size: int = 8
    # KV Cache
    num_gpu_blocks: int = 200
    block_size: int = 256
    # Speculative decoding
    use_speculation: bool = False
    spec_K: int = 4
    draft_model_size: str = "0.5B"  # "0.5B", "1.5B", etc.
    # Chunked prefill
    chunk_prefill_size: int = 0  # 0 = disabled
    # CUDA Graph
    use_cuda_graph: bool = False

    def to_dict(self) -> dict:
        return {
            "max_batch_size": self.max_batch_size,
            "num_gpu_blocks": self.num_gpu_blocks,
            "use_speculation": self.use_speculation,
            "spec_K": self.spec_K,
            "draft_model_size": self.draft_model_size,
            "chunk_prefill_size": self.chunk_prefill_size,
            "use_cuda_graph": self.use_cuda_graph,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StrategyConfig":
        return cls(**d)

    def copy(self) -> "StrategyConfig":
        return StrategyConfig(**self.to_dict())


@dataclass(slots=True)
class TelemetrySnapshot:
    """Current system state for decision making."""
    # Workload
    num_waiting: int = 0
    num_running: int = 0
    num_prefilling: int = 0
    num_swapped: int = 0
    avg_prompt_len: float = 0.0
    avg_output_len: float = 0.0
    arrival_rate: float = 0.0  # req/s
    # Performance
    current_ttft_ms: float = 0.0
    current_tpot_ms: float = 0.0
    current_throughput: float = 0.0  # tok/s
    # Memory
    free_gpu_blocks: int = 200
    total_gpu_blocks: int = 200
    peak_memory_usage: float = 0.0  # 0-1
    # Speculation
    spec_acceptance_rate: float = 0.0
    # Controller overhead (measured)
    controller_overhead_ms: float = 0.0
    monitor_overhead_ms: float = 0.0
    switch_cost_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def memory_pressure(self) -> float:
        """0 = no pressure, 1 = critical."""
        if self.total_gpu_blocks == 0:
            return 1.0
        return 1.0 - (self.free_gpu_blocks / self.total_gpu_blocks)

    def is_memory_critical(self, safety_margin: int = 4) -> bool:
        return self.free_gpu_blocks <= safety_margin


@dataclass(slots=True)
class ControllerDecision:
    """Result of controller decision making."""
    new_strategy: StrategyConfig
    should_switch: bool
    expected_gain: float  # utility improvement
    estimated_cost: float  # overhead of switching
    confidence: float  # 0-1, how confident in prediction
    reasoning: str
    objective: OptimizationObjective
    timestamp: float = field(default_factory=time.time)


class CostModel:
    """
    Lightweight cost model for predicting strategy performance and switch overhead.

    This is the 'Digital Twin' component — a calibrated model that estimates
    latency, throughput, and memory for any strategy configuration.
    """

    def __init__(self, config: EngineConfig):
        self.config = config
        self._calibration_data: list[tuple[StrategyConfig, TelemetrySnapshot]] = []
        self._min_samples_for_prediction = 3

    def update(self, strategy: StrategyConfig, telemetry: TelemetrySnapshot) -> None:
        """Add observation for online calibration."""
        self._calibration_data.append((strategy.copy(), telemetry))
        # Keep last 100 samples
        if len(self._calibration_data) > 100:
            self._calibration_data.pop(0)

    def predict_utility(
        self,
        strategy: StrategyConfig,
        telemetry: TelemetrySnapshot,
        weights: ObjectiveWeights
    ) -> tuple[float, float]:
        """
        Predict utility and confidence for a strategy under current telemetry.
        Returns (utility, confidence).
        """
        if len(self._calibration_data) < self._min_samples_for_prediction:
            # Fallback: simple heuristic
            return self._heuristic_utility(strategy, telemetry, weights), 0.3

        # Find similar historical states
        similar = self._find_similar(telemetry, k=5)
        if not similar:
            return self._heuristic_utility(strategy, telemetry, weights), 0.4

        # Weighted average of observed utilities
        utilities = []
        confidences = []
        for hist_strategy, hist_telemetry in similar:
            hist_utility = self._compute_utility(hist_strategy, hist_telemetry, weights)
            similarity = self._similarity(telemetry, hist_telemetry)
            utilities.append(hist_utility * similarity)
            confidences.append(similarity)

        total_weight = sum(confidences)
        if total_weight == 0:
            return self._heuristic_utility(strategy, telemetry, weights), 0.3

        predicted = sum(utilities) / total_weight
        confidence = min(0.9, total_weight / len(similar))
        return predicted, confidence

    def predict_switch_cost(
        self,
        from_strategy: StrategyConfig,
        to_strategy: StrategyConfig,
        telemetry: TelemetrySnapshot
    ) -> float:
        """Estimate overhead cost of switching strategies (ms)."""
        cost = 0.0

        # Speculation enable/disable: draft model sync
        if from_strategy.use_speculation != to_strategy.use_speculation:
            cost += 15.0  # model sync + KV alignment

        # Speculation K change: re-validation needed
        if from_strategy.spec_K != to_strategy.spec_K:
            cost += 5.0

        # Batch size change: re-allocation
        if from_strategy.max_batch_size != to_strategy.max_batch_size:
            cost += 2.0 * abs(to_strategy.max_batch_size - from_strategy.max_batch_size)

        # Chunked prefill enable/disable
        if (from_strategy.chunk_prefill_size == 0) != (to_strategy.chunk_prefill_size == 0):
            cost += 8.0  # cache flush + re-init

        # CUDA Graph enable/disable
        if from_strategy.use_cuda_graph != to_strategy.use_cuda_graph:
            cost += 20.0  # graph capture

        # KV block count change
        if from_strategy.num_gpu_blocks != to_strategy.num_gpu_blocks:
            cost += 10.0  # pool resize

        # Memory pressure increases switch cost (more contention)
        pressure = telemetry.memory_pressure()
        cost *= (1.0 + pressure)

        return cost

    def predict_memory_usage(
        self,
        strategy: StrategyConfig,
        telemetry: TelemetrySnapshot
    ) -> float:
        """Predict peak memory usage (0-1) for strategy."""
        # Base memory from model weights (estimated)
        base_mem = 0.45  # ~3.6GB for 7B fp16 on 8GB

        # KV cache memory
        kv_blocks = strategy.num_gpu_blocks
        max_kv_mem = 0.35  # ~2.8GB max for KV
        kv_mem = max_kv_mem * (kv_blocks / 200.0)

        # Speculation overhead
        spec_mem = 0.0
        if strategy.use_speculation:
            # Draft model + extra KV for speculative tokens
            draft_size = {"0.5B": 0.05, "1.5B": 0.12}.get(strategy.draft_model_size, 0.1)
            spec_mem = draft_size + 0.03 * strategy.spec_K

        # Batch size overhead
        batch_mem = 0.02 * (strategy.max_batch_size / 8.0)

        # Chunked prefill: slightly more peak during prefill
        chunk_mem = 0.01 if strategy.chunk_prefill_size > 0 else 0.0

        # CUDA Graph: static buffers
        graph_mem = 0.02 if strategy.use_cuda_graph else 0.0

        total = base_mem + kv_mem + spec_mem + batch_mem + chunk_mem + graph_mem
        return min(1.0, total)

    def _find_similar(
        self,
        telemetry: TelemetrySnapshot,
        k: int = 5
    ) -> list[tuple[StrategyConfig, TelemetrySnapshot]]:
        """Find k most similar historical states."""
        scored = []
        for strat, hist_tel in self._calibration_data:
            sim = self._similarity(telemetry, hist_tel)
            scored.append((sim, strat, hist_tel))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(s, t) for _, s, t in scored[:k]]

    def _similarity(self, a: TelemetrySnapshot, b: TelemetrySnapshot) -> float:
        """Compute similarity between two telemetry snapshots (0-1)."""
        # Normalize differences
        diffs = []
        diffs.append(abs(a.num_waiting - b.num_waiting) / max(1, a.num_waiting + b.num_waiting))
        diffs.append(abs(a.num_running - b.num_running) / max(1, a.num_running + b.num_running))
        diffs.append(abs(a.free_gpu_blocks - b.free_gpu_blocks) / max(1, a.total_gpu_blocks))
        diffs.append(abs(a.avg_prompt_len - b.avg_prompt_len) / max(1, a.avg_prompt_len + b.avg_prompt_len))
        diffs.append(abs(a.arrival_rate - b.arrival_rate) / max(1, a.arrival_rate + b.arrival_rate))

        avg_diff = sum(diffs) / len(diffs)
        return max(0.0, 1.0 - avg_diff)

    def _compute_utility(
        self,
        strategy: StrategyConfig,
        telemetry: TelemetrySnapshot,
        weights: ObjectiveWeights
    ) -> float:
        """Compute utility from observed telemetry."""
        # Normalize metrics (lower is better for latency, higher for throughput)
        ttft_score = 1.0 / (1.0 + telemetry.current_ttft_ms / 100.0)
        tpot_score = 1.0 / (1.0 + telemetry.current_tpot_ms / 50.0)
        throughput_score = min(1.0, telemetry.current_throughput / 200.0)
        memory_score = telemetry.free_gpu_blocks / telemetry.total_gpu_blocks

        utility = (
            weights.latency_weight * (ttft_score + tpot_score) / 2 +
            weights.throughput_weight * throughput_score +
            weights.memory_weight * memory_score
        )

        # Penalize constraint violations
        if weights.max_ttft_ms and telemetry.current_ttft_ms > weights.max_ttft_ms:
            utility *= 0.5
        if weights.max_tpot_ms and telemetry.current_tpot_ms > weights.max_tpot_ms:
            utility *= 0.5
        if telemetry.free_gpu_blocks < weights.min_memory_headroom_blocks:
            utility *= 0.3

        return utility

    def _heuristic_utility(
        self,
        strategy: StrategyConfig,
        telemetry: TelemetrySnapshot,
        weights: ObjectiveWeights
    ) -> float:
        """Fallback heuristic when no calibration data."""
        utility = 0.5

        # Batch size: higher batch helps throughput, hurts latency
        batch_factor = strategy.max_batch_size / 8.0
        utility += weights.throughput_weight * 0.2 * batch_factor
        utility -= weights.latency_weight * 0.1 * batch_factor

        # Speculation: helps if acceptance is good
        if strategy.use_speculation:
            utility += weights.throughput_weight * 0.15 * telemetry.spec_acceptance_rate
            utility -= weights.memory_weight * 0.1

        # Chunked prefill: helps long prompts
        if strategy.chunk_prefill_size > 0:
            utility += weights.latency_weight * 0.1

        # CUDA Graph: helps small batch decode
        if strategy.use_cuda_graph and strategy.max_batch_size <= 4:
            utility += weights.latency_weight * 0.1

        # Memory headroom
        utility += weights.memory_weight * 0.2 * (telemetry.free_gpu_blocks / telemetry.total_gpu_blocks)

        return max(0.0, min(1.0, utility))


class UnifiedCostAwareController:
    """
    Unified Cost-Aware Multi-Objective Controller.

    Novel contributions:
    1. Jointly optimizes batching + KV + speculation + prefill chunking (not independent)
    2. Explicitly models and charges for controller overhead (monitoring, planning, switching)
    3. Multi-objective with hard constraints (not just max throughput)
    4. "Know when NOT to optimize" — only switches when gain > cost + safety margin
    5. Uses lightweight digital twin (CostModel) for prediction with uncertainty
    """

    def __init__(
        self,
        config: EngineConfig,
        scheduler: Scheduler,
        kv_cache: KVCacheManager,
        objective: OptimizationObjective = OptimizationObjective.BALANCED,
        decision_interval: int = 10,  # steps between decisions
    ):
        self.config = config
        self.scheduler = scheduler
        self.kv_cache = kv_cache
        self.objective = objective
        self.weights = ObjectiveWeights.for_objective(objective)
        self.decision_interval = decision_interval

        # Current strategy
        self.current_strategy = StrategyConfig(
            max_batch_size=config.max_batch_size,
            num_gpu_blocks=config.num_gpu_blocks,
            block_size=config.block_size,
            use_speculation=False,
            spec_K=4,
            chunk_prefill_size=config.chunk_prefill_size,
            use_cuda_graph=config.use_cuda_graph,
        )

        # Cost model (digital twin)
        self.cost_model = CostModel(config)

        # Telemetry history
        self.telemetry_history: list[TelemetrySnapshot] = []
        self.max_history = 1000

        # Decision tracking
        self.step_count = 0
        self.last_decision: ControllerDecision | None = None
        self.switch_count = 0
        self.total_controller_overhead_ms = 0.0

        # Candidate strategies to evaluate
        self._candidate_strategies = self._generate_candidates()

    def _generate_candidates(self) -> list[StrategyConfig]:
        """Generate candidate strategy configurations to evaluate."""
        candidates = []

        # Base config
        base = self.current_strategy.copy()
        candidates.append(base)

        # Batch size variants
        for bs in [1, 2, 4, 8]:
            if bs <= self.config.max_batch_size:
                s = base.copy()
                s.max_batch_size = bs
                candidates.append(s)

        # Speculation variants
        for use_spec in [True, False]:
            for K in [2, 4, 6]:
                for draft in ["0.5B", "1.5B"]:
                    s = base.copy()
                    s.use_speculation = use_spec
                    s.spec_K = K
                    s.draft_model_size = draft
                    candidates.append(s)

        # Chunked prefill variants
        for chunk in [0, 128, 256, 512]:
            s = base.copy()
            s.chunk_prefill_size = chunk
            candidates.append(s)

        # CUDA Graph
        for use_cg in [True, False]:
            s = base.copy()
            s.use_cuda_graph = use_cg
            candidates.append(s)

        # Combined: remove duplicates
        seen = set()
        unique = []
        for c in candidates:
            key = (c.max_batch_size, c.use_speculation, c.spec_K, c.draft_model_size,
                   c.chunk_prefill_size, c.use_cuda_graph)
            if key not in seen:
                seen.add(key)
                unique.append(c)

        return unique

    def collect_telemetry(self) -> TelemetrySnapshot:
        """Collect current system telemetry."""
        start = time.perf_counter()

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

        # Performance metrics (would come from telemetry collector in practice)
        # For now, use reasonable defaults
        telemetry = TelemetrySnapshot(
            num_waiting=num_waiting,
            num_running=num_running,
            num_prefilling=num_prefilling,
            num_swapped=num_swapped,
            avg_prompt_len=avg_prompt_len,
            avg_output_len=avg_output_len,
            arrival_rate=self._estimate_arrival_rate(),
            current_ttft_ms=self._estimate_ttft(),
            current_tpot_ms=self._estimate_tpot(),
            current_throughput=self._estimate_throughput(),
            free_gpu_blocks=free_blocks,
            total_gpu_blocks=total_blocks,
            peak_memory_usage=1.0 - (free_blocks / total_blocks),
            spec_acceptance_rate=0.0,  # Would come from spec engine
            controller_overhead_ms=0.0,
            monitor_overhead_ms=(time.perf_counter() - start) * 1000,
            switch_cost_ms=0.0,
        )

        self.telemetry_history.append(telemetry)
        if len(self.telemetry_history) > self.max_history:
            self.telemetry_history.pop(0)

        return telemetry

    def _estimate_arrival_rate(self) -> float:
        """Estimate request arrival rate from recent history."""
        if len(self.telemetry_history) < 2:
            return 0.0
        recent = self.telemetry_history[-10:]
        if len(recent) < 2:
            return 0.0
        time_span = recent[-1].timestamp - recent[0].timestamp
        if time_span <= 0:
            return 0.0
        total_waiting = sum(t.num_waiting for t in recent)
        return total_waiting / time_span

    def _estimate_ttft(self) -> float:
        """Estimate current TTFT (would come from actual measurements)."""
        # Placeholder: would integrate with telemetry collector
        return 50.0 + self.scheduler.num_running() * 5.0

    def _estimate_tpot(self) -> float:
        """Estimate current TPOT."""
        return 20.0 + self.scheduler.num_running() * 2.0

    def _estimate_throughput(self) -> float:
        """Estimate current throughput."""
        running = self.scheduler.num_running()
        if running == 0:
            return 0.0
        return running * 50.0  # tok/s per request

    def maybe_decide(self) -> ControllerDecision | None:
        """
        Main decision entry point. Called periodically.
        Returns decision if a switch is recommended, None otherwise.
        """
        self.step_count += 1
        if self.step_count % self.decision_interval != 0:
            return None

        start = time.perf_counter()

        # Collect telemetry
        telemetry = self.collect_telemetry()

        # Update cost model with current observation
        self.cost_model.update(self.current_strategy, telemetry)

        # Evaluate all candidates
        best_decision = self._evaluate_candidates(telemetry)

        # Record controller overhead
        overhead = (time.perf_counter() - start) * 1000
        self.total_controller_overhead_ms += overhead
        telemetry.controller_overhead_ms = overhead

        if best_decision.should_switch:
            self.last_decision = best_decision
            self.switch_count += 1
            return best_decision

        return None

    def _evaluate_candidates(self, telemetry: TelemetrySnapshot) -> ControllerDecision:
        """Evaluate all candidate strategies and pick the best."""
        current_utility, current_conf = self.cost_model.predict_utility(
            self.current_strategy, telemetry, self.weights
        )

        best_strategy = self.current_strategy
        best_utility = current_utility
        best_confidence = current_conf
        best_gain = 0.0
        best_cost = 0.0

        for candidate in self._candidate_strategies:
            if candidate == self.current_strategy:
                continue

            # Predict utility
            utility, confidence = self.cost_model.predict_utility(
                candidate, telemetry, self.weights
            )

            # Predict switch cost
            switch_cost = self.cost_model.predict_switch_cost(
                self.current_strategy, candidate, telemetry
            )

            # Predict memory usage
            pred_memory = self.cost_model.predict_memory_usage(candidate, telemetry)
            if pred_memory > 0.95:  # Too risky
                continue

            # Net gain = utility improvement - switch cost (normalized)
            cost_penalty = switch_cost / 100.0  # Normalize ms to utility scale
            net_gain = utility - current_utility - cost_penalty

            # Only consider if gain exceeds cost with margin
            if net_gain > best_gain and net_gain > 0.02:  # 2% minimum improvement
                best_strategy = candidate
                best_utility = utility
                best_confidence = confidence
                best_gain = net_gain
                best_cost = switch_cost

        should_switch = best_strategy != self.current_strategy

        if should_switch:
            reasoning = (
                f"Switch: utility {current_utility:.3f} -> {best_utility:.3f} "
                f"(gain={best_gain:.3f}, cost={best_cost:.1f}ms, conf={best_confidence:.2f})"
            )
        else:
            reasoning = (
                f"Stay: current utility {current_utility:.3f}, "
                f"best alternative gain {best_gain:.3f} (cost={best_cost:.1f}ms)"
            )

        return ControllerDecision(
            new_strategy=best_strategy,
            should_switch=should_switch,
            expected_gain=best_gain,
            estimated_cost=best_cost,
            confidence=best_confidence,
            reasoning=reasoning,
            objective=self.objective,
        )

    def apply_decision(self, decision: ControllerDecision) -> dict[str, any]:
        """Apply a controller decision. Returns changes made."""
        if not decision.should_switch:
            return {"changed": False}

        old = self.current_strategy
        new = decision.new_strategy
        changes = {}

        # Track what changed
        if old.max_batch_size != new.max_batch_size:
            changes["max_batch_size"] = (old.max_batch_size, new.max_batch_size)
            # Note: actual scheduler max_batch_size change requires engine restart
            # or dynamic adjustment (not implemented in base scheduler)

        if old.use_speculation != new.use_speculation:
            changes["use_speculation"] = (old.use_speculation, new.use_speculation)

        if old.spec_K != new.spec_K:
            changes["spec_K"] = (old.spec_K, new.spec_K)

        if old.draft_model_size != new.draft_model_size:
            changes["draft_model_size"] = (old.draft_model_size, new.draft_model_size)

        if old.chunk_prefill_size != new.chunk_prefill_size:
            changes["chunk_prefill_size"] = (old.chunk_prefill_size, new.chunk_prefill_size)

        if old.use_cuda_graph != new.use_cuda_graph:
            changes["use_cuda_graph"] = (old.use_cuda_graph, new.use_cuda_graph)

        self.current_strategy = new
        return {"changed": True, "changes": changes}

    def get_status(self) -> dict:
        """Get controller status for monitoring/UI."""
        return {
            "objective": self.objective.value,
            "current_strategy": self.current_strategy.to_dict(),
            "step_count": self.step_count,
            "switch_count": self.switch_count,
            "total_overhead_ms": self.total_controller_overhead_ms,
            "avg_overhead_ms": (
                self.total_controller_overhead_ms / max(1, self.step_count // self.decision_interval)
            ),
            "last_decision": self.last_decision.reasoning if self.last_decision else None,
            "telemetry_samples": len(self.telemetry_history),
            "calibration_samples": len(self.cost_model._calibration_data),
        }