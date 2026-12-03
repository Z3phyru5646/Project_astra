"""
ASTRA Adaptive Inference Engine — Novel adaptive controller components.

Two key innovations:
1. Unified Cost-Aware Multi-Objective Controller — jointly coordinates batching, KV allocation,
   speculative decoding, and chunked prefill with explicit overhead accounting
2. Lightweight Digital Twin Predictor — online workload forecasting with uncertainty estimates
   for proactive control before performance degrades
"""

from .controller import (
    UnifiedCostAwareController,
    ControllerDecision,
    ObjectiveWeights,
    OptimizationObjective,
    StrategyConfig,
    CostModel,
)
from .digital_twin import (
    DigitalTwinPredictor,
    WorkloadForecast,
    PredictionUncertainty,
    WorkloadMetrics,
    OnlineWorkloadForecaster,
    PerformancePredictor,
)
from .telemetry import (
    TelemetryCollector,
    TelemetrySnapshot,
    WorkloadMetrics as TelemetryWorkloadMetrics,
    RequestMetrics,
    SystemMetrics,
)
from .engine import (
    ASTRAEngine,
    ASTRAConfig,
    create_astra_engine,
)
from .dashboard_server import DashboardServer, run_dashboard

__all__ = [
    # Controller
    "UnifiedCostAwareController",
    "ControllerDecision",
    "ObjectiveWeights",
    "OptimizationObjective",
    "StrategyConfig",
    "CostModel",
    # Digital Twin
    "DigitalTwinPredictor",
    "WorkloadForecast",
    "PredictionUncertainty",
    "WorkloadMetrics",
    "OnlineWorkloadForecaster",
    "PerformancePredictor",
    # Telemetry
    "TelemetryCollector",
    "TelemetrySnapshot",
    "TelemetryWorkloadMetrics",
    "RequestMetrics",
    "SystemMetrics",
    # Engine
    "ASTRAEngine",
    "ASTRAConfig",
    "create_astra_engine",
    # Dashboard
    "DashboardServer",
    "run_dashboard",
]