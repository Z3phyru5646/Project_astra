"""
ASTRA Dashboard Server — WebSocket server for real-time dashboard.

Serves the Catppuccin Mocha dashboard HTML and provides WebSocket
connection for real-time telemetry, controller decisions, and forecasts.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, asdict
from typing import TYPE_CHECKING, Any, Callable, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

if TYPE_CHECKING:
    from .engine import ASTRAEngine, ASTRAConfig
    from .controller import ControllerDecision, OptimizationObjective
    from .digital_twin import WorkloadForecast
    from .telemetry import TelemetrySnapshot, SystemMetrics


@dataclass
class WSMessage:
    """WebSocket message structure."""
    type: str
    data: Any = None
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()

    def to_json(self) -> str:
        return json.dumps(asdict(self))


class ConnectionManager:
    """Manages WebSocket connections."""

    def __init__(self):
        self.active_connections: list[WebSocket] = []
        self.subscriptions: dict[WebSocket, set[str]] = {}

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        self.subscriptions[websocket] = set()

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        if websocket in self.subscriptions:
            del self.subscriptions[websocket]

    async def send_personal_message(self, message: WSMessage, websocket: WebSocket):
        try:
            await websocket.send_text(message.to_json())
        except Exception:
            self.disconnect(websocket)

    async def broadcast(self, message: WSMessage, event_type: str | None = None):
        """Broadcast to all subscribed connections."""
        disconnected = []
        for ws in self.active_connections:
            # Check subscription
            if event_type and event_type not in self.subscriptions.get(ws, set()):
                continue
            try:
                await ws.send_text(message.to_json())
            except Exception:
                disconnected.append(ws)
        for ws in disconnected:
            self.disconnect(ws)

    def subscribe(self, websocket: WebSocket, event_types: list[str]):
        if websocket in self.subscriptions:
            self.subscriptions[websocket].update(event_types)


class DashboardServer:
    """
    Dashboard server for ASTRA engine.

    Provides:
    - Static HTML dashboard (Catppuccin Mocha theme)
    - WebSocket for real-time updates
    - REST API for control actions
    """

    def __init__(self, engine: "ASTRAEngine", host: str = "0.0.0.0", port: int = 8080):
        self.engine = engine
        self.host = host
        self.port = port
        self.manager = ConnectionManager()
        self.app = FastAPI(title="ASTRA Dashboard", version="0.1.0")
        self._setup_routes()
        self._setup_callbacks()
        self._running = False

    def _setup_routes(self):
        """Setup HTTP and WebSocket routes."""

        @self.app.get("/", response_class=HTMLResponse)
        async def dashboard():
            # Read and serve the dashboard HTML
            import os
            dashboard_path = os.path.join(os.path.dirname(__file__), "dashboard.html")
            with open(dashboard_path, "r") as f:
                return HTMLResponse(content=f.read())

        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await self.manager.connect(websocket)
            try:
                # Send initial status
                await self._send_initial_status(websocket)
                while True:
                    data = await websocket.receive_text()
                    await self._handle_ws_message(websocket, data)
            except WebSocketDisconnect:
                self.manager.disconnect(websocket)
            except Exception as e:
                print(f"WebSocket error: {e}")
                self.manager.disconnect(websocket)

        @self.app.post("/api/control/objective")
        async def set_objective(objective: str):
            try:
                from .controller import OptimizationObjective
                obj = OptimizationObjective(objective)
                self.engine.set_objective(obj)
                return {"status": "ok", "objective": objective}
            except ValueError:
                return {"status": "error", "message": f"Invalid objective: {objective}"}

        @self.app.post("/api/control/adaptive")
        async def set_adaptive(enabled: bool):
            self.engine.enable_adaptive(enabled)
            return {"status": "ok", "adaptive": enabled}

        @self.app.post("/api/control/proactive")
        async def set_proactive(enabled: bool):
            self.engine.enable_proactive(enabled)
            return {"status": "ok", "proactive": enabled}

        @self.app.get("/api/status")
        async def get_status():
            return self.engine.get_status()

        @self.app.post("/api/control/reset")
        async def reset_metrics():
            self.engine.reset_metrics()
            return {"status": "ok"}

    def _setup_callbacks(self):
        """Register callbacks with engine components."""
        # Telemetry callback
        if self.engine.telemetry:
            self.engine.telemetry.register_callback(self._on_telemetry)

        # Controller callback (would need to be added to controller)
        # For now, we'll poll the controller in the broadcast loop

    async def _send_initial_status(self, websocket: WebSocket):
        """Send initial engine status to new connection."""
        status = self.engine.get_status()
        await self.manager.send_personal_message(
            WSMessage(type="status", data=status), websocket
        )

        # Send controller history if available
        if self.engine.controller:
            history = {
                "controller_decisions": []  # Would need to track history
            }
            await self.manager.send_personal_message(
                WSMessage(type="history", data=history), websocket
            )

    async def _handle_ws_message(self, websocket: WebSocket, data: str):
        """Handle incoming WebSocket message."""
        try:
            msg = json.loads(data)
            msg_type = msg.get("type")

            if msg_type == "subscribe":
                events = msg.get("events", [])
                self.manager.subscribe(websocket, events)

            elif msg_type == "get_status":
                await self._send_initial_status(websocket)

            elif msg_type == "set_objective":
                obj = msg.get("objective")
                if obj:
                    from .controller import OptimizationObjective
                    try:
                        self.engine.set_objective(OptimizationObjective(obj))
                    except ValueError:
                        pass

            elif msg_type == "set_adaptive":
                self.engine.enable_adaptive(msg.get("enabled", True))

            elif msg_type == "set_proactive":
                self.engine.enable_proactive(msg.get("enabled", True))

        except json.JSONDecodeError:
            pass

    def _on_telemetry(self, snapshot: "TelemetrySnapshot"):
        """Callback for telemetry updates."""
        # Convert snapshot to dict for JSON serialization
        data = {
            "num_waiting": snapshot.num_waiting,
            "num_running": snapshot.num_running,
            "num_prefilling": snapshot.num_prefilling,
            "num_swapped": snapshot.num_swapped,
            "avg_prompt_len": snapshot.avg_prompt_len,
            "avg_output_len": snapshot.avg_output_len,
            "arrival_rate": snapshot.arrival_rate,
            "current_ttft_ms": snapshot.current_ttft_ms,
            "current_tpot_ms": snapshot.current_tpot_ms,
            "current_throughput": snapshot.current_throughput,
            "free_gpu_blocks": snapshot.free_gpu_blocks,
            "total_gpu_blocks": snapshot.total_gpu_blocks,
            "peak_memory_usage": snapshot.peak_memory_usage,
            "spec_acceptance_rate": snapshot.spec_acceptance_rate,
        }

        # Also include aggregated metrics from telemetry collector
        if self.engine.telemetry:
            data["latency_percentiles"] = self.engine.telemetry.get_latency_percentiles()
            data["throughput"] = self.engine.telemetry.get_throughput_stats()
            data["memory"] = self.engine.telemetry.get_memory_stats()
            data["speculation"] = {
                "enabled": self.engine.config.enable_speculation,
                "draft_model": "Qwen2.5-0.5B" if self.engine.config.enable_speculation else None,
                "k": self.engine.config.spec_K,
                "draft_tokens": self.engine.telemetry.system_metrics.spec_draft_tokens,
                "accepted_tokens": self.engine.telemetry.system_metrics.spec_accepted_tokens,
                "acceptance_rate": (
                    self.engine.telemetry.system_metrics.spec_accepted_tokens /
                    max(1, self.engine.telemetry.system_metrics.spec_draft_tokens)
                ),
            }

        # Broadcast to subscribed connections
        asyncio.create_task(self.manager.broadcast(
            WSMessage(type="telemetry", data=data), "telemetry"
        ))

    async def broadcast_controller_decision(self, decision: "ControllerDecision"):
        """Broadcast controller decision to dashboard."""
        data = {
            "step": self.engine._step_count,
            "applied": decision.should_switch,
            "expected_gain": decision.expected_gain,
            "estimated_cost": decision.estimated_cost,
            "confidence": decision.confidence,
            "reasoning": decision.reasoning,
            "objective": decision.objective.value,
            "new_strategy": decision.new_strategy.to_dict(),
        }
        await self.manager.broadcast(
            WSMessage(type="controller_decision", data=data), "controller"
        )

    async def broadcast_forecast(self, forecast: "WorkloadForecast"):
        """Broadcast forecast to dashboard."""
        data = {
            "horizon_s": forecast.horizon_s,
            "predicted_arrival_rate": forecast.predicted_arrival_rate,
            "predicted_concurrency": forecast.predicted_concurrency,
            "predicted_avg_prompt_len": forecast.predicted_avg_prompt_len,
            "predicted_burst_factor": forecast.predicted_burst_factor,
            "predicted_ttft_ms": forecast.predicted_ttft_ms,
            "predicted_tpot_ms": forecast.predicted_tpot_ms,
            "predicted_throughput": forecast.predicted_throughput,
            "predicted_memory_usage": forecast.predicted_memory_usage,
            "predicted_free_blocks": forecast.predicted_free_blocks,
            "memory_critical_probability": forecast.memory_critical_probability,
            "latency_slo_violation_probability": forecast.latency_slo_violation_probability,
            "throughput_drop_probability": forecast.throughput_drop_probability,
            "uncertainty": {
                "epistemic": forecast.uncertainty.epistemic,
                "aleatoric": forecast.uncertainty.aleatoric,
                "total": forecast.uncertainty.total,
                "ttft_ci": forecast.uncertainty.ttft_ci,
                "throughput_ci": forecast.uncertainty.throughput_ci,
                "memory_ci": forecast.uncertainty.memory_ci,
            },
            "recommended_action": forecast.recommended_action(),
        }
        await self.manager.broadcast(
            WSMessage(type="forecast", data={"forecasts": [data]}), "forecast"
        )

    async def broadcast_log(self, level: str, message: str):
        """Broadcast log message to dashboard."""
        await self.manager.broadcast(
            WSMessage(type="log", data={"level": level, "message": message}), "logs"
        )

    async def start(self):
        """Start the dashboard server."""
        self._running = True
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="info",
            access_log=False,
        )
        server = uvicorn.Server(config)
        await server.serve()

    async def stop(self):
        """Stop the dashboard server."""
        self._running = False
        for ws in self.manager.active_connections[:]:
            await ws.close()
        self.manager.active_connections.clear()


async def run_dashboard(engine: "ASTRAEngine", host: str = "0.0.0.0", port: int = 8080):
    """Run dashboard server alongside engine."""
    dashboard = DashboardServer(engine, host, port)

    # Start background task for proactive forecasts
    async def forecast_loop():
        while dashboard._running:
            if dashboard.engine.digital_twin and dashboard.engine.controller:
                forecasts = dashboard.engine.digital_twin.forecast(
                    dashboard.engine.controller.current_strategy
                )
                for f in forecasts:
                    await dashboard.broadcast_forecast(f)
            await asyncio.sleep(5.0)

    async def controller_poll_loop():
        """Poll controller for decisions."""
        last_decision_step = 0
        while dashboard._running:
            if dashboard.engine.controller and dashboard.engine.controller.last_decision:
                if dashboard.engine.controller.last_decision.timestamp > last_decision_step:
                    await dashboard.broadcast_controller_decision(
                        dashboard.engine.controller.last_decision
                    )
                    last_decision_step = dashboard.engine.controller.last_decision.timestamp
            await asyncio.sleep(1.0)

    # Run dashboard and background tasks
    await asyncio.gather(
        dashboard.start(),
        forecast_loop(),
        controller_poll_loop(),
    )


# Convenience function for CLI
def main():
    """Main entry point for dashboard server (requires engine to be created separately)."""
    import sys
    print("Dashboard server module - import and use run_dashboard() with an ASTRAEngine instance")
    print("Example:")
    print("  from mini_infer.adaptive.engine import create_astra_engine")
    print("  from mini_infer.adaptive.dashboard_server import run_dashboard")
    print("  engine = create_astra_engine('Qwen/Qwen2.5-7B-Instruct')")
    print("  asyncio.run(run_dashboard(engine))")


if __name__ == "__main__":
    main()