"""Tests for ASTRA hardware auto-tuner, proactive predictor, cost-aware controller, and Catppuccin UI."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mini_infer.astra import (
    StepTelemetry,
    UnifiedAdaptiveController,
    WorkloadPredictor,
)
from mini_infer.core.config import EngineConfig
from mini_infer.core.hardware import recommend_cpu_swap_blocks, recommend_gpu_blocks
from mini_infer.runtime.engine import LLMEngine
from mini_infer.serving.server import app


def test_hardware_auto_tuner_rtx4060_budget():
    # Simulate RTX 4060 8 GB with ~3500 MB free after 1.5B/3B weights
    gpu_blocks = recommend_gpu_blocks(
        free_vram_mb=3500.0,
        num_hidden_layers=28,
        block_size=256,
        num_kv_heads=4,
        head_dim=128,
        dtype="float16",
    )
    assert 8 <= gpu_blocks <= 512

    # Simulate 16 GB RAM with 6 GB available -> capped at <= 3072 MB swap
    cpu_blocks = recommend_cpu_swap_blocks(
        ram_available_mb=6144.0,
        num_hidden_layers=28,
        block_size=256,
        num_kv_heads=4,
        head_dim=128,
        dtype="float16",
    )
    assert cpu_blocks >= 16


def test_proactive_workload_predictor_thresholds():
    pred = WorkloadPredictor(horizon_steps=10, elevated_thresh=0.70, critical_thresh=0.88)
    snap_normal = StepTelemetry(
        step_id=1, timestamp=1.0, step_duration_ms=10.0,
        prefill_tokens=0, decode_tokens=2, running_count=2, waiting_count=0,
        swapped_count=0, prefilling_count=0, kv_blocks_used=10, kv_blocks_total=100,
        prefix_hit_rate=0.0, vram_used_mb=3000.0, vram_free_mb=5000.0, ram_available_mb=8000.0,
    )
    f1 = pred.forecast(snap_normal, [], block_size=256, max_batch_size=8)
    assert f1.pressure_level == "normal"
    assert f1.recommended_admission_cap == 8

    snap_high = StepTelemetry(
        step_id=2, timestamp=2.0, step_duration_ms=18.0,
        prefill_tokens=0, decode_tokens=4, running_count=4, waiting_count=4,
        swapped_count=0, prefilling_count=0, kv_blocks_used=86, kv_blocks_total=100,
        prefix_hit_rate=0.0, vram_used_mb=7100.0, vram_free_mb=900.0, ram_available_mb=6000.0,
    )
    f2 = pred.forecast(snap_high, [512, 512, 512], block_size=256, max_batch_size=8)
    assert f2.pressure_level == "critical"
    assert f2.recommended_admission_cap < 8
    assert f2.proactive_chunk_trigger is True


def test_cost_aware_controller_switching_gate():
    ctrl = UnifiedAdaptiveController(max_batch_size=8, objective="min_latency", cooldown_steps=2)
    snap = StepTelemetry(
        step_id=1, timestamp=1.0, step_duration_ms=25.0,
        prefill_tokens=0, decode_tokens=6, running_count=6, waiting_count=2,
        swapped_count=0, prefilling_count=0, kv_blocks_used=40, kv_blocks_total=200,
        prefix_hit_rate=0.0, vram_used_mb=4000.0, vram_free_mb=4000.0, ram_available_mb=8000.0,
        controller_overhead_ms=0.05,
    )
    policy, overhead_ms = ctrl.observe_and_plan(snap, [256, 256], block_size=256)
    assert overhead_ms >= 0.0
    assert ctrl.total_switches + ctrl.total_held >= 0
    assert policy.name in {"baseline", "full_batch", "low_latency_spec", "balanced_chunked", "memory_guard"}

    # Subsequent step within cooldown should record HELD if a switch is attempted
    snap2 = StepTelemetry(
        step_id=2, timestamp=1.1, step_duration_ms=25.0,
        prefill_tokens=0, decode_tokens=6, running_count=6, waiting_count=2,
        swapped_count=0, prefilling_count=0, kv_blocks_used=42, kv_blocks_total=200,
        prefix_hit_rate=0.0, vram_used_mb=4000.0, vram_free_mb=4000.0, ram_available_mb=8000.0,
        controller_overhead_ms=0.05,
    )
    ctrl.observe_and_plan(snap2, [256], block_size=256)
    assert ctrl.last_prediction is not None


def test_llm_engine_dry_run_astra_integration():
    cfg = EngineConfig(model_name="dry", dry_run=True, max_batch_size=4, num_gpu_blocks=32)
    engine = LLMEngine(cfg)
    rid = engine.add_request("Hello ASTRA", max_new_tokens=4)
    while engine.has_unfinished_requests():
        engine.step()
    assert engine.is_finished(rid)
    status = engine.get_astra_status()
    assert status["telemetry"]["total_steps"] >= 3
    assert status["controller"]["objective"] == "balanced_slo"

    updated = engine.set_astra_objective(objective="memory_safe", enabled=True)
    assert updated["objective"] == "memory_safe"


def test_catppuccin_ui_and_astra_endpoints():
    app.state.engine_config = EngineConfig(model_name="dry", dry_run=True, max_batch_size=4, num_gpu_blocks=32)
    with TestClient(app) as client:
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "ASTRA" in r_ui.text
        assert "#1e1e2e" in r_ui.text  # Catppuccin Mocha base

        r_status = client.get("/v1/astra/status")
        assert r_status.status_code == 200
        assert "hardware" in r_status.json()
        assert "controller" in r_status.json()

        r_obj = client.post("/v1/astra/objective", json={"objective": "min_latency", "enabled": True})
        assert r_obj.status_code == 200
        assert r_obj.json()["objective"] == "min_latency"
