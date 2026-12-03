"""
ASTRA CLI — Command-line interface for the adaptive inference engine.

Usage:
    python -m mini_infer.adaptive.cli --model Qwen/Qwen2.5-7B-Instruct --dashboard
    python -m mini_infer.adaptive.cli --model Qwen/Qwen2.5-7B-Instruct --objective max_throughput
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Optional

from ..core.config import EngineConfig
from .engine import (
    ASTRAEngine,
    ASTRAConfig,
    create_astra_engine,
    OptimizationObjective,
)
from .dashboard_server import run_dashboard, DashboardServer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ASTRA Adaptive Inference Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model configuration
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        help="Model name or path")
    parser.add_argument("--tokenizer", type=str, default=None,
                        help="Tokenizer name or path (defaults to model)")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to run on")
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16", "bfloat16", "float32"],
                        help="Model dtype")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run without loading model (for testing)")

    # Engine configuration
    parser.add_argument("--max-batch-size", type=int, default=8,
                        help="Maximum batch size")
    parser.add_argument("--max-model-len", type=int, default=2048,
                        help="Maximum model sequence length")
    parser.add_argument("--num-gpu-blocks", type=int, default=200,
                        help="Number of GPU KV cache blocks")
    parser.add_argument("--block-size", type=int, default=256,
                        help="KV cache block size (tokens per block)")
    parser.add_argument("--chunk-prefill-size", type=int, default=0,
                        help="Chunked prefill size (0 = disabled)")
    parser.add_argument("--use-cuda-graph", action="store_true",
                        help="Enable CUDA Graph capture for decode")
    parser.add_argument("--quant-mode", type=str, default="",
                        choices=["", "w8a8"],
                        help="Quantization mode")

    # Adaptive configuration
    parser.add_argument("--objective", type=str, default="balanced",
                        choices=["balanced", "min_latency", "max_throughput", "memory_headroom"],
                        help="Optimization objective")
    parser.add_argument("--no-adaptive", action="store_true",
                        help="Disable adaptive controller")
    parser.add_argument("--no-proactive", action="store_true",
                        help="Disable proactive forecasting")
    parser.add_argument("--decision-interval", type=int, default=10,
                        help="Engine steps between controller decisions")

    # Speculative decoding
    parser.add_argument("--enable-speculation", action="store_true",
                        help="Enable speculative decoding")
    parser.add_argument("--draft-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                        help="Draft model for speculation")
    parser.add_argument("--spec-K", type=int, default=4,
                        help="Number of draft tokens per step")

    # Dashboard
    parser.add_argument("--dashboard", action="store_true",
                        help="Launch web dashboard")
    parser.add_argument("--dashboard-host", type=str, default="0.0.0.0",
                        help="Dashboard host")
    parser.add_argument("--dashboard-port", type=int, default=8080,
                        help="Dashboard port")

    # Benchmark
    parser.add_argument("--benchmark", action="store_true",
                        help="Run benchmark after startup")
    parser.add_argument("--benchmark-prompts", type=int, default=10,
                        help="Number of benchmark prompts")
    parser.add_argument("--benchmark-tokens", type=int, default=128,
                        help="Tokens per benchmark prompt")

    return parser.parse_args()


def create_engine(args: argparse.Namespace) -> ASTRAEngine:
    """Create ASTRA engine from CLI arguments."""
    objective_map = {
        "balanced": OptimizationObjective.BALANCED,
        "min_latency": OptimizationObjective.MIN_LATENCY,
        "max_throughput": OptimizationObjective.MAX_THROUGHPUT,
        "memory_headroom": OptimizationObjective.MEMORY_HEADROOM,
    }

    engine_config = EngineConfig(
        model_name=args.model,
        tokenizer_name=args.tokenizer,
        device=args.device,
        dtype=args.dtype,
        max_batch_size=args.max_batch_size,
        max_model_len=args.max_model_len,
        num_gpu_blocks=args.num_gpu_blocks,
        block_size=args.block_size,
        dry_run=args.dry_run,
        chunk_prefill_size=args.chunk_prefill_size,
        use_cuda_graph=args.use_cuda_graph,
        quant_mode=args.quant_mode,
    )

    astra_config = ASTRAConfig(
        engine_config=engine_config,
        enable_adaptive=not args.no_adaptive,
        objective=objective_map[args.objective],
        decision_interval=args.decision_interval,
        enable_proactive=not args.no_proactive,
        enable_speculation=args.enable_speculation,
        draft_model_path=args.draft_model if args.enable_speculation else None,
        spec_K=args.spec_K,
    )

    return ASTRAEngine(astra_config)


async def run_benchmark(engine: ASTRAEngine, num_prompts: int, max_tokens: int):
    """Run a simple benchmark."""
    import random
    import time

    # Generate test prompts of varying lengths
    prompts = [
        "Write a short story about a robot learning to paint.",
        "Explain quantum computing in simple terms.",
        "What are the benefits of renewable energy?",
        "Describe the process of photosynthesis.",
        "How does machine learning work?",
        "Write a Python function to sort a list.",
        "What is the history of the internet?",
        "Explain the theory of relativity.",
        "Describe the water cycle.",
        "What are the principles of good design?",
    ] * ((num_prompts + 9) // 10)
    prompts = prompts[:num_prompts]

    print(f"\n[ASTRA] Running benchmark: {num_prompts} prompts, {max_tokens} tokens each")
    print("[ASTRA] Adaptive control:", "enabled" if engine.config.enable_adaptive else "disabled")
    print("[ASTRA] Proactive forecasting:", "enabled" if engine.config.enable_proactive else "disabled")
    print("[ASTRA] Objective:", engine.config.objective.value)
    print()

    # Warmup
    print("[ASTRA] Warming up...")
    warmup_prompts = prompts[:2]
    for p in warmup_prompts:
        engine.generate([p], max_new_tokens=16)

    # Benchmark
    print("[ASTRA] Starting benchmark...")
    start = time.time()
    total_tokens = 0

    for i, prompt in enumerate(prompts):
        prompt_start = time.time()
        outputs = engine.generate([prompt], max_new_tokens=max_tokens)
        prompt_time = time.time() - prompt_start
        tokens = len(engine.engine._tokenize(outputs[0]))
        total_tokens += tokens
        print(f"  [{i+1}/{num_prompts}] {tokens} tokens in {prompt_time:.2f}s ({tokens/prompt_time:.1f} tok/s)")

    total_time = time.time() - start
    print(f"\n[ASTRA] Benchmark complete:")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Total tokens: {total_tokens}")
    print(f"  Overall throughput: {total_tokens/total_time:.1f} tok/s")

    # Print status
    status = engine.get_status()
    if "telemetry" in status:
        print(f"\n[ASTRA] Latency percentiles:")
        for k, v in status["telemetry"]["latency_percentiles"].items():
            print(f"  {k}: {v:.1f}ms")
    if "controller" in status:
        c = status["controller"]
        print(f"\n[ASTRA] Controller:")
        print(f"  Decisions: {c['step_count']}")
        print(f"  Switches: {c['switch_count']}")
        print(f"  Avg overhead: {c['avg_overhead_ms']:.2f}ms")


async def run_interactive(engine: ASTRAEngine):
    """Run interactive chat mode."""
    print("\n[ASTRA] Interactive mode (type 'quit' to exit, 'status' for engine status)")
    print("[ASTRA] Commands: /objective <obj>, /adaptive <on|off>, /proactive <on|off>")

    while True:
        try:
            prompt = input("\n> ").strip()
            if not prompt:
                continue

            if prompt.lower() in ("quit", "exit", "q"):
                break

            if prompt == "status":
                status = engine.get_status()
                print(json.dumps(status, indent=2, default=str))
                continue

            if prompt.startswith("/objective "):
                obj = prompt.split(" ", 1)[1]
                try:
                    engine.set_objective(OptimizationObjective(obj))
                except ValueError:
                    print(f"Invalid objective: {obj}")
                continue

            if prompt.startswith("/adaptive "):
                val = prompt.split(" ", 1)[1]
                engine.enable_adaptive(val.lower() in ("on", "true", "1", "yes"))
                continue

            if prompt.startswith("/proactive "):
                val = prompt.split(" ", 1)[1]
                engine.enable_proactive(val.lower() in ("on", "true", "1", "yes"))
                continue

            # Generate response
            start = time.time()
            outputs = engine.generate([prompt], max_new_tokens=256)
            elapsed = time.time() - start
            print(f"\n{outputs[0]}")
            print(f"\n[Generated in {elapsed:.2f}s]")

        except KeyboardInterrupt:
            break
        except EOFError:
            break

    print("\n[ASTRA] Goodbye!")


async def main_async():
    args = parse_args()

    # Create engine
    engine = create_engine(args)

    print("[ASTRA] Engine created")
    print(f"  Model: {args.model}")
    print(f"  Device: {args.device}")
    print(f"  Objective: {args.objective}")
    print(f"  Adaptive: {'enabled' if not args.no_adaptive else 'disabled'}")
    print(f"  Proactive: {'enabled' if not args.no_proactive else 'disabled'}")

    if args.dashboard:
        # Run dashboard alongside engine
        print(f"[ASTRA] Starting dashboard on http://{args.dashboard_host}:{args.dashboard_port}")
        await run_dashboard(engine, args.dashboard_host, args.dashboard_port)
    elif args.benchmark:
        await run_benchmark(engine, args.benchmark_prompts, args.benchmark_tokens)
    else:
        await run_interactive(engine)


def main():
    """Main entry point."""
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\n[ASTRA] Interrupted")
    except Exception as e:
        print(f"\n[ASTRA] Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()