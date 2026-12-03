# mini-infer

**LLM inference engine built from scratch** — paged KV cache, continuous batching, chunked prefill, prefix caching, speculative decoding, CUDA graph, tensor parallelism, and OpenAI-compatible HTTP serving. Each mechanism has a dedicated benchmark with quantitative results. Core serving path reaches **100% of HF baseline throughput** at batch=8; concurrent HTTP throughput scales **3.9× (1→8 clients, 55.7→219.1 tok/s)**. Ships with dry-run mode (no model weights needed), `/healthz`, Docker, and CI.

> 从零实现的 LLM 推理引擎。核心 serving 路径（PagedAttention + Continuous Batching + OpenAI HTTP API）在 Qwen2.5-7B 达到 HF Transformers **100% 吞吐**，支持 `--dry-run` 无权重启动验证。

[![CI](https://github.com/psmarter/mini-infer/actions/workflows/smoke.yml/badge.svg)](https://github.com/psmarter/mini-infer/actions/workflows/smoke.yml)
[![lint](https://github.com/psmarter/mini-infer/actions/workflows/lint.yml/badge.svg)](https://github.com/psmarter/mini-infer/actions/workflows/lint.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange)
![CUDA](https://img.shields.io/badge/CUDA-12.1-green)
![License](https://img.shields.io/badge/license-MIT-blue)

![demo](assets/demo.gif)

---

## 🌟 NEW: ASTRA Adaptive Inference Engine

**Two novel research contributions** built on top of mini-infer's core:

### 1. Unified Cost-Aware Multi-Objective Controller
Jointly coordinates **batching, KV allocation, speculative decoding, and chunked prefill** with explicit overhead accounting. Unlike LaTune, Nightjar, BanditSpec, or AdaSpec which optimize single knobs independently, ASTRA:
- Models cross-layer interactions (e.g., speculation consumes memory that batching needs)
- Charges every strategy switch for its real cost (monitoring, planning, KV migration, draft/target sync)
- Optimizes for **latency OR throughput OR memory headroom** based on explicit objective weights
- Implements "know when NOT to optimize" — only switches when predicted gain > measured overhead + safety margin

### 2. Lightweight Digital Twin Predictor
Online workload forecasting with **explicit uncertainty quantification** for proactive control:
- Multi-horizon prediction (1s, 5s, 30s) with calibrated confidence intervals
- Detects impending memory pressure, latency SLO violations, throughput drops **before** they happen
- Runs inline during inference (< 1ms overhead)
- Couples forecast with cost-aware planner to quantify early intervention value

### Catppuccin Mocha Dashboard
Beautiful real-time web UI showing scheduler state, KV cache, controller decisions, forecasts, and latency/throughput/memory trends.

---

## 立即验证（无需模型权重）

```bash
pip install -e ".[serve,dev]"
mini-infer-serve --dry-run --port 8000
curl http://localhost:8000/healthz   # → {"status":"ok","model":"dry",...}
```

### ASTRA 自适应引擎（新）

```bash
# 安装 ASTRA 依赖
pip install -e ".[astra]"

# 启动自适应引擎 + 仪表盘（Catppuccin Mocha 主题）
astra-infer --model Qwen/Qwen2.5-7B-Instruct --dashboard

# 或仅运行基准测试
astra-infer --model Qwen/Qwen2.5-7B-Instruct --benchmark --objective max_throughput

# 交互模式（支持运行时切换目标）
astra-infer --model Qwen/Qwen2.5-7B-Instruct
```

---

## 核心成果

**主 serving 路径（`mini-infer-serve` 默认启动）**

| 技术 | 关键数据 |
|------|---------|
| **Continuous Batching HTTP API**（AsyncEngine + OpenAI 兼容） | 并发 1→8 吞吐 **55.7→219.1 tok/s**（3.9×，Qwen2.5-7B，RTX 4090） |
| **True PagedAttention**（flash_attn block_table） | batch=8 吞吐达到 HF Transformers **100%**（406 tok/s） |
| **Chunked Prefill** | 混合 serving 场景 ITL spike 降低 **57%–67%** |
| **Prefix Caching**（block-level hash + LRU） | 共享前缀 TTFT **−22%** |

**独立 benchmark 实验（功能完整，未接入默认 serving 路径）**

| 技术 | 关键数据 |
|------|---------|
| **Speculative Decoding**（0.5B draft + 7B target） | acceptance rate **55.85%** |
| **CUDA Graph**（decode_batch 静态捕获） | 1.5B bs=1 decode 延迟 **−28.9%** |
| **Flash Decoding**（Triton split-K） | seq=4096 延迟 **3.31×** vs 标准 Triton，SM 利用率 9%→103% |
| **Tensor Parallelism**（NCCL all-reduce，Megatron-LM 风格） | TP=2 greedy 输出与单卡**完全一致**（见注 ¹） |
| **PD 解耦**（同机双进程） | TTFT 三段分解：prefill 12.3ms / transfer ≈14.7ms / decode 519ms |

**原型实现（correctness-first，有明确边界限制）**


完整 benchmark 数据与复现命令见 [docs/benchmarks.md](docs/benchmarks.md)。

| 主线吞吐演进 | Chunked Prefill ITL |
|:-----------:|:--------------:|
| ![throughput](assets/charts/01_throughput_evolution.png) | ![chunked_prefill](assets/charts/05_chunked_prefill.png) |

| Flash Decoding（seq_len sweep） | CUDA Graph decode 延迟 |
|:-------------------------------:|:---------------------:|
| ![flash_decode](assets/charts/04_flash_decode.png) | ![cuda_graph](assets/charts/02_cuda_graph.png) |

> ¹ **TP 说明**：1.5B 模型规模下，2 卡 NCCL all-reduce 通信开销超过计算节省，吞吐未提升；当前验收结论为 greedy 输出与单卡完全一致（正确性已验证）。TP 适用于单卡显存不足时的大模型横向扩展。
>

---

## 快速开始

```bash
git clone https://github.com/psmarter/mini-infer && cd mini-infer
pip install -e ".[serve,dev]"

# 无需模型权重，立即验证服务接口
mini-infer-serve --dry-run --port 8000

# 真实模型（需要 Qwen2.5-7B-Instruct）
mini-infer-serve --model /path/to/Qwen2.5-7B --port 8000

# 开启 CUDA Graph
mini-infer-serve --model /path/to/Qwen2.5-7B --use-cuda-graph  --port 8000
```

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mini-infer","messages":[{"role":"user","content":"Hello"}],"stream":false}'
```

Python 完整示例（streaming / 多轮对话）见 [`examples/openai_client.py`](examples/openai_client.py).

---

## ASTRA 自适应引擎使用指南

### CLI 参数

```bash
astra-infer --help
```

关键参数：
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--objective` | 优化目标：`balanced`/`min_latency`/`max_throughput`/`memory_headroom` | `balanced` |
| `--no-adaptive` | 禁用自适应控制器 | 启用 |
| `--no-proactive` | 禁用主动预测 | 启用 |
| `--enable-speculation` | 启用推测解码 | 禁用 |
| `--draft-model` | 推测解码草稿模型 | `Qwen/Qwen2.5-0.5B-Instruct` |
| `--spec-K` | 每步草稿 token 数 | `4` |
| `--dashboard` | 启动 Web 仪表盘 | 否 |
| `--benchmark` | 运行基准测试 | 否 |

### 交互模式命令

```
> /objective max_throughput    # 切换优化目标
> /adaptive off                # 禁用自适应
> /proactive on                # 启用主动预测
> status                       # 查看引擎状态
> quit                         # 退出
```

### 仪表盘

启动 `--dashboard` 后访问 `http://localhost:8080`，功能包括：
- **实时调度器状态**：waiting/running/prefilling/swapped 队列
- **KV 缓存可视化**：块使用率、内存压力趋势
- **控制器决策历史**：每次决策的增益、代价、置信度、推理过程
- **数字孪生预测**：多时间跨度预测、不确定度量化、主动建议
- **延迟/吞吐/内存/推测趋势图表**：Chart.js 实时渲染

---

## 目录结构

```
mini_infer/
├─ core/        # EngineConfig、Request、SamplingParams
├─ runtime/     # LLMEngine、Scheduler、AsyncEngine、SpecEngine、PDEngine
├─ cache/       # KVCacheManager（BlockTable + Prefix Cache）
├─ modeling/    # ModelRunner
├─ kernels/     # PagedAttention、Triton decode、Flash Decoding
├─ parallel/    # TP、Replica、PP
├─ serving/     # FastAPI server、OpenAI schema
├─ adaptive/    # 🌟 ASTRA 自适应引擎
│   ├─ controller.py      # 统一代价感知多目标控制器
│   ├─ digital_twin.py    # 轻量级数字孪生预测器
│   ├─ telemetry.py       # 遥测收集
│   ├─ engine.py          # ASTRAEngine 集成
│   ├─ dashboard.html     # Catppuccin Mocha 仪表盘
│   ├─ dashboard_server.py# WebSocket 服务器
│   └─ cli.py             # astra-infer 入口

benchmarks/     # 每项能力对应一个 benchmark 脚本（21 个）
tests/          # 287 collected items（含参数化展开），大多数支持 dry_run，不依赖模型权重
```

`make test-fast` 跑 CPU dry-run 全量测试（约 10s）；`make test` 含 GPU 专项。

---

## 文档

| 文档 | 内容 |
|------|------|
| [docs/architecture.md](docs/architecture.md) | 包结构、模块说明、请求生命周期 |
| [docs/benchmarks.md](docs/benchmarks.md) | 所有能力的 benchmark 数据与复现命令 |
| [docs/faq.md](docs/faq.md) | 常见问题：安装、环境、CUDA Graph |
| [docs/roadmap.md](docs/roadmap.md) | 后续扩展方向与已知 gap |

---

## 与 vLLM 的区别

| 维度 | mini-infer | vLLM |
|------|-----------|------|
| **目标** | 从零实现并测量关键推理机制 | 生产级：高吞吐、多模型、SLO 保障 |
| **PagedAttention** | 与 vLLM 同路线（flash_attn block_table） | 相同路线，更成熟 |
| **模型覆盖** | Qwen2.5 / DeepSeek-V2 | 数十种架构，自动适配 |
| **调度器** | 手工实现，四队列 + chunked prefill | 完整 SLO、KV 共享感知 |
| **部署** | 单机原型 | K8s、多机 RDMA、完整监控 |

---

## 环境

| 依赖 | 版本 |
|------|------|
| Python | 3.10+ |
| PyTorch | 2.1.2+cu121 |
| transformers | 4.43.4 |
| flash-attn | 2.5.9.post1（`block_size` 须为 256 的倍数） |
| CUDA | 12.1 / RTX 4090 |

### ASTRA 额外依赖

```bash
pip install -e ".[astra]"
# fastapi, uvicorn, numpy, scipy
```

---

## License

MIT