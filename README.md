# SSD-LLM (MFlashKV-MoE)

面向受限显存与统一内存设备（`2～6 GB` 内存预算）的 **零缺页直通 SSD 稀疏 MoE 推理与跨层承诺前瞻协同加速引擎**。本项目基于 `llama.cpp` / `LES` 单文件流式专家底座构建，采用 **`MoeSlotCore` 共享核心 + `MoeTransportBackend` 平台特化适配** 结构，支持 **独立显卡逐专家微流水（`Discrete-Staged`，NVIDIA CUDA）** 与 **统一内存零拷贝直写（`UMA-Direct`，Apple Metal / 移动与核显 Vulkan）** 双硬件执行范式。

## 核心文档导航

仓库内各核心文档按单一职责严格划分：

| 文档 | 职责说明 |
| :--- | :--- |
| [`DESIGN.md`](./DESIGN.md) | **系统与算法架构设计**：零缺页三层内存隔离、`MoeSlotCore` + `Discrete-Staged` / `UMA-Direct` 双流水线架构、双政权性能模型及两阶段自蒸馏算法规范 |
| [`PLAN.md`](./PLAN.md) | **实施计划与测试矩阵**：`WP1～WP5` 工程开发工作包拆解与 `T1～T6`（19 项指标）标准化实验评测清单 |
| [`WORKFLOW.md`](./WORKFLOW.md) | **跨平台环境与数据协同**：GitHub 代码/Colab 工作簿同步与 Google Drive（`MyDrive/ssd_llm/`）权重及实验结果持久化规范 |
| [`AGENTS.md`](./AGENTS.md) | **工程开发与 AI 协作规范**：代码模块落点、中文提交规范与构建验证准则 |

## 快速构建与回归验证

### 1. macOS Apple Silicon（Metal `UMA-Direct`）

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
cmake --build build --target llama-completion llama-bench llama-perplexity -j
python3 bench/verify_moe_pipeline.py
```

### 2. Linux NVIDIA 独显（CUDA `Discrete-Staged`，RTX 4090 / Colab）

```bash
cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-cuda --target llama-quantize llama-completion llama-bench llama-perplexity -j
python3 bench/verify_moe_pipeline.py
```

### 3. Linux / Android 统一内存设备（Vulkan `UMA-Direct`）

```bash
cmake -B build-vk -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build-vk --target llama-completion llama-bench -j
python3 bench/verify_moe_pipeline.py
```

## 模型打包、两阶段自蒸馏与流式推理示例

### 1. 生成 `16 KiB` 页对齐 `.les.gguf` 与拼接前瞻路由头

```bash
# 将标准量化 GGUF 重排为 expert-major、16 KiB 页对齐的 .les.gguf
python3 tools/moe/convert_les_gguf.py pack --model input-Q4_K.gguf --out output.les.gguf --align 16384

# 运行两阶段自蒸馏训练（Stage A 全层并行路由蒸馏 + Teacher Top-128 缓存 + Stage B 承诺路由功能补偿）
bash scripts/colab_train_wp3.sh olmoe
# 或训练 Qwen3.6-35B-A3B 并自动无损 attach 导出 *-commit2.les.gguf：
bash scripts/colab_train_wp3.sh qwen36

# 也可手动将导出的 la_commit2.gguf 无损拼入已有 .les.gguf（写入 les.moe.commit_span=2）
python3 tools/moe/convert_les_gguf.py attach \
  --packed output.les.gguf --predictor la_commit2.gguf --out output-commit2.les.gguf --span 2
```

### 2. 受限内存直通 SSD 推理与微秒级全阶段剖析

```bash
LLAMA_MOE_DECODE_WINDOW=24 \
LLAMA_MOE_LAYER_WINDOWS="0:32,1:32" \
LLAMA_MOE_MATMUL_SPLIT=3 \
LLAMA_MOE_PROFILE_STAGES=1 \
LLAMA_MOE_PROFILE_CSV=stages.csv \
./build/bin/llama-completion \
  -m /path/to/output-commit2.les.gguf \
  --direct-io --no-jinja --moe-slot-bank 128 --moe-predictor \
  -ngl 999 -c 4096 -n 128 --temp 0 -no-cnv \
  -p "Explain how asynchronous direct NVMe streaming hides flash latency in sparse MoE inference."

# 生成 T3.1 命中率爬坡、T4.1 四段耗时拆解与等预算非均匀层配额建议
python3 bench/analyze_stage_profile.py stages.csv --base-c 24
```

常用自动化评测脚本位于 `scripts/`（本地 Apple M4 评测 `scripts/mac_bench.sh`、Colab/4090 CUDA 评测 `scripts/colab_bench.sh`、CLI 远程驱动 `scripts/colab_cli_baseline.sh` 及 Google Colab 原生直连工作簿 `notebooks/colab_bench.ipynb`）。
