# SSD-LLM (MFlashKV-MoE)

面向受限显存与统一内存设备（`2～6 GB` 内存预算）的 **零缺页直通 SSD 稀疏 MoE 推理与跨层承诺前瞻协同加速引擎**。本项目基于 `llama.cpp` / `LES` 单文件流式专家底座构建，支持 **独立显卡逐专家微流水（`Discrete-Staged`，NVIDIA CUDA）** 与 **统一内存零拷贝直写（`UMA-Direct`，Apple Metal / 移动与核显 Vulkan）** 双硬件执行范式。

## 核心文档导航

仓库内各核心文档按单一职责严格划分：

| 文档 | 职责说明 |
| :--- | :--- |
| [`DESIGN.md`](./DESIGN.md) | **系统与算法架构设计**：零缺页三层内存隔离、`Discrete-Staged` 与 `UMA-Direct` 双流水线时序架构、缓存策略及两阶段自蒸馏算法规范 |
| [`PLAN.md`](./PLAN.md) | **实施计划与测试矩阵**：`WP1～WP5` 工程开发工作包拆解与 `T1～T6`（18 项指标）标准化实验评测清单 |
| [`WORKFLOW.md`](./WORKFLOW.md) | **跨平台环境与数据协同**：GitHub 代码/Colab 工作簿同步与 Google Drive（`MyDrive/ssd_llm/`）权重及实验结果持久化规范 |
| [`AGENTS.md`](./AGENTS.md) | **工程开发与 AI 协作规范**：代码模块落点、中文提交规范与构建验证准则 |

## 快速构建指南

### 1. macOS Apple Silicon（Metal `UMA-Direct`）

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-completion llama-bench -j
```

### 2. Linux NVIDIA 独显（CUDA `Discrete-Staged`）

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --target llama-completion llama-bench -j
```

### 3. Linux / Android 统一内存设备（Vulkan `UMA-Direct`）

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --target llama-completion llama-bench -j
```

## 模型打包与流式推理示例

### 1. 生成页对齐 `.les.gguf` 流式模型与拼接前瞻路由头

```bash
# 将标准量化 GGUF 重排为 expert-major 页对齐的 .les.gguf
python3 conversion/les/convert_les_gguf.py pack input-Q4_K.gguf output.les.gguf

# 将两阶段自蒸馏导出的前瞻路由头无损拼入已有 .les.gguf
python3 conversion/les/convert_les_gguf.py attach output.les.gguf la2.gguf --span 2
```

### 2. 受限内存直通 SSD 推理与分阶段剖析

```bash
LLAMA_MOE_DEC_SLOTS=24 \
LLAMA_MOE_LOOKAHEAD_TOP_K=8 \
LLAMA_MOE_PROFILE_STAGES=1 \
./build/bin/llama-completion \
  -m /path/to/model.les.gguf \
  --direct-io -ngl 99 -c 4096 -n 128 --no-display-prompt \
  -p "Explain how asynchronous direct NVMe streaming hides flash latency in sparse MoE inference."
```

常用基准脚本位于 `scripts/`（含本地 M4 测试脚本 `scripts/mac_bench.sh`、Colab 自动化评测脚本 `scripts/colab_bench.sh` 及 Google Colab 原生直连工作簿 `notebooks/colab_bench.ipynb`）。
