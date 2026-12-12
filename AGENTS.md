# AGENTS.md — SSD-LLM (MFlashKV-MoE) 仓库开发规范

本仓库是硕士毕业课题 **SSD-LLM（基于跨层承诺前瞻协同的直通 SSD 稀疏 MoE 推理系统）** 的独立核心代码仓库（衍生自 `llama.cpp` / `LES` 基线 `baseline-les-76819dd`），并非上游 `MiniCPM-o` 社区分支。所有在本仓库工作的开发者与 AI Agent 均以此规范为准。

## 1. 权威文档单一职责索引

修改代码或补充实验前，请按职责查阅对应文档，切勿混写无关内容：

- [`DESIGN.md`](./DESIGN.md)：系统与算法架构设计规范（只描述系统如何设计、数据结构、流水线时序与训练算法，不混入排错日志或任务排期）。
- [`PLAN.md`](./PLAN.md)：`WP1～WP5` 工程开发工作包、验收门槛与 `T1～T6` 标准化测试矩阵。
- [`WORKFLOW.md`](./WORKFLOW.md)：GitHub 代码同步与 Google Drive（`MyDrive/ssd_llm/`）权重、检查点及实验结果协同流程。

## 2. 核心代码模块落点

- `src/llama-moe-slot.{h,cpp}`：`.dec` 专家窗口管理、在途状态机、`LFU-Aging` 缓存、逐专家微流水（`Discrete-Staged`）与统一内存零拷贝 `preadv`（`UMA-Direct`）、分阶段微秒时序探针。
- `src/llama-mmap.cpp` & `src/llama-model-loader.cpp`：流式专家区 `unmap_fragment` 零虚拟映射、`O_DIRECT` / `F_NOCACHE` 直通文件句柄与对齐内存边界。
- `src/llama-graph.cpp` & `src/models/{qwen35moe,olmoe,minicpm5-moe}.cpp`：跨 $S$ 层 `probs_in` 承诺路由图接线、常驻 `Shared Expert` 先行与 `(slot_ids, weights)` 同步置换双水位分波次计算。
- `ggml/src/ggml-{cuda,metal,vulkan}/`：后端锁页缓冲、Metal/Vulkan 双命令缓冲流水提交（Split-Commit）、硬件事件门控与 Vulkan UMA 主机直写修补。
- `tools/moe/convert_les_gguf.py` & `train/`：`.les.gguf` `16 KiB` 页对齐离线重排、两阶段自蒸馏训练（`la_heads.py`、`train_stage_a.py`、`cache_teacher_topk.py`、`train_stage_b.py`、`export_la_gguf.py`）与前瞻路由头 `attach --span S` 拼装工具。
- `scripts/`、`bench/`、`notebooks/colab_bench.ipynb`：跨平台自动化评测、日志解析与 Colab 直连工作簿。

## 3. 语言、构建与 Git 提交约定

1. **语言与命名**：新增或修改的设计文档、脚本注释、评测报告与提交说明一律使用**中文**；文件名采用简洁英文单词，不使用 `00_`、`01_` 数字编号前缀。
2. **构建与单次评测目标**：单次非交互推理基准统一构建并调用 `llama-completion` 与 `llama-bench`（不要误调进入交互模式的 `llama-cli`）。
3. **Git 卫生**：
   - 提交信息采用简短中文前缀：`plan: ...`、`code: ...`、`bench: ...`，不强制上游社区 DCO `Signed-off-by`，不覆写用户全局 Git 身份；
   - 严禁将 `.gguf` 权重、训练检查点、`build*/` 编译产物或大体积原始日志提交进 Git（二进制资产统一归档至 Google Drive `MyDrive/ssd_llm/`）。
