# SSD-LLM (MFlashKV-MoE) 实施计划与标准化测试矩阵

> 系统架构、跨平台复用分层与双政权性能模型详见 [`DESIGN.md`](./DESIGN.md)，跨平台代码与云盘数据同步流程详见 [`WORKFLOW.md`](./WORKFLOW.md)。本文档仅聚焦 **工程工作包拆解（WP1～WP5）** 与 **标准化实验测试矩阵（T1～T6）**。

## 一、工程开发工作包（WP1 ～ WP5）

### WP1：共享内存硬隔离底座、`MoeTransportBackend` 窄接口抽象与分阶段微秒探针
- **目标模块**：`src/llama-mmap.cpp`、`src/llama-model-loader.cpp`、`src/llama-moe-slot.{h,cpp}`、`ggml/src/ggml-vulkan/ggml-vulkan.cpp`
- **实施内容**：
  1. **跨平台统一对齐与零虚拟映射**：常驻前缀加载完成后对 `[moe_region_begin, file_size)` 统一执行 `unmap_fragment` 解除专家区全部虚拟映射；全平台 `.dec` 槽位缓冲统一采用 **`16 KiB` 页边界对齐**，支持 `mlock()` 锁页防换出，内置 `getrusage` 解码期硬缺页统计；Linux 开启 `O_DIRECT` + `POSIX_FADV_DONTNEED`，macOS 开启 `fcntl(fd, F_NOCACHE, 1)`。
  2. **重构 `MoeSlotCore` 共享层与 `MoeTransportBackend` 平台特化层**：将平台无关的槽位四态机、缓存表、前瞻队列与探针抽入 `MoeSlotCore`（约 85%～90% 代码共享）；通过 4 个窄接口（`alloc_slot_buffer`、`capture_lookahead_async`、`submit_expert_fetch`、`encode_wave_wait`）隔离 CUDA `Discrete-Staged` 与 Metal/Vulkan `UMA-Direct` 传输实现（修复 Vulkan `eIntegratedGpu` 主机直写属性与 Linux/Android UMA `O_DIRECT` 零拷贝 `preadv` 通路）。
  3. **统一分阶段微秒探针（`LLAMA_MOE_PROFILE_STAGES=1`）**：输出 `Model Compute`、`Exposed Selection & Sync Bubble`、`Exposed SSD Read Stall`（含排队延迟 $T_{\text{queue}}$ 与 `Read Stall %`）、`Hidden I/O`、逐层计算—I/O 重叠比 $\rho_\ell = A_\ell / T_{\text{fetch}}(\ell)$、净裕度 $T_{\text{slack}}$、重复读/废读字节及 `majflt_decode`。
- **验收标准**：解码期 `majflt_decode == 0`，专家区 VMA 映射字节 `== 0`，`UMA-Direct` 路径零 `stage_pool` 分配与零 `memcpy`。

### WP2：共享 `commitS` 调度核心与双硬件特化异步流水线实现
- **目标模块**：`src/llama-moe-slot.{h,cpp}`、`src/llama-graph.cpp`、`ggml/src/ggml-metal/`、`src/models/{qwen35moe,olmoe}.cpp`
- **实施内容**：
  1. **共享核心调度（`MoeSlotCore`，4090 与 UMA 完全共用）**：实现容量 ≥ 16 无锁环形前瞻队列、逐专家 `kInFlight` 槽位预订与在途 Join 去重、**Prefill 尾部（32～64 Tokens）零 I/O 种子预热**、`LFU-Aging` 频次衰减替换、偏斜感知非均匀层配额 `LLAMA_MOE_LAYER_WINDOWS` 以及 `olmoe` / `qwen35moe` 跨 $S$ 层（默认 $S=2$）`probs_in` 承诺路由图接线。
  2. **共享同层分波次框架与平台自适应开关（`LLAMA_MOE_MATMUL_SPLIT=K_B`）**：常驻 `Shared Expert` 在 Attention 后无条件先行计算；路由专家按 `[Hit 排前 | Miss 排后]` 同步置换 `(permuted_slot_ids, permuted_weights)`，统一绑定 `2*seq + 1` 与 `2*seq + 2` 双水位门控（支持 UMA 默认 `K_B = 3` 拆波次、高算力独显可设 `K_B = 0` 合批满宽执行）。
  3. **独显特化适配器（`Discrete-Staged`）**：同流 `cudaEventRecord` 非阻塞取回前瞻 Top-$k$，`nvme_reader_pool` 与独立高优先级 `stream_h2d` 按**逐专家粒度**交错执行 `O_DIRECT pread` 与 `cudaMemcpyAsync`，消费侧通过 `cudaStreamWaitEvent` 门控。
  4. **统一内存特化适配器（`UMA-Direct`）**：实现 `CB-A (Att + LA)` 与 `CB-B (MoE)` 双命令缓冲流水提交（Split-Commit），唤醒 E-Core 线程执行 `16 KiB` 零拷贝 `preadv`，消费侧通过 `MTLSharedEvent` / Timeline Semaphore 在 GPU 命令前端门控。
- **验收标准**：`pfskip == 0`，`dup_reads == 0`，`Wasted Prefetch == 0%`；开启 `Wave-A/B` 同步置换前后同输入 Logits 误差低于 $10^{-5}$，突发冷步（8 专家全缺失）无脏读、无 NaN。

### WP3：两阶段自蒸馏训练套件与 GGUF 无损拼装（`train/`）
- **目标模块**：`train/la_heads.py`、`train/extract_calib.py`、`train/train_stage_a.py`、`train/cache_teacher_topk.py`、`train/train_stage_b.py`、`train/export_la_gguf.py`、`tools/moe/convert_les_gguf.py`
- **实施内容**：
  1. 100% 冻结主干与路由专家权重，实现 Stage A 单次前向全层并行路由 KL + Top-$k$ 蒸馏（支持 Linear 与轻量两层 MLP 路由头对比）。
  2. 实现离线 Teacher Top-128 稀疏输出概率缓存器与 Stage B 端到端输出 Logits 自蒸馏功能补偿训练。
  3. 扩展 `convert_les_gguf.py attach --span S`，导出的 `la.gguf` 跨 CUDA / Metal / Vulkan 全后端通用拼装。
- **验收标准**：先在 `OLMoE-1B-7B` 跑通闭环，再在 4090 / Colab A100 完成 `Qwen3.6-35B-A3B` 训练，相对冻结原模型 WikiText-2 $\Delta\text{PPL} \le 1.5\%$。

### WP4：双政权流水线时序剖析与平台自适应参数调优
- **实施内容**：在 RTX 4090（$\rho_\ell < 1$ 带宽受限政权）与 Apple M4（$\rho_\ell \ge 1$ 计算掩盖均衡政权）上分别运行 `T1～T4`，校准各自最优前瞻跨度 $S$、拆波次宽度 $K_B \in \{0, 2, 3, 4\}$ 与非均匀层配额 $W_\ell$。

### WP5：跨平台全矩阵消融实验与论文图表产出
- **实施内容**：在独显平台（RTX 4090 服务器、Colab T4 / L4 / A100）与统一内存平台（本地 Apple M4 24GB Metal、Vulkan UMA）完成 `T1～T6` 全套消融实验并归档至 `MyDrive/ssd_llm/results/`。

## 二、标准化实验测试矩阵（T1 ～ T6）

后续实验统一固定默认评测上下文 `-c 4096`（上下文扩展实验除外），严格按以下 **6 大类、19 项指标** 采集结构化 CSV：

### T1. 存储底层、内存硬隔离与 UMA 带宽干扰微基准
- **T1.1 直通闪存裸延迟与并发扩展曲线**：在 `O_DIRECT`（Linux 4090 / Colab）与 `F_NOCACHE`（macOS M4）下，测试并发线程数 `nth = 1, 2, 4, 8` 读取单专家块（`1.69 MiB`）与连续合并块（`2..4` 专家）的 P50/P99 延迟（ms）、聚合有效带宽 $B_{\text{SSD}}$（GiB/s）及 CPU 占用率，对比 `mmap` 按需缺页延迟。
- **T1.2 UMA 共享内存带宽并发干扰度**：在 Apple M4（及 Vulkan UMA）上对比三种状态下纯 GPU MoE GEMV 算子耗时的膨胀比例 $\Delta T_{\text{MoE}}$：① 无后台 I/O（Solo 基准）；② 后台并发跑 `UMA-Direct` 零拷贝 `preadv`；③ 后台并发跑“暂存池读取 + `memcpy`”，并与 RTX 4090 独立显存总线无争用特性做对照。
- **T1.3 零缺页、零 VMA 与零 Swap 审计**：记录解码全过程 `majflt_decode`（要求 `== 0`）、进程峰值物理内存 Footprint（校验 `2.0 / 3.0 / 4.0 GB` 预算上限）、流式专家区虚拟映射字节数（要求 `== 0`）及系统 `swapouts` 增量（要求 `== 0`）。

### T2. 前瞻跨度、特征提取点与两阶段自蒸馏精度测试
- **T2.1 逐层路由重合率（`Recall@k`）与谷底层分布**：对比 `1-M`、`2-M`、`3-M` 在“未重训 → Stage A（Linear vs MLP）→ Stage A+B”下的全层平均 `Recall@8` 与最差 5 个谷底层重合率。
- **T2.2 语言建模与下游任务精度恢复表**：在同一量化专家权重上对比 `Original (G0/B1)`、`Untrained Commit-2`、`Stage A Only`、`Stage A + Stage B` 的 WikiText-2 PPL、长文本检索准确率（4K–16K Needle / RULER 子集）及推理任务得分（HumanEval / GSM8K / MMLU 子集）。

### T3. 缓存替换、偏斜层配额与 Prefill 尾部预热测试
- **T3.1 Decode 前 30 步命中率爬坡曲线（`Hit-Rate Ramp`）**：对比 ① 进 Decode 清空窗口、② 静态高频专家表预热、③ **Prefill 尾部 $x \in \{16, 32, 64\}$ Tokens 零 I/O 种子提升** 的首步命中率、前 20 步平均命中率与首步 TPOT 尖峰削减幅度。
- **T3.2 替换算法对比（`LRU` vs `LFU-Aging`）**：在相同槽位数（`W = 12, 16, 24, 32`）与长多轮对话/话题切换轨迹下，对比累计未命中次数与总物理读盘 GiB。
- **T3.3 均匀窗口 vs 偏斜感知非均匀配额 vs UMA 弹性 KV 借用**：固定总槽位预算（如 `960` 槽），对比各层最差未命中数（Worst-Layer Misses/step）、全局平均命中率及短上下文借用闲置 KV 内存的吞吐增益。

### T4. 流水线分阶段微秒级时序分解与重叠效率测试
横向对比 6 种调度模式：`B1 (No-Lookahead)`、`B2 (Spec-1 投机+修补)`、`B3 (Spec-2 投机+修补)`、`Intra-Only (仅同层分波次)`、`Commit-2 (仅跨 2 层承诺)`、`Ours (Commit-2 + 同层双水位分波次 + 预先定槽)`：
- **T4.1 单步四段堆叠时间分解（ms/step & 占比 %）**：拆分 `Model Compute`、`Exposed Selection & Sync Bubble`、`Exposed SSD Read Stall`（含 `Read Stall %`）与 `Other Runtime Overhead`。
- **T4.2 逐层可用窗口与拉取耗时裕度分布**：采集各层可用计算窗口 $A_\ell$、重叠比 $\rho_\ell$、队列排队耗时 $T_{\text{queue}}(\ell)$、闪存读取耗时 $T_{\text{ssd}}(\ell)$、PCIe 上传耗时 $T_{\text{h2d}}(\ell)$（UMA 为 0）及净裕度 $T_{\text{slack}}(\ell)$ 的 P50/P99 分布。
- **T4.3 I/O 纯度与队列健康度指标**：统计总物理读盘量（GiB）、误预取废读占比（`Wasted Prefetch %`）、在途重复读次数（`dup_reads`）与队列繁忙丢包数（`pfskip`）。

### T5. 内存预算梯度、上下文扩展与原生 MTP 窗口倍增测试
- **T5.1 内存预算拐点曲线（`1.8 / 2.5 / 3.5 / 5.0 GB` vs `G0` 全常驻）**：测量稳态 Decode `tok/s`、TPOT P50/P90/P99 尾延迟、每百 Token 读盘量（GiB）以及相对 `G0` 全常驻的速度达成率（`% of G0`）。
- **T5.2 Prompt 上下文长度与 TTFT 扩展（`512 / 1K / 2K / 4K / 8K`）**：测量 Chunked LBA 合并顺序读 Prefill 的 `TTFT (s)`、平均合并段长（`avg_run`）与有效闪存带宽利用率。
- **T5.3 单 Token（`ubatch=1`）vs 原生 MTP 微批验证（`ubatch=4`）**：测量开启原生 MTP 后单步计算掩盖窗口 $A_\ell$ 的放大倍数、平均接受长度、`Read Stall %` 收敛幅度及等效输出 `tok/s` 增益。

### T6. 双硬件政权（`Discrete-Staged` 4090/Colab vs `UMA-Direct` M4/Vulkan）逐项消融敏感度对比
- **T6.1 跨政权优化项弹性对照表（RTX 4090 $\rho_\ell < 1$ vs Apple M4 $\rho_\ell \ge 1$）**：在同一模型与相同槽位预算下，逐一开启 `+commit2`、`+LFU-Aging & Tail-Seed`、`+pread∥H2D / UMA-Direct preadv`、`+Wave-A/B (扫描 K_B=0,3)`、`+Native MTP`，定量对比各项技术在“强闪存带宽受限独显”与“计算掩盖均衡共享总线 UMA”上的真实收益曲线与最优参数组合。
- **T6.2 多档独显与 UMA 覆盖测试**：覆盖 RTX 4090（高速算力 + 本地 PCIe 4.0 NVMe）、Colab T4 / L4 / A100（云端不同显存带宽与磁盘比值）及 Apple M4 Metal / 集成显卡 Vulkan `UMA-Direct`。
