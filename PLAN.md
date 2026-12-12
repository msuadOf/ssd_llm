# MFlashKV-MoE (SSD-LLM) 实施计划与标准化测试矩阵（PLAN.md v3.1）

> 本文档与 [`DESIGN.md`](./DESIGN.md)（v3.1）配套，融合对 `MFlashKV`（arXiv:2612.09588）、`TurboFieldfare`、`InferSSD` 及 `ggml` 调度器源码的形式化排雷修正，明确 **WP1 ～ WP5 工程开发路线** 与 **T1 ～ T6 全维度测试对照清单**。

## 一、五个工程工作包（WP1 ～ WP5）

### WP1：零缺页防 Swap 硬化 + `UMA-Direct` 零拷贝通道 + 微秒级全阶段探针
1. **三层内存隔离硬化**：
   - `src/llama-mmap.cpp` & `src/llama-model-loader.cpp`：macOS `--direct-io` 联动 `llama_file` `F_NOCACHE=1`；加载完常驻前缀后对 `[moe_region_begin, file_size)` 调用 `unmap_fragment` 彻底解除专家区虚拟映射，并对专家 fd 施加 `POSIX_FADV_DONTNEED`；
   - `src/llama-moe-slot.cpp`：槽位内存统一按 **`16 KiB` 页边界对齐**（同时满足 4K Linux/Android `O_DIRECT` 与 16K Apple Silicon 页边界），支持 `mlock()` 锁页防 Swap，并用 `getrusage` 自动校验解码期 `majflt_decode == 0`。
2. **`UMA-Direct` 跨平台统一零拷贝修补**：
   - 识别 Apple Metal UMA 与 Vulkan `eIntegratedGpu` UMA（修复 `ggml-vulkan` UMA 缓冲被误判为非主机缓冲导致的 LPDDR5X→LPDDR5X 假独显双倍拷贝，以及 `llama-moe-slot.cpp:1846` 在 Linux/Android UMA 开启 `O_DIRECT` 时退回 `stage_pool + memcpy` 的缺陷），统一走 `16 KiB` 对齐直写 GPU 槽位 `preadv`。
3. **对标 MFlashKV 图 14/15/16 的微秒级时序与带宽探针（`LLAMA_MOE_PROFILE_STAGES=1`）**：
   - 精确拆分 `Model Compute`、`Exposed Selection / Sync Bubble`、`Exposed SSD Read Stall`（含跨层队列排队延迟 $T_{\text{queue}}$、`T_stall_waveA + T_stall_waveB` 与 `Read Stall %`）、`Hidden I/O`、每层 `T_slack`、重复读/废读字节及 `majflt_decode`，固定默认评测上下文 `-c 4096`。

### WP2：双范式无气泡 `commitS` 流水线 + 双水位安全 Wave-A/B + Prefill 尾部预热 + LFU-Aging
1. **双窗口正交无锁死前端与逐专家微流水（消除 4 类调度气泡）**：
   - 容量 16 无丢包环形预取队列（`pfskip = 0`）+ 逐专家 `kInFlight` 预订槽位与在途 Join（`dup_reads = 0`），显式处理稳态跨层 I/O 队列接力 $t_{\text{io\_start}}(\ell) = \max(t_{\text{enq}}(\ell), t_{\text{io\_end}}(\ell-1))$；
   - **独显路径（`Discrete-Staged`）**：`stream_compute` 在 `LA` 后记录 `cudaEvent ev_la` 而不阻塞 `L-2 MoE` 提交；`nvme_reader_pool` 每读完 **1 个专家**立即推入 `h2d_queue` 由独立 `stream_h2d` 并发 `cudaMemcpyAsync`（逐专家 `pread/H2D` 微流水，将整层拉取耗时从 $m_\ell(t_{\text{ssd}}+t_{\text{h2d}})$ 压缩至 $m_\ell t_{\text{ssd}} + t_{\text{h2d}}$）；
   - **统一内存路径（`UMA-Direct`）**：采用 **双命令缓冲流水提交（Split-Commit Pipelining）**——`CB_A(L-2 Att + LA)` 触发 `MTLSharedEvent / VkSemaphore` 后立即 `commit`（绝不 `waitUntilCompleted`），`CB_B(L-2 MoE)` 紧随预提交进同一硬件队列，唤醒 E-Core 在 `~2 µs` 内发射零拷贝 `preadv`，吃满 99% `L-2 MoE` 掩盖窗。
2. **同步权重置换 + 双水位单调事件门控两波次重叠（`Shared` 零等待 $\to$ `Wave-A` 水位 `2*seq+1` $\to$ `Wave-B` 水位 `2*seq+2`）**：
   - 升级 `llama-moe-slot.cpp` 与 `build_moe_ffn`：常驻 **Shared Expert** 在 `L Att` 后绝对零等待先行计算；路由专家按 `[Hit 排前 | Miss 排后]` **同步重排 `(permuted_slot_ids[8], permuted_weights[8])`** 严防门控权重错位；
   - 引入双水位事件门控：稳态 $n_{\text{miss}} \le K_B$ 时规划期直接置 `2*seq+1` 实现 `Routed Wave-A` 零等待；突发冷步 $n_{\text{miss}} > K_B$ 时 I/O 池优先读完溢出到 `Wave-A` 的缺失专家再推进 `2*seq+1`，100% 根除固定切分下的 DMA 脏读竞态。
3. **Prefill 尾部零 I/O 种子预热（消除前 20 步冷启动悬崖）+ LFU-Aging 缓存与偏斜配额**：
   - 在 Prefill 末尾 $x=32..64$ 个 Token 结束切换至 Decode 时，不再盲目把 `.dec` 清成空表，而是将 Prefill 尾部高频专家从内存中的 Prefill Bank 零 I/O 提升至 `.dec` 窗口；
   - 实现 `LFU-Aging`（频次 + 衰减 + 预订世代保护）替换策略与基于实测未命中分布的非均匀层配额生成器（重点保护无前驱的 `L0, L1` 与浅层谷底）。
4. **跨 $S$ 层（默认 $S=2$，支持 $1..4$）`probs_in` 承诺路由接线**：首发打通 `qwen35moe`（含第 40 层原生 MTP 微批验证通路）与快速闭环小模型 `olmoe`。

### WP3：两阶段自蒸馏重训练与 GGUF 1 分钟无损缝合（`train/`）
- Stage A（单次前向全层并行 $\text{sg}(x_{\ell-S}^{\text{pre-MoE}})$ 路由 KL + Top-$k$ 蒸馏）+ Stage B（离线缓存 Teacher Top-128 稀疏输出概率的端到端功能补偿自蒸馏，100% 冻结专家权重），导出 `la2.gguf` 通过 `convert_les_gguf.py attach` 拼回原 `.les.gguf`，权重与检查点统一持久化至云盘 `MyDrive/ssd_llm/`。

### WP4 & WP5：基于 T1～T6 标准化测试项的全量剖析、跨度/配额调优与论文实验矩阵

---

## 二、标准化测试项与对照指标全表（T1 ～ T6，实验执行核对单）

后续每一轮实验均严格对照以下 **6 大类、18 项具体测试指标** 采集 CSV 与图表，确保所有设计决策均有定量数据支撑：

### T1. 存储底层、内存硬隔离与 UMA 带宽干扰微基准（对标 MFlashKV Table 1, Fig. 3, Fig. 16）
- **T1.1 直通闪存裸延迟与并发扩展曲线**：在 `O_DIRECT`（Linux）与 `F_NOCACHE`（macOS M4）下，测试并发线程数 `nth = 1, 2, 4, 8` 读取单专家块（`1.69 MiB`）与连续合并块（`2..4` 专家）的 P50/P99 延迟（ms）、聚合有效带宽 $B_{\text{SSD}}$（GiB/s）及 CPU 核占用率，对比 `mmap` 按需缺页延迟。
- **T1.2 UMA 共享内存带宽与 SLC 并发干扰度测试**：在 Apple M4（及 Vulkan UMA）上对比三种并发状态下纯 GPU MoE GEMV 算子耗时的膨胀比例 $\Delta T_{\text{MoE}}$：① 无后台 I/O（Solo 基准）；② 后台并发跑 `UMA-Direct` 零拷贝 `preadv`；③ 后台并发跑“先读暂存池再 `memcpy`”（模拟当前未优化的假独显路径），定量证明零拷贝对共享 LPDDR5X 带宽的保护效果。
- **T1.3 零缺页、零 VMA 泄漏与零 Swap 审计**：记录解码全过程的 `getrusage` 硬缺页增量 `majflt_decode`（必须 `== 0`）、进程峰值物理内存 Footprint（严格验证 `≤ 2.0 / 3.0 / 4.0 GB` 红线）、虚拟地址空间专家区映射字节数（`== 0`）以及系统 `swapouts` 增量（`== 0`）。

### T2. 前瞻跨度、提取点与两阶段自蒸馏算法精度测试（对标 MFlashKV Fig. 5, Tables 4–6）
- **T2.1 逐层路由重合率（`Recall@k`）与谷底层 CDF 分布**：对比提取点 `1-M`（跨 1 层 pre-MoE）、`2-M`（跨 2 层 pre-MoE）、`3-M`（跨 3 层 pre-MoE）在“未重训 → Stage A（Linear vs 浅层 MLP）→ Stage A+B”下的全层平均 `Recall@8` 与最差 5 个谷底层（如 `L1, L2, L38`）命中率。
- **T2.2 语言建模与下游任务精度恢复表**：在同一量化专家字节上对比 `Original (G0/B1)`、`Untrained Commit-2`、`Stage A Only`、`Stage A + Stage B (输出 Logits 自蒸馏)` 的 WikiText-2 PPL、长文本检索准确率（4K–16K Needle / RULER 子集）及代码/数学推理得分（HumanEval / GSM8K / MMLU 子集）。

### T3. 缓存策略、层间偏斜配额与 Prefill 尾部预热测试（对标 MFlashKV Figs. 10–11 & TurboFieldfare）
- **T3.1 Decode 第 1～30 步命中率爬坡曲线（`Hit-Rate Ramp`）**：对比 ① 进 Decode 清空窗口（现基线）、② 静态高频专家表预热、③ **Prefill 尾部 $x \in \{16, 32, 64\}$ Tokens 零 I/O 种子提升** 在第 1 步（Step-1 Hit Rate）与前 20 步的平均命中率及首步 TPOT 尖峰削减量。
- **T3.2 替换算法对比（`LRU` vs `LFU-Aging`）**：在相同槽位数（`W = 12, 16, 24, 32`）和长多轮/话题切换对话轨迹下，对比累计未命中次数与总读盘 GiB。
- **T3.3 均匀窗口 vs 偏斜感知非均匀配额 vs UMA 弹性 KV-槽位借用**：固定总显存预算（如 `960` 总槽位），对比各层的**最差层未命中数（Worst-Layer Misses/step）**、平均命中率以及短上下文借用闲置 KV 内存时的额外吞吐增益。

### T4. 流水线分阶段微秒级时序分解与重叠效率测试（对标 MFlashKV Fig. 14(c), Fig. 15, Fig. 16(b-c)）
横向对比 6 种调度模式：`B1 (No-Lookahead)`、`B2 (Janus d=1 投机+修补)`、`B3 (Janus d=2 投机+修补)`、`Intra-Only (0.5层同层 Wave-A/B)`、`Commit-2 (仅跨2层承诺)`、`Ours (Commit-2 + Wave-A/B + 预先定槽)`：
- **T4.1 单步四段堆叠时间分解（ms/step & 占比 %，对标 MFlashKV Fig. 15(a-b)）**：
  1. `Model Compute`（纯 GPU Attention + Shared/Routed MoE 有效计算时间）；
  2. `Exposed Selection & Sync Bubble`（暴露在关键路径的路由/CPU-GPU 命令队列同步气泡）；
  3. `Exposed SSD Read Stall`（暴露在关键路径的等待读盘停顿 `ms/step` 与 **`Read Stall %`**，对标 MFlashKV Fig. 13(f)/15(c)）；
  4. `Other Runtime Overhead`。
- **T4.2 可用掩盖窗口 vs 实际拉取耗时逐层裕度图（对标 MFlashKV Fig. 14(c)）**：统计各层可用计算窗口 $A_\ell$、队列积压 $T_{\text{queue}}(\ell)$、纯读盘 $T_{\text{ssd}}(\ell)$、H2D 上传 $T_{\text{h2d}}(\ell)$（UMA 为 0）与净富余裕度 $T_{\text{slack}}(\ell) = A_\ell - T_{\text{fetch}}(\ell)$ 的 P50/P99 分布。
- **T4.3 I/O 纯度与无损队列指标**：记录总读盘量（GiB）、误预取废读占比（`Wasted Prefetch %`，`commit` 下应为 `0%`）、在途重复读次数（`Duplicate Reads`，应为 `0`）与繁忙丢包数（`pfskip`，应为 `0`）。

### T5. 内存预算梯度、上下文扩展与原生 MTP 窗口倍增测试（对标 MFlashKV Figs. 13–14）
- **T5.1 内存预算拐点曲线（`1.8 GB / 2.5 GB / 3.5 GB / 5.0 GB` vs `G0` 全常驻）**：测量稳态 Decode `tok/s`、**TPOT P50 / P90 / P99 尾延迟**、每百 Token 物理读盘量（GiB）以及相对于 `G0` 全常驻的速度达成率（`% of G0`）。
- **T5.2 Prompt 上下文长度与 TTFT 扩展（`512 / 1K / 2K / 4K / 8K`）**：测量 Chunked LBA 合并顺序读 Prefill 的 `TTFT (s)`、平均合并段长（`avg_run`）与有效 I/O 带宽利用率。
- **T5.3 单 Token（`ubatch=1`）vs 原生 MTP 草稿验证（`ubatch=4`）流水线政权切换实验**：测量开启原生 MTP 后，单步计算窗口 $A_\ell$ 的放大倍数、接受率（Accepted Tokens/step）、`Read Stall %` 向 `< 2%` 收敛的过程及等效输出 `tok/s` 倍增幅度。

### T6. 双硬件范式（`Discrete-Staged` 独显 vs `UMA-Direct` 统一内存）跨平台对照
- **独显平台**：Google Colab T4 (15G 显存墙突破) / L4 (22.5G 主力剖析) / A100 (40G 同卡 `G0` 天花板对照) + RTX 4090 服务器（物理直通 PCIe 4.0 NVMe）；
- **统一内存（UMA）平台**：本机 Apple M4 (24G UMA，Metal `UMA-Direct`：内置 SSD 先跑 `4.1 GiB` `OLMoE-1B-7B` 全套 `G0` vs 受限预算同机对照，外接/腾出空间跑 `Qwen3.6-35B-A3B`) + Vulkan `UMA-Direct` 零拷贝通道验证。
