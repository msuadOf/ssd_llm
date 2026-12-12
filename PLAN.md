# SSD-LLM (MFlashKV-MoE) 实施计划与标准化测试矩阵

> 系统架构与算法原理详见 [`DESIGN.md`](./DESIGN.md)，跨平台代码与云盘数据同步流程详见 [`WORKFLOW.md`](./WORKFLOW.md)。本文档仅聚焦 **工程工作包拆解（WP1～WP5）** 与 **标准化实验测试矩阵（T1～T6）**。

## 一、工程开发工作包（WP1 ～ WP5）

### WP1：零缺页内存隔离、`UMA-Direct` 零拷贝通道与分阶段微秒探针
- **目标模块**：`src/llama-mmap.cpp`、`src/llama-model-loader.cpp`、`src/llama-moe-slot.{h,cpp}`、`ggml/src/ggml-vulkan/ggml-vulkan.cpp`
- **实施内容**：
  1. macOS `--direct-io` 联动 `fcntl(fd, F_NOCACHE, 1)`；常驻前缀加载完成后对 `[moe_region_begin, file_size)` 执行 `unmap_fragment` 解除专家区全部虚拟映射，并对专家读取描述符应用 `POSIX_FADV_DONTNEED`。
  2. 将 `.dec` 槽位缓冲统一对齐至 **`16 KiB` 页边界**，增加活跃槽位 `mlock()` 锁页开关，内置 `getrusage` 解码期硬缺页统计。
  3. 打通跨平台 `UMA-Direct` 零拷贝直写通道：为 Vulkan `eIntegratedGpu` 集成显卡缓冲暴露主机可直写属性，解除 Linux/Android UMA 开启 `O_DIRECT` 时的暂存池拷贝限制，与 Apple Metal `MTLStorageModeShared` 统一走 `16 KiB` 对齐 `preadv` 直写 `.dec` 槽位。
  4. 实现 `LLAMA_MOE_PROFILE_STAGES=1` 微秒级分阶段时序与带宽探针，输出 `Model Compute`、`Exposed Selection & Sync Bubble`、`Exposed SSD Read Stall`（含排队延迟 $T_{\text{queue}}$ 与 `Read Stall %`）、`Hidden I/O`、逐层裕度 $T_{\text{slack}}$、重复读/废读字节及 `majflt_decode`。
- **验收标准**：解码期 `majflt_decode == 0`，专家区 VMA 映射字节 `== 0`，`UMA-Direct` 路径零 `stage_pool` 分配与零 `memcpy`。

### WP2：双范式 `commitS` 异步流水线、双水位分波次重叠与缓存策略升级
- **目标模块**：`src/llama-moe-slot.{h,cpp}`、`src/llama-graph.cpp`、`ggml/src/ggml-metal/`、`src/models/{qwen35moe,olmoe}.cpp`
- **实施内容**：
  1. 实现容量 ≥ 16 的无丢包环形前瞻队列与逐专家 `kInFlight` 槽位预订及在途 Join 去重机制。
  2. **独显 `Discrete-Staged` 路径**：`stream_compute` 在前瞻头后记录 `cudaEvent` 异步唤醒定槽器而不阻塞当前层 MoE 入流；`nvme_reader_pool` 与独立 `stream_h2d` 按**逐专家粒度**交错执行 `O_DIRECT pread` 与 `cudaMemcpyAsync`。
  3. **统一内存 `UMA-Direct` 路径**：实现 `CB-A (Att + LA)` 与 `CB-B (MoE)` 双命令缓冲流水提交（Split-Commit），唤醒 E-Core 线程并发执行零拷贝 `preadv`。
  4. **同层分波次与双水位事件门控**：常驻 `Shared Expert` 在 Attention 后无条件先行计算；路由专家按 `[Hit 排前 | Miss 排后]` 同步置换 `(permuted_slot_ids, permuted_weights)`，通过 `2*seq + 1` 与 `2*seq + 2` 双水位事件门控放行 `Routed Wave-A` 与 `Routed Wave-B`。
  5. 实现 **Prefill 尾部（32～64 Tokens）零 I/O 种子预热**、`LFU-Aging` 频次衰减替换、偏斜感知非均匀层配额 `LLAMA_MOE_LAYER_WINDOWS` 以及 `olmoe` / `qwen35moe` 跨 $S$ 层（默认 $S=2$）`probs_in` 承诺路由接线。
- **验收标准**：`pfskip == 0`，`dup_reads == 0`，`Wasted Prefetch == 0%`；开启 `Wave-A/B` 同步置换前后同输入 Logits 误差低于 $10^{-5}$，突发冷步（8 专家全缺失）无脏读、无 NaN。

### WP3：两阶段自蒸馏训练套件与 GGUF 无损拼装（`train/`）
- **目标模块**：`train/extract_calib.py`、`train/train_stage_a.py`、`train/cache_teacher_topk.py`、`train/train_stage_b.py`、`conversion/les/convert_les_gguf.py`
- **实施内容**：
  1. 100% 冻结主干与路由专家权重，实现 Stage A 单次前向全层并行路由 KL + Top-$k$ 蒸馏（支持 Linear 与轻量两层 MLP 路由头对比）。
  2. 实现离线 Teacher Top-128 稀疏输出概率缓存器与 Stage B 端到端输出 Logits 自蒸馏功能补偿训练。
  3. 扩展 `convert_les_gguf.py attach --span S`，支持将导出的 `la.gguf` 秒级无损拼入已有 `.les.gguf`。
- **验收标准**：先在 `OLMoE-1B-7B` 跑通端到端训练与拼装闭环，再完成 `Qwen3.6-35B-A3B` 训练，相对冻结原模型 WikiText-2 $\Delta\text{PPL} \le 1.5\%$。

### WP4：流水线时序剖析与跨度 / 层配额参数调优
- **实施内容**：运行 `T1～T4` 测试项，定量分析各层 $A_\ell$、$T_{\text{queue}}$、$T_{\text{ssd}}$、$T_{\text{h2d}}$ 与 $T_{\text{slack}}$ 分布，完成前瞻跨度 $S \in \{1, 2, 3\}$ 扫描与非均匀层窗口配额 $W_\ell$ 寻优。

### WP5：跨平台全矩阵消融实验与论文图表产出
- **实施内容**：在独显平台（Colab T4 / L4 / A100、RTX 4090 服务器）与统一内存平台（本地 Apple M4 24GB Metal、Vulkan UMA）上完成 `T1～T6` 全套内存预算梯度、上下文扩展、MTP 批量放大与下游精度评测，归档至 `MyDrive/ssd_llm/results/`。

## 二、标准化实验测试矩阵（T1 ～ T6）

后续实验统一固定默认评测上下文 `-c 4096`（上下文扩展实验除外），严格按以下 **6 大类、18 项指标** 采集结构化 CSV：

### T1. 存储底层、内存硬隔离与 UMA 带宽干扰微基准
- **T1.1 直通闪存裸延迟与并发扩展曲线**：在 `O_DIRECT`（Linux）与 `F_NOCACHE`（macOS M4）下，测试并发线程数 `nth = 1, 2, 4, 8` 读取单专家块（`1.69 MiB`）与连续合并块（`2..4` 专家）的 P50/P99 延迟（ms）、聚合有效带宽 $B_{\text{SSD}}$（GiB/s）及 CPU 占用率，对比 `mmap` 按需缺页延迟。
- **T1.2 UMA 共享内存带宽并发干扰度**：在 Apple M4（及 Vulkan UMA）上对比三种状态下纯 GPU MoE GEMV 算子耗时的膨胀比例 $\Delta T_{\text{MoE}}$：① 无后台 I/O（Solo 基准）；② 后台并发跑 `UMA-Direct` 零拷贝 `preadv`；③ 后台并发跑“暂存池读取 + `memcpy`”，量化零拷贝对共享 LPDDR 带宽与 SLC 的保护收益。
- **T1.3 零缺页、零 VMA 与零 Swap 审计**：记录解码全过程 `majflt_decode`（要求 `== 0`）、进程峰值物理内存 Footprint（校验 `2.0 / 3.0 / 4.0 GB` 预算上限）、流式专家区虚拟映射字节数（要求 `== 0`）及系统 `swapouts` 增量（要求 `== 0`）。

### T2. 前瞻跨度、特征提取点与两阶段自蒸馏精度测试
- **T2.1 逐层路由重合率（`Recall@k`）与谷底层分布**：对比 `1-M`（跨 1 层 pre-MoE）、`2-M`（跨 2 层 pre-MoE）、`3-M`（跨 3 层 pre-MoE）在“未重训 → Stage A（Linear vs MLP）→ Stage A+B”下的全层平均 `Recall@8` 与最差 5 个谷底层重合率。
- **T2.2 语言建模与下游任务精度恢复表**：在同一量化专家权重上对比 `Original (G0/B1)`、`Untrained Commit-2`、`Stage A Only`、`Stage A + Stage B` 的 WikiText-2 PPL、长文本检索准确率（4K–16K Needle / RULER 子集）及推理任务得分（HumanEval / GSM8K / MMLU 子集）。

### T3. 缓存替换、偏斜层配额与 Prefill 尾部预热测试
- **T3.1 Decode 前 30 步命中率爬坡曲线（`Hit-Rate Ramp`）**：对比 ① 进 Decode 清空窗口、② 静态高频专家表预热、③ **Prefill 尾部 $x \in \{16, 32, 64\}$ Tokens 零 I/O 种子提升** 的首步命中率（Step-1 Hit Rate）、前 20 步平均命中率与首步 TPOT 尖峰削减幅度。
- **T3.2 替换算法对比（`LRU` vs `LFU-Aging`）**：在相同槽位数（`W = 12, 16, 24, 32`）与长多轮对话/话题切换轨迹下，对比累计未命中次数与总物理读盘 GiB。
- **T3.3 均匀窗口 vs 偏斜感知非均匀配额 vs UMA 弹性 KV 借用**：固定总槽位预算（如 `960` 槽），对比各层最差未命中数（Worst-Layer Misses/step）、全局平均命中率及短上下文借用闲置 KV 内存的吞吐增益。

### T4. 流水线分阶段微秒级时序分解与重叠效率测试
横向对比 6 种调度模式：`B1 (No-Lookahead)`、`B2 (Spec-1 投机+修补)`、`B3 (Spec-2 投机+修补)`、`Intra-Only (仅同层分波次)`、`Commit-2 (仅跨 2 层承诺)`、`Ours (Commit-2 + 同层双水位分波次 + 预先定槽)`：
- **T4.1 单步四段堆叠时间分解（ms/step & 占比 %）**：拆分 `Model Compute`、`Exposed Selection & Sync Bubble`、`Exposed SSD Read Stall`（含 `Read Stall %`）与 `Other Runtime Overhead`。
- **T4.2 逐层可用窗口与拉取耗时裕度分布**：采集各层可用计算窗口 $A_\ell$、队列排队耗时 $T_{\text{queue}}(\ell)$、闪存读取耗时 $T_{\text{ssd}}(\ell)$、PCIe 上传耗时 $T_{\text{h2d}}(\ell)$（UMA 为 0）及净裕度 $T_{\text{slack}}(\ell)$ 的 P50/P99 分布。
- **T4.3 I/O 纯度与队列健康度指标**：统计总物理读盘量（GiB）、误预取废读占比（`Wasted Prefetch %`）、在途重复读次数（`dup_reads`）与队列繁忙丢包数（`pfskip`）。

### T5. 内存预算梯度、上下文扩展与原生 MTP 窗口倍增测试
- **T5.1 内存预算拐点曲线（`1.8 / 2.5 / 3.5 / 5.0 GB` vs `G0` 全常驻）**：测量稳态 Decode `tok/s`、TPOT P50/P90/P99 尾延迟、每百 Token 读盘量（GiB）以及相对 `G0` 全常驻的速度达成率（`% of G0`）。
- **T5.2 Prompt 上下文长度与 TTFT 扩展（`512 / 1K / 2K / 4K / 8K`）**：测量 Chunked LBA 合并顺序读 Prefill 的 `TTFT (s)`、平均合并段长（`avg_run`）与有效闪存带宽利用率。
- **T5.3 单 Token（`ubatch=1`）vs 原生 MTP 微批验证（`ubatch=4`）**：测量开启原生 MTP 后单步计算掩盖窗口 $A_\ell$ 的放大倍数、平均接受长度、`Read Stall %` 收敛幅度及等效输出 `tok/s` 增益。

### T6. 双硬件范式（`Discrete-Staged` vs `UMA-Direct`）跨平台对照
- **独显平台**：Google Colab T4 (15G) / L4 (22.5G) / A100 (40G 同卡 `G0` 对照) 与 RTX 4090 Linux 服务器（物理直通 PCIe 4.0 NVMe）。
- **统一内存平台**：本机 Apple M4 (24G UMA，Metal `UMA-Direct`：内置盘完成 `OLMoE-1B-7B` `G0` vs 受限预算同机对照，扩容/外接高速 NVMe 完成 `Qwen3.6-35B-A3B` 全套对照) 与 Vulkan `UMA-Direct` 集成显卡验证。
