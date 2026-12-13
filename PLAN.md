# SSD-LLM (MFlashKV-MoE) 双流直通 SSD 实施计划与长上下文对照/消融实验矩阵（v3）

> 系统总体架构、“高频小头常驻、稀疏双大头落盘”第一性原理以及 EDF 三级切片抢占流水线详见 [`DESIGN.md`](./DESIGN.md)，跨平台代码与云盘协同规范详见 [`WORKFLOW.md`](./WORKFLOW.md)。本文档聚焦 **双流直通 SSD 工程工作包（WP1～WP6）** 与 **`100k～200k` 长上下文对照及六维消融实验方案（C1～C5 & A1～A6）**。

## 一、工程开发工作包（WP1 ～ WP6）

### WP1（已完成）：MoE 零缺页内存硬隔离、`MoeTransportBackend` 与两阶段自蒸馏基座
- 已完成 `.les.gguf` `16 KiB` 专家连续打包、专家区 `0 VMA` 解除映射、`UmaDirectTransport` / `DiscreteStagedTransport`、跨 2 层 `Commit-2` 承诺路由、`OLMoE-1B-7B` 与 `Qwen3.6-35B-A3B` 两阶段自蒸馏及 Apple M4 真 NVMe SSD `1k/8k/50k` 冷热实测。

### WP2（已完成）：MFlashKV 直通 SSD 存储引擎、`O(1)` 物理活跃窗口与 SSD 前缀会话持久化（`src/llama-kv-ssd.{h,cpp}`）
- **目标模块**：`src/llama-kv-ssd.{h,cpp}`、`src/llama-kv-cache.{h,cpp}`、`src/CMakeLists.txt`
- **实施内容**：
  1. **耦合式 `16 KiB` 对齐页引擎（`KvPage16K` & `kv_arena.bin`）**：按 $B_{\text{tok}}$（默认 `16`，`4` 的整数倍）将同块 `[K_subplane | V_subplane]` 紧致打包为 `16 KiB` 整数倍对齐页；Linux 开启 `O_DIRECT`，macOS 开启 `fcntl(fd, F_NOCACHE, 1)`，零 `mmap` VMA 占用，支持临时 Arena 自动清理或 `LLAMA_KV_SSD_KEEP_ARENA=1` 跨会话持久复用。
  2. **逻辑上下文与物理活跃窗口解耦**：在 `LLAMA_KV_SSD=1` 下，`llama_kv_cache` 保留逻辑 `n_ctx`（支持 `100k～262k`）的序列位置追踪，但设备侧每层仅分配固定大小 $N_{\text{phys}} = (M_{\text{sink}} + k_b)B_{\text{tok}} + N_{\text{tail\_stage}}$ 的活跃 K/V 缓冲并强制 `v_trans = false`，保持共享 `self_kq_mask` 跨层恒等不变式与 `100%` 静态图复用。
  3. **常驻 `4:1 Softmax-Pooled` 低比特索引器与 ARM NEON INT8 点积（`ResidentKvIndex`）**：对每 `4` 个连续封口 Token 计算查询探针加权 Softmax 池化，按 `INT8 + FP16 Scale` 驻留内存，`select_topk_blocks` 采用 `q_win=8` 对称 INT8 预量化与 ARM NEON `vmull_s8 / vpadalq_s16` SIMD 加速，并提供 `softmax_pool`、`avg_pool`、`recency_only` 三种运行时检索模式开关。
  4. **跨层单一全局精确 LRU 槽位池（`GlobalExactLruKvPool`）、原位槽位标签与 `state_write / state_read` 前缀快照**：实现 `mlock()` 锁页的跨层共享精确 LRU 页池及设备窗口块标签原位复用（命中上一步已装载块时 **0 拷贝**），并接入 `llama_kv_cache` 会话序列化钩子，实现历史 KV 原地驻留 SSD + `O(1)` 紧凑快照毫秒级恢复（`8k` 恢复仅需 `26.2 ms`）。

### WP3（已完成）：同源跨 2 层双路前瞻、奇偶层乒乓双缓冲 Prefill、延迟双门控与 EDF 切片抢占调度
- **目标模块**：`src/llama-kv-ssd.{h,cpp}`、`src/llama-moe-slot.{h,cpp}`、`src/llama-graph.{h,cpp}`、`src/models/{qwen35moe,olmoe}.cpp`
- **实施内容**：
  1. **静态高频热专家常驻钉死（`LLAMA_MOE_PIN_HOT`）**：在 `llama_moe_slot_runtime` 中增加 `slot_pinned` 不可驱逐位，支持将预热表或校准 Top-$M$ 高频骨干专家永久钉死在 `.dec` 槽位。
  2. **跨模块 EDF 三级仲裁器与 `256 KiB` 专家 DMA 切片（`llama_ssd_io_arbiter`）**：建立 `P0`（`16 KiB` 缺失 KV 块读）> `P1`（`256 KiB` 切片式 MoE 专家读）> `P2`（封口 `16 KiB` KV 尾页顺序追加写）三级调度；`MoE` 读盘器在每个 `256 KiB` 切片边界检测 `P0` 队列并主动礼让抢占，统计 `hol_preempts`。
  3. **同源 $x_{\ell-2}^{\text{pre-MoE}}$ KV 前瞻与 `build_attn` 延迟门控**：在 $\ell - S$ 层利用常驻稠密小头参数提前重构第 $\ell$ 层查询探针并发起 `P0` 异步预取；在 `build_attn` 完成 `QKV + RoPE + cpy_k/cpy_v` 后、`build_attn_mha` 执行前插入 `Gate-KV` 同步与活跃槽位拼装节点。
  4. **大微批奇偶层乒乓双缓冲 Prefill（`LLAMA_MOE_PREFILL_PINGPONG`）与双流尾部协同预热（Dual Tail Seeding）**：放开 `-ub 4096~8192` 微批上限，偶数层绑定 Bank 0、奇数层绑定 Bank 1，在 Layer $\ell$ GPU 执行期间并发预取 Layer $\ell+1$ 全量专家（`L1..L15` 零等盘阻塞），配合非输出微批旁路 CPU 图屏障与内存原位 `Region 1` 维护，将 `OLMoE` 全新 `8k` 直通 TTFT 从 `30.22 s` 压入 **`9.80 s`**；末尾 `64 / 128` Token 自动完成双流种槽预热。

### WP4（已完成）：全维度微秒级双流探针与参数化四态冷热/消融评测套件
- **目标模块**：`scripts/bench_dual_ssd_ablation.py`、`src/llama-kv-ssd.cpp`、`src/llama-moe-slot.cpp`
- **实施内容**：
  1. 输出统一可机读探针指标：`kv_hits`、`kv_pool_hits`、`kv_inflight_joins`、`kv_sync_miss`、`kv_wait_us`、`kv_pread_ms`、`kv_pwrite_ms`、`kv_read_mib`、`kv_write_mib`、`hol_preempts`、`resident_kv_mib`、`arena_ssd_mib`、`moe_wait_a_us`、`majflt_decode`。
  2. 完成全 CLI 参数化长上下文对照与消融评测脚本 `scripts/bench_dual_ssd_ablation.py`，支持 `equiv`、`control`、`cold_warm`（含 `cold / warm_slot / warm_os / warm_prefix` 四态）与 `A1～A6` 消融套件一键运行及临时 `ssd_arena` 自动清理。

### WP5（已完成 Apple M4 本地闭环）& WP6（待扩展 Colab L4/A100 `100k～200k`）：双平台实测闭环
- **已验证本地里程碑（WP5，Apple M4 24 GiB UMA + 内置 NVMe SSD，`OLMoE-1B-7B`）**：
  - `E0` 数值等价 `100%` 逐字一致（`majflt_decode = 0`）；全新 `8k` 零复用直通稳态 **`TTFT = 9,804.3 ms`（`9.80 s`，`835.5 tok/s`，反超 `C1_FullRAM`）**；SSD 前缀预热 `warm_prefix` **`TTFT = 1,500.8 ms`（`1.50 s`，反超 `C3/C4` 并省 `1.99 GiB` 内存）**；证实 24 GiB UMA 下关闭 `F_NOCACHE`（`warm_os`）会因 OS 页缓存挤压 Metal Wired Buffers 导致全策略退化 `+53%～+85%`；完成 `32k` `32x` 物理窗口压缩、`A1` EDF `5.23x` `KV_wait` 削减与 `A2` `Commit-2` `2.12x` 冷解码加速验证。
- **远程长上下文主模型分工（WP6，`Qwen3.6-35B-A3B`，原生 `n_ctx_train = 262,144`）**：
  - 在配备大容量高速本地 NVMe SSD 的 Colab L4/A100 或远程 Linux 服务器上，运行 `Qwen3.6-35B-A3B` 的 `100k～200k` 多深度 NIAH 检索准确率、长文 PPL 与端到端吞吐矩阵。

## 二、`100k～200k` 长上下文对照基线矩阵（Control Baselines C1 ～ C5）

在固定硬件内存上限与相同量化权重下，跨 **`8k / 32k / 100k / 200k`** 四个上下文梯度横向对比以下 5 组系统配置：

| 组别代号 | 路由专家放置 | 历史 KV Cache 放置 | 调度与检索机制 | 对照实验核心证明目标 |
| :--- | :--- | :--- | :--- | :--- |
| **`C1_AllResident`** | 全常驻 RAM/VRAM | 全量稠密常驻 RAM/VRAM | 无磁盘 I/O，$O(N)$ 全量注意力 | 理想无限内存参考线；展示 `100k～200k` 下显存 OOM/Swap 崩溃以及 $O(N)$ 全量 KV 扫描导致的解码吞吐衰减 |
| **`C2_OS_Mmap`** | OS `mmap` 被动调页 | 全量稠密虚拟内存（Swap/UBC） | 依赖内核缺页中断与 `vm_compressor` | 证明受限内存下依赖 OS 虚拟内存管理双大头会引发灾难性缺页抖动（`< 1 tok/s`，`majflt >> 0`） |
| **`C3_MoESSD_DenseKV`** | 直通 SSD (`Commit-2`) | **全量稠密常驻 RAM/VRAM** | 仅专家流式预取，KV 全量线性扫描 | 即 v2 单流基线；证明只把专家放 SSD 而在内存中硬扛 `100k～200k` KV 仍会突破内存封顶并受困于注意力带宽墙 |
| **`C4_DualSSD_Naive`** | 直通 SSD (被动/无前瞻) | 直通 SSD (`KvPage16K`) | **无跨层前瞻 + 单队列大块 FIFO + 逐 Token 写** | 朴素双流落盘基线；暴露 `1.69 MiB` 专家堵死 `16 KiB` KV 读的队头阻塞（TPOT P99 飙升）与写放大 |
| **`C5_Ours_Full`** | **直通 SSD (`Commit-2` + 热专家钉死 + 奇偶双缓冲 Prefill)** | **直通 SSD (`Commit-2` + `4:1 Softmax Pool` + 全局 LRU 池 + SSD 前缀快照)** | **EDF `P0 > P1(256K 切片) > P2(封块顺序写)` + 双延迟门控 + 双尾部预热** | **完整方案**：证明常驻内存严格 $O(1)$ 封顶、`majflt_decode == 0`、全新长文直通 TTFT 追平全内存、前缀预热秒级响应且长文解码反超稠密 KV 扫描 |

**核心采集指标（8 项）**：① 峰值物理内存 `Peak RSS / VRAM (MiB)`（验证 `32k → 100k → 200k` 斜率 $\approx 0$）；② **首字延迟 `TTFT (ms)` 与 `Prefill (tok/s)`**（涵盖全新 Prompt 奇偶双缓冲直通 TTFT 与 `warm_prefix` 持久化前缀增量 TTFT）；③ 稳态解码吞吐 `Decode TPS (tok/s)`；④ 单步延迟 `TPOT (ms)`；⑤ 关键路径暴露等盘停顿 `wait_kv_us + wait_moe_us`；⑥ 物理读写盘流量 `P0 Read / P2 Write / MoE Read MiB`；⑦ 解码硬缺页 `majflt_decode`；⑧ **`100k / 200k` 多深度 NIAH 检索准确率**与长文 PPL。

### 双流冷热四态评测协议（`cold` / `warm_slot` / `warm_os` / `warm_prefix`）

为严格区分物理闪存冷读遮盖能力、引擎内双流预热（种槽+全局池）收益、统一内存下 OS 页缓存挤压效应以及长文档前缀持久化复用收益，每组上下文梯度支持按以下四种热力学状态串行独占压测：
1. **`cold`（双流纯冷盘直读闪存 + 零预热）**：`--direct-io` + `LLAMA_MOE_F_NOCACHE=1` + `LLAMA_KV_SSD_DIRECT_IO=1`，同时关闭双流 Prefill 尾部种槽（`LLAMA_MOE_PREFILL_SEED=0`、`LLAMA_KV_SSD_PREFILL_SEED=0`）并开启 `LLAMA_KV_SSD_FORCE_COLD=1`（进入 Decode 前清空 `GlobalExactLruKvPool` 与设备历史活跃槽位），100% 实测物理 NVMe 闪存冷启动下的奇偶双缓冲 TTFT 与双流冷读延迟遮盖。
2. **`warm_slot`（双流直读闪存 + 引擎内双流种槽与热页池驻留）**：保持 `--direct-io` + `F_NOCACHE=1` 绕过 OS 页缓存，开启引擎自研双流热启动（MoE 尾部种槽 `LLAMA_MOE_PREFILL_SEED=24` + `LLAMA_MOE_PIN_HOT` 高频热专家静态钉死 + KV `GlobalExactLruKvPool` 热页留存与 `LLAMA_KV_SSD_PREFILL_SEED=128` 尾部热点块预热）。
3. **`warm_os`（OS 页面缓存热态对照）**：切换 `--no-direct-io --no-mmap` + `LLAMA_MOE_F_NOCACHE=0` + `LLAMA_KV_SSD_DIRECT_IO=0` 并先执行 1 次同配置热身；用于量化主机内存充裕时的页缓存上限，以及在受限统一内存（如 24 GiB Apple M4 UMA）下 OS Unified Buffer Cache 挤占 GPU Wired Buffers 引发的反常延迟恶化。
4. **`warm_prefix`（长文档/系统前缀持久化驻留 SSD + `O(1)` 会话快照复用）**：先以 `--prompt-cache` + `--prompt-cache-all` + `LLAMA_KV_SSD_KEEP_ARENA=1` 将长前缀历史 KV 块封口持久化至 SSD `kv_arena.bin` 并写出紧凑 `O(1)` 活跃窗口/索引快照；随后在 `--direct-io` + `--prompt-cache-ro` 下输入完整“长前缀 + 新增用户提问”，实测毫秒级会话挂载与仅计算增量后缀的真实多轮/长文档服务 TTFT。

## 三、六维核心组件消融实验方案（Ablation Studies A1 ～ A6，锚定 `100k` & `200k`）

所有消融实验均以 **`C5_Ours_Full`** 为基准，**每次仅单一变量退化（One-Factor-at-a-Time）**，通过 CLI/环境变量开关在同一二进制上严格复现：

### A1. 双流共享 NVMe 队头阻塞（HoL）与 EDF 切片抢占消融
- **变量设置**：
  - `A1-FIFO-Mono`：`LLAMA_SSD_EDF_ENABLE=0 LLAMA_MOE_IO_SLICE_KB=0`（整块 `1.69 MiB` 专家与 `16 KiB` KV 混排 FIFO）；
  - `A1-EDF-NoSlice`：`LLAMA_SSD_EDF_ENABLE=1 LLAMA_MOE_IO_SLICE_KB=0`（队列级优先级，但在途大专家不可中断）；
  - `A1-Ours-EDF-256K`：`LLAMA_SSD_EDF_ENABLE=1 LLAMA_MOE_IO_SLICE_KB=256`（完整 `256 KiB` 切片边界抢占，对比 `128 / 256 / 512 KiB` 切片粒度）。
- **核心观测**：`kv_wait_us`（P50/P99）、`hol_preempts` 触发次数、TPOT P99 尾延迟削减比例。

### A2. 同源跨层双路前瞻跨度（Lookahead Span）与延迟门控消融
- **变量设置**：
  - `A2-Sync0`：`LLAMA_KV_SSD_COMMIT_SPAN=0`（到达第 $\ell$ 层 `RoPE` 后才同步检索并阻塞拉取 KV）；
  - `A2-Span1`：`LLAMA_KV_SSD_COMMIT_SPAN=1`（仅跨 1 层提前检索预取 KV）；
  - `A2-Commit2`：`LLAMA_KV_SSD_COMMIT_SPAN=2`（同源 $\ell - 2$ pre-MoE 提前 2.2 层预取 + `QKV/RoPE` 后延迟门控）。
- **核心观测**：`kv_inflight_joins` vs `kv_sync_miss` 比例、`kv_wait_us` 收敛幅度、`100k/200k` NIAH 检索准确率一致性。

### A3. 常驻 KV 索引压缩表示与长文检索保真度消融（`100k` & `200k` NIAH 核心证明）
- **变量设置**：
  - `A3-RecencyOnly`：`LLAMA_KV_SSD_INDEX_MODE=recency_only`（类似 StreamingLLM，仅保留 `Sink + 局部滑窗`，不从 SSD 检索历史块）；
  - `A3-AvgPool4x`：`LLAMA_KV_SSD_INDEX_MODE=avg_pool`（`4:1` 均匀均值池化索引）；
  - `A3-SoftmaxPool4x`：`LLAMA_KV_SSD_INDEX_MODE=softmax_pool`（MFlashKV 查询探针加权 `4:1 Softmax Pool` + 子组最大值打分），同时扫描活跃检索预算 $k_b \in \{16, 32, 64, 128\}$ 块（`256～2048` 活跃检索 Token）。
- **核心观测**：`Qwen3.6-35B-A3B` 在 `100k` 与 `200k` 上下文、5 个不同埋针深度下的 **Passkey / NIAH 精准找回率（%）** 与 PPL——直接证明 ① 滑窗丢弃在历史针上准确率归零，必须做 SSD 历史 KV 检索；② `4:1 Softmax Pool` 相比均匀均值池化显著消除块内特征稀释。

### A4. 跨层单一全局精确 LRU KV 池 vs 按层均分池 + 双流尾部预热消融
- **变量设置**：
  - 固定总 KV 池预算 `LLAMA_KV_SSD_POOL_MB`（如 `64 / 128 / 256 MiB`），对比 `LLAMA_KV_SSD_POOL_POLICY=per_layer`（各层静态均分）vs `global`（跨层统一竞争）；
  - 对比 `LLAMA_KV_SSD_PREFILL_SEED=0`（进 Decode 冷池）vs `128`（Prefill 尾部 128-token 预热）。
- **核心观测**：最差谷底层未命中率（Worst-Layer Miss Rate）、总 `P0` 物理读盘量削减比例、以及 Decode 第 `1..20` 步的命中率爬坡曲线与首步 TPOT 尖峰抑制比。

### A5. 静态高频热专家常驻钉死（Static Hot-Expert Pinning）冷启动加速消融
- **变量设置**：固定每层 `.dec` 总槽位数 $W$，对比 `LLAMA_MOE_PIN_HOT=0`（纯动态窗口）vs `LLAMA_MOE_PIN_HOT=4, 8`（静态钉死高频骨干专家 + 动态 `LFU-Aging`）。
- **核心观测**：冷启动（`cold`）前 32 步的专家命中率、首百 Token 物理读盘字节数与端到端冷启动 Decode `tok/s`。

### A6. 局部尾窗写聚合（`16x` Write Coalescing）与 `P2` 异步刷盘消融
- **变量设置**：对比 `LLAMA_KV_SSD_WRITE_MODE=per_token`（每生成一个 Token 同步将未满 `16 KiB` 尾页落盘覆写）vs `coalesced`（常驻内存尾窗吸收单步写入、满 `16` Token 封块后经 `P2` 空闲队列顺序追加写）。
- **核心观测**：每千生成 Token 的 SSD 物理写入体积（写放大倍数）、NVMe 读写混合干扰导致的 `P0/P1` 读延迟膨胀率。
