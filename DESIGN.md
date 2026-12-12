# MFlashKV-MoE (SSD-LLM) 系统与算法协同设计文档（DESIGN.md v2）

> **项目定位**：面向受限显存/统一内存设备（2 GB～6 GB 预算）的 **零缺页直通 SSD 稀疏 MoE 推理与 2 层承诺前瞻（Committed Lookahead）协同加速系统**。
> **基线底座**：`tc-mb/llama.cpp-omni`（基线锚点标签 `baseline-les-76819dd`），独立维护于 `code/ssd_llm`，通过 **GitHub 同步代码 + Google Drive (`MyDrive/ssd_llm/`) 持久化模型、检查点与实验归档**。

## 1. 实测问题锚定：为什么被动缓存与传统 1 层投机预取不够？

在 `Qwen3.6-35B-A3B`（40 层主干 MoE + 1 层 MTP，每层 256 专家选 8，统一 `Q4_K` 打包体积 `18.98 GiB`，单专家步长 `1.6875 MiB`）与 Google Colab NVIDIA L4（Linux `O_DIRECT` 绕过主机 Page Cache）上的两轮基线实测（`colab_L4_20261212` 与 `colab_L4_fixed_20261212_160923`），定量暴露了现有架构的四大根源瓶颈：

| 基线配置 (`O_DIRECT`, `n_predict=128`) | 窗口槽位 (`c+K`) | Decode 命中率 | Decode 吞吐 | TPOT (ms) | 总读盘量 (GiB) | `pread` / `h2d` (s) | `pfread` / `pfskip` | 核心瓶颈诊断 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **B0（无缓存回退）** | `0+0` | `0.0%` | `6.03 tok/s` | `165.96` | `53.5` (折算) | 全同步阻塞 | `0 / 0` | 每步同步读 320 个专家（`540 MiB/tok`），纯 GPU 计算仅占 `~8–11 ms` |
| **真 B1（被动 LRU, W=24）** | `24+0` | `57.0%` | **`11.70 tok/s`** | **`85.48`** | **`35.48`** | `25.50 / 6.16` | `0 / 0` | 跨 Token 自然复用封顶于 `~57%–63%`，未命中仍 100% 串行阻塞关键路径 |
| **真 B2（未训 1 层投机, W=24）** | `24+8` | `62.1%` | `10.44 tok/s` | `95.78` | `44.17` (`+24.5%`) | `35.47 / 6.53` | `7342 / 2220` | **吞吐反降 10.8%**：误预取读盘放大 + 在途重复读 + 23.2% 丢包 + 1 层掩盖不足 |
| **真 B1 vs 真 B2（W=32）** | `32+0` vs `32+8` | `62.9%` vs `66.7%` | **`13.03`** vs `11.43` | **`76.75`** vs `87.49` | **`31.56`** vs `39.93` | `22.36` vs `31.98` | `0/0` vs `6645/2108` | 即使窗口增大，1 层未训投机仍因无效 I/O 与同步修补停顿负优化 |

源码与日志联合剖析表明，`B2` 反输给 `B1` 并非“预取方向错了”，而是四项机制性缺陷叠加所致：

1. **单层计算窗口过短，掩盖不住 SSD 延迟**：L4 单 Token 单层计算仅约 `0.22–0.28 ms`，而单层未命中 `3` 个专家需读盘 `5.06 MiB`（`~1.5 ms` SSD + `~0.35 ms` H2D），1 层跨度（$S=1$）连单次读盘的零头都掩盖不住。
2. **投机误预测导致 I/O 放大与同步修补停顿（Fix-up Stall）**：未重训跨层路由 `Recall@8` 平均为 `81.48%`（浅层暴跌至 `L1=53.5%`、`L2=62.3%`）。约 `18.5%` 的误预测白白浪费了宝贵的 SSD 带宽，而漏猜的真实专家在目标层仍需同步阻塞读盘。
3. **在途重复读盘风暴（In-Flight Double-Read，见 `src/llama-moe-slot.cpp:329, 1063`）**：窗口模式下 `take()` 不等待正在读盘的 `kSlotPending` 槽位，且未登记 `expert_inflight_slot[e]`；当后台线程读到 80% 时主线程到达目标层，看到 `expert_to_slot[e] < 0` 会**对同一专家发起第二次完整同步 `pread`**，随后后台线程读完在 `publish_slot_in_window` 中直接丢弃成果，造成严重双倍读盘。
4. **单槽队列 23.2% 繁忙丢包与线程反复创建销毁（`src/llama-moe-slot.cpp:387, 472`）**：单布尔位 `job_pending` 导致 `2,220 / 9,562` 次预取被直接丢弃（`pfskip`），且每层动态 `std::thread` 创建销毁 4 个线程（每 Token 160 次内核线程调度），同时同一线程串行执行 `pread -> cudaMemcpyAsync+Sync` 浪费了 24% 的 NVMe 队列占空比。

## 2. 零缺页、零 Swap、反 `mmap` 污染的直通 SSD 内存隔离架构

### 2.1 为什么不能用 `mmap` 按需缺页（Demand Paging）流式读专家？

在受限内存设备（或主机内存小于模型总体积的边缘节点）上，依赖操作系统 `mmap` 映射整份 `19 GiB` GGUF 会触发三重灾难：
1. **同步硬件缺页中断（Major Page Fault）不可控**：GPU/CPU 触碰未驻留虚拟页时陷入内核态 `do_fault`，阻塞当前执行流，无法与 GPU 计算做确定性用户态流水线重叠，且内核 `POSIX_FADV_SEQUENTIAL`（`src/llama-mmap.cpp:462`）会盲目预读相邻未激活专家造成读放大。
2. **Page Cache 挤爆物理内存并触发 Swap 抖动（Thrashing）**：`mmap` 缺页读入的文件页会持续堆积在操作系统 Page Cache 中；当累计触碰专家逼近物理内存上限时，Linux `kswapd` 或 macOS `vm_compressor` 会将推理进程自身的匿名工作内存（KV Cache、激活缓冲、甚至槽位缓冲本身）压缩或换出到 SSD **Swap 分区**，把“只读流式推理”恶化成“先写 Swap 再读 Swap”的双向磁盘抖动。
3. **测试失真**：在大内存机器（如 Colab 52 GB RAM）上，`mmap` 或普通缓冲 `pread` 会把专家偷偷留在 Page Cache，第二轮推理测出的是内存带宽而非真实 SSD 性能。

### 2.2 三层物理隔离设计（确保 `majflt_decode == 0` 且零 Swap）

我们将模型文件物理切分为 **常驻前缀区** `[0, moe_region_begin)`（约 `1.85 GiB`，含词表、注意力、Norm 与轻量前瞻路由器）与 **4096 字节页对齐专家区** `[moe_region_begin, EOF)`（约 `17.13 GiB`），实施三层硬隔离：

| 隔离层级 | Linux + NVIDIA CUDA 独显路径 | macOS + Apple Metal 统一内存 (UMA) 路径 | 验证指标 |
| :--- | :--- | :--- | :--- |
| **1. 彻底解除专家区 `mmap` 虚拟映射** | `--direct-io` 自动令 `llama_model_loader` 关闭 `use_mmap`（`llama-model-loader.cpp:572`），专家载体从 `weights_map` 摘除，**0 字节进入进程 VMA** | 加载完常驻前缀后显式调用 `unmap_fragment(moe_region_begin, file_size)`（或强制 `--no-mmap`），专家区在虚拟地址空间彻底不可见，杜绝任何隐式缺页可能 | `/proc/self/smaps` / `vmmap` 专家映射为 `0` |
| **2. 内核态绕过 Page Cache 直读闪存** | `open(..., O_RDONLY \| O_DIRECT)` + 4 KiB 块对齐 `pread` 直入 64 KiB 对齐缓冲，内核零页缓存留存；初始化期调用 `posix_fadvise(..., POSIX_FADV_DONTNEED)` 清空历史残留缓存 | 对 `llama_file` 与 `expert_fd` 全程开启 `fcntl(fd, F_NOCACHE, 1)`，并在初始化时对专家区间施加 `POSIX_MADV_DONTNEED` 驱逐历史缓存页 | 连续多轮评测 `realio` 恒等于物理 SSD 带宽 |
| **3. 锁定活跃缓冲防止 Swap / 内存压缩** | 常驻主干与 `.dec` 专家窗口位于 **GPU 独立显存 (`CUDA0`)**；主机中转池使用 **`CUDA_Host` (`cudaMallocHost`) 内核锁页内存**，操作系统绝不换出 | 常驻主干走独立分配（非文件映射后备页），并对 `.dec` 专家槽位池支持 `mlock()` 物理锁页（`LLAMA_MOE_MLOCK_SLOTS=1`），防止被 macOS `vm_compressor` 压缩或换入 Swap | `getrusage(RUSAGE_SELF)` 采样解码期 **`ru_majflt_delta == 0`** |

## 3. MFlashKV 式 $S$ 层承诺前瞻（Committed Lookahead）与四级异步流水线

### 3.1 算法改造：跨 $S$ 层（默认 $S=2$）承诺路由与零重算前向图

借鉴 MiniMax `MFlashKV`（arXiv:2612.09588）“将稀疏选择提前 2 层作为模型原生决策、消除预测后修正”的核心思想，将其从稀疏 KV 块迁移至 MoE 专家路由（保留跨度 $S \in \{1, 2, 3, 4\}$ 可配置，默认 $S=2$）：

1. **起始层 $\ell \in [0, S-1]$（原生路由 + 异构大窗口倾斜保护）**：
   前 $S$ 层无 $\ell-S$ 前驱，保持原生路由器 $W_\ell^{\text{orig}}$。根据实测逐层未命中分布（`L0=6.67`、`L1=5.46` 远高于中深层的 `2.34`），在相同总显存槽位预算下通过 `LLAMA_MOE_LAYER_WINDOWS` 为 $\ell < S$ 分配高配窗口（如 `W_0=W_1=64~96`，深层 `W=16~20`），压低起始层冷未命中。
2. **承诺层 $\ell \in [S, L-1]$（提前 $S$ 层一锤定音，目标层零重算、零 Fix-up）**：
   - 在第 $\ell - S$ 层完成 Attention 与残差相加得到 $h_{\ell-S}^{\text{post-attn}}$ 后、**执行第 $\ell-S$ 层重负载 MoE FFN 之前**，立即计算第 $\ell$ 层的前瞻路由 logits：
     - **线性头 (`Linear-LA`)**：$z_\ell^{\text{la}} = W_\ell^{\text{la}} \, \text{RMSNorm}(h_{\ell-S}^{\text{post-attn}}; \gamma_\ell^{\text{la}})$（单层仅 `[2048, 256]` FP32 矩阵乘，L4 耗时小于 `8 µs`）；
     - **残差瓶颈头 (`MLP-LA`，针对浅层非线性漂移的增强选项)**：$z_\ell^{\text{la}} = W_{\ell,0}^{\text{la}} \hat{u} + W_{\ell,2}^{\text{la}} \text{SiLU}(W_{\ell,1}^{\text{la}} \hat{u})$（秩 $r=256$，初始化 $W_{\ell,0}^{\text{la}}=W_\ell^{\text{orig}}, W_{\ell,2}^{\text{la}}=0$）。
   - 选出 Top-$k$ 专家 ID $\mathcal{E}_\ell^{\text{commit}} = \text{TopK}(z_\ell^{\text{la}}, k)$ 立即推入后台异步 I/O 流水线；
   - 当执行推进至第 $\ell$ 层时，直接把显存中保存好的 $z_\ell^{\text{la}}$ 作为 `probs_in` 喂入 `build_moe_ffn(..., gate_inp=nullptr, probs_in=z_la[l])`（复用 `src/llama-graph.cpp:1525` 原生接口）：
     - **跳过第 $\ell$ 层原路由器计算**；
     - **实际消费专家与 $S$ 层前发起预取的集合 100% 严格一致**：无效投机废读降为 **`0 Bytes`**，猜错同步修补停顿（Fix-up Stall）降为 **`0 ms`**！
   - **Prefill 与 Decode 严格同构**：Prefill 阶段对 $\ell \ge S$ 同样使用 $z_\ell^{\text{la}}$ 作为 `probs_in`（走共享大 Bank 顺序合并读盘），确保训练、Prefill、Decode 数学等价，不产生 KV 状态分布偏移。

### 3.2 系统改造：四级解耦流水线与在途合并（消除四大系统缺陷）

为把 $S$ 层计算窗口与 PCIe/NVMe 硬件并发压榨到极致，我们将原来的“单槽串行 worker”重构为 **四级硬件解耦流水线**：

1. **Stage 1 — 提前发射与在途合并调度器（CPU Coordinator，`process(l-S)` 顶部优先发射）**：
   - **发射置顶**：进入第 `il` 层 `process(il)` 时，**第一步先读取并入队第 `il + S` 层的预取请求**（而不是等当前层 `install_pending` 跑完才发射），最大化 I/O 提前量。
   - **有界多槽环形队列（`pfskip = 0`）**：用容量 16 的环形层任务队列替代单布尔 `job_pending`，支持跨层多波次 I/O 并发在途。
   - **逐专家在途状态机（彻底消灭重复读盘）**：每层维护三态表：`kResident(slot)`、`kInFlight(slot, future_seq)`、`kAbsent`。若后台正在读专家 $e$ 时主线程提前到达，主线程识别 `kInFlight` 后**直接在条件变量上 Join 该专家剩余尾巴**，绝不发起第二次 `pread`；同时 `pin_step[slot]` 锁住未来 $S$ 层已承诺槽位，确保第 $\ell-1$ 层的预取绝不会淘汰第 $\ell-2$ 层刚为第 $\ell$ 层备好的槽位。
2. **Stage 2 — 常驻 NVMe Direct-I/O 线程池（`nvme_reader_pool`）**：
   - `init()` 时一次性启动 $N_{\text{io}}$（默认 4～8）个常驻线程（消灭每 Token 160 次 `pthread_create`），线程**只做 4 KiB 对齐 `O_DIRECT` / `F_NOCACHE` `pread` 到 `pinned_stage_pool` 锁页槽位**，读完立刻推入 H2D 队列去抓下一个专家，保持 NVMe 控制器队列深度 100% 满载。
3. **Stage 3 — 独立异步 DMA 上传流（`h2d_uploader_worker`，仅独显 CUDA 启用；UMA 零拷贝直通）**：
   - 独立常驻上传线程绑定专用非阻塞 `cudaStream` + `cudaEvent`，对整个连续专家块（或合并连续段）一次性发起 `cudaMemcpyAsync`，与 Stage 2 的下一批 SSD `pread` 及 Stage 4 的 GPU SM 计算**三路硬件并行**，事件完成后原子发布 `kInFlight -> kResident`。
4. **Stage 4 — GPU 主计算流（SM Compute Stream）**：
   - 连续执行 $T_{\text{comp}}(\ell-2 \to \ell)$（即 Layer $\ell-2$ MoE + Layer $\ell-1$ 全层 + Layer $\ell$ Attention），到达 Layer $\ell$ MoE 时直接命中已就绪 `.dec` 槽位。

## 4. 对标 MFlashKV 论文的分阶段流水线时序评估与自适应调优准则

为定量回答“流水线重叠得是否合理、跨度 $S=2$ 是否足够、瓶颈在延迟还是带宽”，我们在 C++ 运行时内置**微秒级分阶段时序探针（Pipeline Stage Profiler，`LLAMA_MOE_PROFILE_STAGES=1`）**，为每个预取任务记录 5 个高精度单调时钟戳：

$$t_{\text{enq}}(\ell) \;\longrightarrow\; t_{\text{io\_start}}(\ell) \;\longrightarrow\; t_{\text{io\_end}}(\ell) \;\longrightarrow\; t_{\text{h2d\_end}}(\ell) \;\longleftrightarrow\; t_{\text{consume}}(\ell)$$

据此自动拆解并输出每层、每 Token 的 **7 项核心时序指标** 与 **3 项重叠度判据**：

1. **七项微秒级阶段耗时**：
   - $T_{\text{window}}(\ell) = t_{\text{consume}}(\ell) - t_{\text{enq}}(\ell)$：$S$ 层前瞻提供的**可用计算掩盖窗口总长**；
   - $T_{\text{queue}}(\ell) = t_{\text{io\_start}}(\ell) - t_{\text{enq}}(\ell)$：**队列排队等待时间**（前序层 I/O 尚未排空导致的积压）；
   - $T_{\text{ssd}}(\ell) = t_{\text{io\_end}}(\ell) - t_{\text{io\_start}}(\ell)$：**纯 SSD `O_DIRECT` 读取耗时**；
   - $T_{\text{h2d}}(\ell) = t_{\text{h2d\_end}}(\ell) - t_{\text{io\_end}}(\ell)$：**纯 PCIe H2D 异步 DMA 耗时**（UMA 上为 `0`）；
   - $T_{\text{slack}}(\ell) = t_{\text{consume}}(\ell) - t_{\text{h2d\_end}}(\ell)$：**流水线富余裕度（Slack）**：
     - $T_{\text{slack}}(\ell) \ge 0$：该层 SSD + H2D 延时被 **100% 完全掩盖**，关键路径暴露停顿为 `0`；
     - $T_{\text{slack}}(\ell) < 0$：掩盖不足，其绝对值即为关键路径残余等待 $T_{\text{stall\_join}}(\ell) = -T_{\text{slack}}(\ell)$；
   - $T_{\text{stall\_sync}}(\ell)$：未覆盖层（如 $\ell < S$ 或 `spec` 猜错层）的同步冷读停顿；
   - `majflt_decode`：`getrusage` 实测解码期操作系统硬缺页中断次数（硬性验收标准：`== 0`）。

2. **三项定量重叠度评估与调优决策矩阵（论文核心分析图依据）**：
   - **掩盖效率** $\eta_{\text{hide}} = 1 - \frac{\sum_\ell (T_{\text{stall\_join}}(\ell) + T_{\text{stall\_sync}}(\ell))}{\sum_\ell (T_{\text{ssd}}(\ell) + T_{\text{h2d}}(\ell))_{\text{serial}}}$（对比串行无重叠基准被成功隐藏的 I/O 时间比例）；
   - **单层窗口裕度比** $\rho_{\text{span}}(\ell) = \frac{T_{\text{window}}(\ell)}{T_{\text{ssd}}(\ell) + T_{\text{h2d}}(\ell)}$；
   - **稳态带宽负载率** $\theta_{\text{bw}} = \frac{\sum_{\ell=0}^{L-1} m_\ell \cdot \text{stride}}{B_{\text{SSD}} \cdot T_{\text{compute\_total}}}$。

| 实测探针现象 | 物理根因诊断 | 定量调整策略 |
| :--- | :--- | :--- |
| $T_{\text{queue}} \approx 0$，但 $\rho_{\text{span}} < 1$（$T_{\text{stall\_join}} > 0$） | **延时受限（Latency-bound）**：SSD 带宽有富余，但 $S=2$ 层计算窗口短于单次读盘延时 | 将前瞻跨度调大至 **`S = 3`**（`--moe-lookahead-span 3`），拉长 $T_{\text{window}}$ |
| $T_{\text{queue}}(\ell)$ 随层号 $\ell=2 \to 39$ 线性累积增长（$\theta_{\text{bw}} > 1$） | **带宽受限（Bandwidth-bound）**：单步总未命中字节除以 SSD 带宽超过整步纯 GPU 计算耗时，仅加跨度 $S$ 无法消除稳态排队 | ① 启用按层非均匀窗口 `LLAMA_MOE_LAYER_WINDOWS`（向高未命中浅层倾斜槽位）；② 切换 `Q3_K` 降低单专家步长 24%；③ 配合投机解码微批验证（`ubatch=4~8`）摊薄单 Token 带宽并放大计算窗口 |
| $\ell \ge S$ 层 $T_{\text{stall\_join}} \approx 0$，仅 $\ell \in \{0, 1\}$ 层 $T_{\text{stall\_sync}}$ 突出 | **起始边界瓶颈（Boundary-bound）** | 将槽位预算优先倾斜给 `L0, L1`（或小预算常驻 `L0, L1` 高频 Top-64 热专家预热表 `LLAMA_MOE_PREWARM`） |

## 5. 两阶段自蒸馏（Self-Distillation）重训练设计（100% 冻结专家权重）

由于我们 **100% 冻结原模型注意力与全部路由专家矩阵（`gate_exps / up_exps / down_exps`）**，无需像 `MFlashKV` 从头续训 420B tokens，只需极低成本的**两阶段自蒸馏**即可恢复承诺路由精度，且训练出的前瞻头可直接 `attach` 进现有 `.les.gguf`（无需重做量化）：

1. **Stage A — 单次前向全层并行路由自蒸馏（Router Distribution + Top-$k$ Listwise Distillation）**：
   - 冻结原模型作为教师（支持 BF16 或 4-bit/8-bit 量化主干加载），单次前向同时采集全部层输入残差 $\tilde{h}_{\ell-S} = \text{sg}(h_{\ell-S}^{\text{post-attn}})$ 与原路由器教师 logits $z_\ell^{\text{orig}}$，**一次前向并行更新全部 $L-S$ 个前瞻路由器**：
     $$\mathcal{L}_{\text{StageA}} = \sum_{\ell=S}^{L-1} \left[ \tau^2 D_{\text{KL}}\!\left(\sigma(z_\ell^{\text{orig}}/\tau) \;\|\; \sigma(z_\ell^{\text{la}}/\tau)\right) + \alpha \, \mathcal{L}_{\text{TopK-CE}}\!\left(\mathcal{E}_\ell^{\text{orig}}, z_\ell^{\text{la}}\right) \right]$$
   - 验收指标：观察各层（特别是浅层 `L2..L5`）`Recall@8` 从未训跨 2 层的 `~60–72%` 提升至 `85%+`，测试 `Linear-LA` vs `MLP-LA` 增益以决定是否仅对前 6 层启用低秩残差瓶颈。
2. **Stage B — 冻结专家本体的端到端输出 Logits 自蒸馏（Functional Compensation Distillation）**：
   - 将前向图的第 $\ell \ge S$ 层真正切换为承诺路由 $(z_\ell^{\text{la}}, \mathcal{E}_\ell^{\text{la}})$ 执行真实专家计算（通过 Straight-Through Estimator 传递门控权重梯度 $w_\ell^{\text{la}}$，专家权重本体依然 `requires_grad = False`！）；
   - 以原模型最终词表输出分布 $P_{\text{teacher}}(y_t \mid y_{<t})$ 为自蒸馏软标签，联合优化：
     $$\mathcal{L}_{\text{StageB}} = \tau_{\text{out}}^2 D_{\text{KL}}\!\left(P_{\text{teacher}}(\cdot / \tau_{\text{out}}) \;\|\; P_{\text{commit}}(\cdot / \tau_{\text{out}})\right) + \beta \, \mathcal{L}_{\text{CE}} + \lambda \, \mathcal{L}_{\text{StageA}}$$
   - **自蒸馏核心优势**：即便前瞻 Top-8 在第 7、8 名低权重末尾专家（权重通常 `< 0.04`）与原路由有差异，Stage B 会自动微调前 6～7 个主专家的门控混合系数 $w_\ell^{\text{la}}$（及可选每层 `ffn_norm` 缩放因子）进行**功能性补偿**，使最终输出分布与 PPL 逼近原模型，同时保持 `.les.gguf` 中 `17.13 GiB` 的专家量化字节一字不改！
