# SSD-LLM (MFlashKV-MoE) 系统与算法架构设计

## 1. 背景动机与设计定位

稀疏混合专家模型（Sparse MoE，如 `Qwen3.6-35B-A3B` 总参数 35B、单步仅激活约 3B 参数）的计算密度完全处于消费级独显、轻薄本与移动 SoC 的实时算力范围内，但其完整量化权重（4-bit 下仍达 `14～19 GiB`）远超端侧设备 `2～6 GB` 的可用显存或统一内存预算。

围绕受限内存下的直通闪存（SSD-Resident）MoE 推理，现有技术路线存在三类核心矛盾：

1. **操作系统 `mmap` 按需调页失控**：依赖内核缺页中断（Page Fault）被动拉取权重，一方面会由系统页缓存（OS Page Cache / UBC）隐式吞噬空闲内存并触发 `kswapd` / `vm_compressor` 换页抖动，另一方面内核盲目顺序预读与分散张量布局造成严重小块随机读放大，低内存下吞吐往往跌破 `1 tok/s`。
2. **被动缓存与免训练投机预取的固有上限**：在 `Qwen3.6-35B-A3B`（统一 `Q4_K` `18.98 GiB`，单专家 `1.6875 MiB`）的 `O_DIRECT` 基准实测中，按层 `.dec` 缓存窗口将被动解码吞吐从无缓存的 `6.03 tok/s` 提升至 `11.70～13.03 tok/s`（命中率 `57%～63%`），但单步仍有约 `37%～43%` 的缺失专家暴露在关键路径上；而直接利用上一层隐藏态做免训练 1 层投机预取时，由于单层 GPU 计算时间（约 `0.25 ms`）远小于 SSD 读盘耗时（约 `1.5～1.9 ms`），叠加上约 `18.5%`（浅层高达 `46.5%`）的跨层误预测引发 `+24.5%` 读盘带宽放大与目标层同步修补停顿（Fix-up Stall），实际吞吐反降至 `10.44 tok/s`。
3. **独显与统一内存（UMA）硬件访存拓扑差异**：独立显卡（NVIDIA CUDA）受限于 `NVMe → Host Pinned DRAM → PCIe H2D → VRAM` 的多跳总线传输；而统一内存设备（Apple M 系列芯片、移动 SoC 与 PC 核显）由 CPU、GPU 与 NVMe DMA 控制器共享同一物理内存池，若沿用独显的“主机暂存池 + 内存拷贝”抽象，不仅徒增延迟，还会双倍消耗宝贵的共享 LPDDR 内存带宽并污染系统级缓存（SLC）。

针对上述问题，**SSD-LLM** 结合前沿存储系统与算法协同思想构建统一推理架构：借鉴 **MiniMax MFlashKV**（arXiv:2612.09588）的“跨 2 层承诺式前瞻（Committed Lookahead）+ 零主机 DRAM 冗余缓存层”机制，将其从稀疏 KV 块选择迁移至 MoE 专家路由；吸收 **SSD-LLaMA** 与 **LES** 的单文件页对齐专家连续打包及 `.dec` 槽位视图；融合 **TurboFieldfare** 在统一内存上的粗粒度计算重叠与频次优先缓存经验，分别面向 **独立显卡（`Discrete-Staged`）** 与 **统一内存设备（`UMA-Direct`）** 设计零缺页、无同步气泡的异步流式执行引擎。

## 2. 总体架构与单文件存储布局

系统基于扩展的 `.les.gguf` 单文件容器构建，离线转换阶段将模型划分为三个物理分区：

1. **常驻稠密骨架区（Resident Prefix）**：包含词嵌入、各层 Attention 投影与归一化参数、常驻共享专家（Shared Expert）、输出头与原生 MTP 头（若有），推理全生命周期常驻 GPU 显存或统一内存。
2. **可插拔前瞻路由区（Lookahead Routers，可选 `blk.{l}.ffn_gate_inp_la`）**：存放跨 $S$ 层（默认 $S=2$）训练得到的轻量级前瞻路由头权重（总计仅数十 MiB），支持通过离线脚本无损拼接（`attach`）到已有量化模型尾部，无需重新量化任何主干权重。
3. **`16 KiB` 页对齐连续流式专家区（Streaming Expert Region）**：将每层每个路由专家的 `gate`、`up`、`down` 三个量化张量按 `[expert_id][matrix]`（`expert-major`）紧致排布为单个连续物理块，并将起始文件偏移对齐至 **`16,384 Bytes`（16 KiB）**（同时满足 Linux/Android `O_DIRECT` 4 KiB 扇区对齐与 Apple Silicon 16 KiB 硬件页边界要求）。运行时任意单个缺失专家均收敛为一次连续块 DMA 读取。

## 3. 零缺页、零 Swap 直通 SSD 内存隔离架构

为保证进程物理内存严格收敛在给定预算（如 `2.0～6.0 GB`）内且全程不受操作系统虚拟内存子系统干扰，引擎实施三层内存硬隔离：

1. **流式专家区零虚拟地址映射**：加载完常驻稠密前缀后，显式对 `[moe_region_begin, file_size)` 区间解除 `mmap` 映射（`unmap_fragment` / `munmap`）。流式专家区占用 **0 虚拟地址空间（0 VMA）**，从根源上切断按需缺页中断与内核顺序预读放大。
2. **双平台绕过操作系统页缓存**：Linux 与 Android 采用独立对齐文件描述符开启 `O_DIRECT` 直通读取并配合 `POSIX_FADV_DONTNEED`；macOS 全程对模型文件描述符启用 `fcntl(fd, F_NOCACHE, 1)`，避免统一缓冲区缓存（UBC）后台驻留文件页。
3. **活跃工作集物理锁页防换出**：运行时仅为每层分配固定槽位数 $W_\ell$ 的 `.dec` 专家窗口缓冲（`gate.dec / up.dec / down.dec`，起始地址与槽位步长均按 `16 KiB` 对齐）。独显模式下窗口位于 VRAM、主机侧仅保留百兆级 `cudaMallocHost` 锁页环形暂存池；统一内存模式下对共享 GPU `.dec` 槽位池与路由控制页执行 `mlock()` 物理锁页，防止内存压力下活跃槽位被内核换出到磁盘 Swap 分区，确保解码阶段硬缺页计数恒为 `0`。

## 4. 跨层承诺前瞻与双硬件范式执行流水线

### 4.1 跨 $S$ 层承诺路由与稳态跨层队列模型

设前瞻跨度为 $S$（默认 $S=2$，支持 $1 \dots 4$ 参数化配置）：

- **前瞻拍板与零修补直通**：对于所有层 $\ell \ge S$，在第 $\ell - S$ 层完成 Attention 与归一化、即将进入 MoE FFN 前，由轻量前瞻头 $R_\ell^{\text{LA}}(x_{\ell-S}^{\text{pre-MoE}})$ 直接计算出第 $\ell$ 层的最终 Top-$k$ 专家索引与归一化门控权重，并作为**不可撤销承诺（Committed Routing）**登记入队。计算推进至第 $\ell$ 层时，计算图通过外部概率注入接口（`probs_in`）直接使用该承诺结果，跳过第 $\ell$ 层原生路由器重算。由于预测集与实际消费集恒等，系统在机制上保证 **0 误预取废读字节** 与 **0 目标层猜错修补停顿**。无前瞻前驱的起始层（$\ell < S$）则依赖常驻倾斜大窗口与同层重叠机制兜底。
- **无丢包环形队列与逐专家在途合并（In-Flight Join）**：跨层前瞻请求写入容量充足（≥ 16 层）的无锁环形队列（`pfskip = 0`）。规划器在入队瞬间即为缺失专家在目标层 `.dec` 窗口中预分配落点槽位、标记为在途状态（`kInFlight`）并写入预定世代号；若相邻步或目标层命中仍在读取中的同一专家，仅等待其完成事件而不重复发起读盘（`dup_reads = 0`）。
- **稳态跨层 I/O 队列接力**：在连续多层并发解码稳态下，第 $\ell$ 层于 $t_{\text{enq}}(\ell)$ 入队时，底层闪存通道可能仍在处理 $\ell - S - 1$ 层触发的第 $\ell - 1$ 层末尾缺失专家。系统按严格先来先服务顺序无缝接力：
  $$t_{\text{io\_start}}(\ell) = \max\bigl(t_{\text{enq}}(\ell),\, t_{\text{io\_end}}(\ell - 1)\bigr), \quad T_{\text{queue}}(\ell) = t_{\text{io\_start}}(\ell) - t_{\text{enq}}(\ell)$$

### 4.2 同层分波次执行、同步权重置换与双水位安全门控

为在跨 $S$ 层窗口之外进一步榨取第 $\ell$ 层自身的计算掩盖时间，并兼容 `ggml` 静态图固定张量维度的约束，第 $\ell$ 层 MoE FFN 被组织为无数据竞态的三段式流水结构：

1. **常驻共享专家（Shared Expert）零等待先行**：对于具备共享专家的模型架构（如 Qwen3.5/3.6-MoE），常驻显存/统一内存的共享专家计算完全不依赖动态路由槽位，在第 $\ell$ 层 Attention 完成后**无条件立即发射**，与后台末尾 DMA 传输完全并行。
2. **路由槽位与门控权重同步置换**：静态图将每步激活的 $k$ 个路由专家（如 $k=8$）划分为两个可配置固定宽度的计算子波次——`Routed Wave-A`（前 $K_A = k - K_B$ 路）与 `Routed Wave-B`（后 $K_B$ 路，如 $K_B = 3$；当 $K_B = 0$ 时自动退化为单次合批 $k$ 专家矩阵乘）。规划器在 $\ell - S$ 层查表定槽时，将已驻留（Hit）专家排在前端、缺失（Miss）专家排在后端生成 `permuted_slot_ids[k]`，并**按完全相同的置换顺序重排门控权重生成 `permuted_weights[k]`**，保证静态子图切分下的数学等价性。
3. **双水位单调事件门控（Dual-Watermark Event Gating）**：针对每层递增序号 `seq`，定义两个单调硬件完成水位——`Wave-A` 放行水位 `2*seq + 1` 与 `Wave-B` 放行水位 `2*seq + 2`：
   - **稳态快路径（缺失数 $n_{\text{miss}} \le K_B$）**：`Wave-A` 所含的 $K_A$ 个槽位全部为已就绪缓存命中专家，规划器在 $\ell - S$ 层定槽瞬间**直接将完成事件推进至 `2*seq + 1`**，使 GPU 到达第 $\ell$ 层时 `Routed Wave-A` 享受零等待启动，将有效计算掩盖窗口从 $S$ 层扩展至约 $S + 0.7$ 层；
   - **突发冷步安全路径（缺失数 $n_{\text{miss}} > K_B$）**：当冷启动或话题切换导致部分缺失专家溢出至 `Wave-A` 尾部槽位时，I/O 线程池按槽位顺序**优先拉取溢出至 `Wave-A` 的缺失专家**，完成后推进水位至 `2*seq + 1`，随后拉取剩余 `Wave-B` 缺失专家并推进水位至 `2*seq + 2`。该机制在不牺牲稳态零等待性能的前提下，严格消除了固定宽度静态图在突发高未命中步的 DMA 脏读竞态。

### 4.3 独显分段微流水范式（`Discrete-Staged`：NVIDIA CUDA）

面向 PCIe 独立显卡，系统构建 `[GPU 主计算流 ∥ CPU 定槽协调 ∥ NVMe O_DIRECT 读盘池 ∥ 独立异步 PCIe H2D 流]` 四级并发微流水线：

1. **非阻塞事件取回**：`stream_compute` 算完 `L−2 Att` 与 `LA(L)` 后，将 32 字节 Top-$k$ 结果写入锁页控制槽并记录 `cudaEventRecord(ev_la, stream_compute)`，**不阻塞 `L−2 MoE` 算子继续入流执行**。
2. **逐专家 `pread ∥ H2D` 微流水交错**：协调线程同步 `ev_la` 完成定槽与同步权重置换后，将缺失专家任务推入 `nvme_reader_pool`（4 个常驻线程，读取至 64 KiB 对齐的 `CUDA_Host` 锁页环形池）。读盘线程**每读完 1 个专家 $e_j$**，立即将其推入 `h2d_ready_queue`，由绑定独立高优先级 `stream_h2d` 的上传线程并发发起 `cudaMemcpyAsync` 拷入 `.dec` 显存槽位。由此，前 $m_\ell - 1$ 个专家的 PCIe H2D 传输完全重叠在后续专家的闪存 `pread` 之下。
3. **流间硬件门控**：`Wave-A` 溢出专家（若有）H2D 完成后在 `stream_h2d` 记录 `ev_waveA`，`Wave-B` 专家全部 H2D 完成后记录 `ev_waveB`；`stream_compute` 通过 `cudaStreamWaitEvent` 在 GPU 硬件调度器内完成流间同步。单层零暴露读盘停顿的充要条件为：
   $$T_{\text{queue}}(\ell) + m_\ell \cdot t_{\text{ssd}} + t_{\text{h2d}} \le T_{\ell-S}^{\text{MoE}} + \sum_{i=1}^{S-1} T_{\ell-i}^{\text{layer}} + T_{\ell}^{\text{Att}} + T_{\ell}^{\text{Shared}} + T_{\ell}^{\text{Wave-A}}$$

### 4.4 统一内存零拷贝范式（`UMA-Direct`：Apple Metal / 移动与核显 Vulkan）

面向 CPU 与 GPU 共享物理内存的 UMA 架构，引擎彻底移除主机暂存池与 H2D 内存拷贝，通过硬件共享内存直写与双缓冲提交压榨共享带宽极限：

1. **双命令缓冲流水提交（Split-Commit Pipelining）**：为避免单命令缓冲延迟前瞻完成通知、同时杜绝 `waitUntilCompleted` 排空 GPU，调度器将第 $\ell - S$ 层拆分为两个连续硬件命令缓冲——`CB-A`（包含 `L−S Att + LA(L)`，尾部编码 `MTLSharedEvent` / Vulkan Timeline Semaphore 信号唤醒 E-Core）编码完立即 `commit`，紧接着将 `CB-B`（包含 `L−S MoE`）背靠背预提交进同一硬件队列。GPU 在 `CB-A → CB-B` 间实现微秒级硬件无缝切换，而高能效小核（E-Core）在 `CB-A` 结束瞬间即被唤醒，捕获完整的 `L−S MoE` 重叠窗口。
2. **跨平台 UMA 零拷贝 `preadv` 直落槽位**：同时在 Apple Metal `MTLStorageModeShared` 与 Vulkan `VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`（显式暴露 `HOST_VISIBLE | HOST_COHERENT` 主机直写属性）上启用直接内存寻址。E-Core 协调线程在约 `2 µs` 内通过统一内存指针直读 Top-$k$ 完成定槽置换后，由绑定 E-Core 的 I/O 线程直接对 `16 KiB` 页对齐的 `.dec` GPU 槽位虚拟地址发起 `preadv` 硬件分散-聚集（Scatter-Gather）DMA 读取：
   $$\text{NVMe DMA Controller} \xrightarrow{\text{F\_NOCACHE / O\_DIRECT preadv}} \text{GPU Coherent }\texttt{.dec}\text{ Slot}$$
   全程 **0 暂存缓冲、0 `memcpy`、0 额外共享 LPDDR 带宽损耗**。
3. **GPU 命令前端双水位放行**：I/O 线程在 `preadv` 返回后直接原子递增 `MTLSharedEvent`（或 Timeline Semaphore）至 `2*seq + 1` 与 `2*seq + 2`；GPU 侧预先编码 `encodeWaitForEvent`，在硬件命令前端自动放行 `Routed Wave-A` 与 `Routed Wave-B`，无需退回 CPU 主线程二次重编码。

## 5. 跨平台代码复用分层与异构双政权性能模型

### 5.1 “共享核心最大化 + 传输同步窄层特化”分层准则

系统遵循 **“凡不影响单端性能上限的逻辑与可左可右的无差别选择一律强制统一；凡由物理总线拓扑决定性能上限的通路允许独立特化”** 的工程原则，将运行时划分为两层：

1. **跨平台 100% 共享核心层（`MoeSlotCore`，覆盖约 85%～90% 核心逻辑）**：
   - **对齐与容器常量向上取齐**：离线 `.les.gguf` 专家块偏移与运行时 `.dec` 槽位步长跨全平台统一采用 **`16 KiB` 对齐**（`16 KiB` 天然兼容 Linux `O_DIRECT` 4 KiB 扇区与 Apple Silicon 16 KiB 物理页），同一 `.les.gguf` 与 `la.gguf` 文件在 RTX 4090、Colab L4、macOS Metal 与 Vulkan UMA 上字节级 100% 通用。
   - **计算图、缓存算法与调度状态机统一**：跨 $S$ 层 `probs_in` 承诺路由图结构、常驻 `Shared Expert` 先行子图、`(permuted_slot_ids, permuted_weights)` 同步置换、容量 16 无锁环形前瞻队列、槽位四态机（`kFree → kReserved → kInFlight → kReady`）、`LFU-Aging` 替换、偏斜层配额、Prefill 尾部零 I/O 种子提升、LBA 区间合并排序器以及 `2*seq + 1` / `2*seq + 2` 双水位契约与分阶段微秒探针完全共用同一套 C++ 实现。
   - **跨端测试等价边界**：在 RTX 4090 上测得的路由重合率、缓存命中率、物理读盘字节削减率、零废读（`0%` Wasted Prefetch）、零在途重复读、队列连续饱和度与生成精度，100% 直接等价于 UMA 设备上的核心调度表现。

2. **平台特化传输与同步适配层（`MoeTransportBackend`，约 10%～15% 代码，按硬件极致性能分叉）**：
   通过 4 个内部适配接口（`alloc_slot_buffer`、`capture_lookahead_async`、`submit_expert_fetch`、`encode_wave_wait`）封装物理差异，绝不为了凑跨平台流程统一而引入冗余拷贝或同步等待：
   - **数据通路分叉**：独显走 `CUDA_Host` 锁页环形池与逐专家 `pread ∥ cudaMemcpyAsync` 微流水；UMA 彻底裁撤暂存池与 H2D 线程，直接 `preadv` 零拷贝写进共享 `.dec` 槽位。
   - **同步原语分叉**：CUDA 采用同流 `cudaEventRecord` + `cudaStreamWaitEvent`；Metal / Vulkan 采用 `CB-A / CB-B` 双命令缓冲流水提交 + `MTLSharedEvent` / Timeline Semaphore 硬件门控。
   - **算子切分策略参数化（`K_B` 按平台自适应）**：共用同一套双水位图框架，`UMA-Direct` 默认启用 `K_B = 3` 拆波次掩盖尾巴，高算力宽 SM 独显支持设 `K_B = 0` 合批执行满宽 GEMV。

### 5.2 高端独显与统一内存（UMA）的双政权性能模型

定义单层**计算—I/O 重叠比**为 $\rho_\ell = A_\ell / T_{\text{fetch}}(\ell)$。由于高端独显与端侧 UMA 设备的算力/显存带宽与闪存带宽之比相差近一个数量级，两者处于不同的性能政权，同一优化项在两类平台上的加速幅度存在天然差异：

1. **高端独显政权——强闪存带宽受限态（$\rho_\ell < 1$，以 RTX 4090 为代表）**：
   - RTX 4090 显存带宽达 `1,008 GB/s`，`Qwen3.6-35B-A3B` 单 Token 解码单层纯 GPU 计算仅约 `0.08～0.12 ms`（整步约 `3.5～4.5 ms/tok`），而从 `7 GB/s` PCIe 4.0 NVMe 读取 3 个缺失专家（`5.06 MiB`）需约 `0.72 ms`。此时 2.7 层计算窗（约 `0.27 ms`）小于单层读盘耗时（$\rho_\ell \approx 0.38$），稳态吞吐由**闪存队列连续饱和度与单步物理读盘体积**严格决定：
     $$\text{TPS}_{\text{4090}} \approx \frac{\eta_{\text{queue}} \cdot B_{\text{NVMe}}}{V_{\text{read/tok}}}$$
   - **高弹性收益项**：`commitS` + 自蒸馏 + 在途去重（消除误预取废读与层间等盘断流，使 $\eta_{\text{queue}} \to 1$）、`LFU-Aging` / Prefill 尾部预热 / 偏斜配额（直接压降 $V_{\text{read/tok}}$）、逐专家 `pread ∥ H2D` 微流水（消除 PCIe 暴露尾巴）、以及 **原生 MTP 微批验证（`ubatch=4`）**（将单次读盘摊薄给多个接受 Token，直接突破单 Token 闪存带宽墙实现倍数级跃升）。
   - **低弹性/中性项**：同层拆波次（`Wave-A / Wave-B`）在单层 MoE 仅 `0.07 ms` 时仅增加约 `0.04 ms` 窗口，且拆小 `ubatch=1` 算子易降低 128 个 SM 的占用率，表现可能接近中性甚至微负，宜默认 `K_B = 0`。

2. **端侧统一内存政权——计算掩盖均衡与共享总线争用态（$\rho_\ell \ge 1$，以 Apple M4 / 移动 SoC 为代表）**：
   - Apple M4 统一内存带宽为 `120 GB/s`（内置闪存约 `3.9 GiB/s`），单层纯 GPU 计算约 `0.70～0.85 ms`，3 个缺失专家读取约 `1.26 ms`。此时 `2.7` 层计算窗口达 `2.1 ms` 以上（$\rho_\ell \approx 1.67 > 1$），计算时间足以完整掩盖闪存读取；同时 CPU、GPU 与 NVMe DMA 共同竞争同一根 LPDDR5X 总线：
     $$T_{\text{step, UMA}} \approx \sum_\ell \max\Bigl(T_\ell^{\text{GPU}}\bigl(1 + \delta_{\text{bus}}\bigr),\, T_{\text{fetch}}(\ell) - A_\ell^{\text{extra}}\Bigr)$$
   - **高弹性收益项**：`commit2` + `Split-Commit` 双缓冲提交 + **同层 `Shared / Wave-A / Wave-B` 拆波次重叠**（将计算掩盖窗推过临界线，彻底隐藏闪存延迟并逼近全常驻 `G0` 速度）、以及 **`UMA-Direct` 零拷贝 `preadv`**（消除暂存池 `memcpy` 对共享 LPDDR5X 总线的争用膨胀系数 $\delta_{\text{bus}}$）。
   - **温和弹性项**：原生 MTP 在 UMA 上虽能降低累计闪存读流量，但因单步已接近 LPDDR5X 算子访存带宽上限，其相对吞吐倍增幅度温和于 RTX 4090。

## 6. 专家缓存管理、偏斜配额与聚合 Prefill

1. **Prefill 尾部零 I/O 种子提升（消除首步冷启动悬崖）**：Prefill 阶段结束切换至 Decode 第 1 步时，引擎不再清空 `.dec` 窗口，而是统计 Prompt 末尾 $x$ 个 Token（默认 $x = 32 \sim 64$）激活频次最高的路由专家，直接从尚驻留在内存中的 Prefill 工作区**零磁盘 I/O** 拷入各层 `.dec` 槽位完成热启动。
2. **`LFU-Aging` 替换策略**：针对小容量专家窗口（每层 12～32 槽）中高频语法/骨干专家长期复用的幂律特性，槽位驱逐采用带周期衰减的频次优先策略（`score = (freq << 8) + recency_bonus`，每步或每固定周期右移衰减历史频次），并对所有处于 `kInFlight` 及已被跨层前瞻预订的槽位施加世代锁保护，严防“前脚预取、后脚被驱逐”。
3. **偏斜感知的非均匀层窗口配额（Skew-Aware Layer Quotas）**：实测表明 MoE 各层专家激活熵高度不均——无前瞻前驱的起始层（`L0, L1`）以及部分浅层/末层的专家分散度显著高于中间层。引擎支持在固定总槽位预算 $\sum_\ell W_\ell = W_{\text{total}}$ 下按层离线校准分配非均匀槽位 $W_\ell$，重点扩大 `L0, L1` 与高未命中谷底层配额，压平木桶最差层的 I/O 尖峰；在 UMA 设备短上下文场景下，还允许将未使用的 KV Cache 内存配额弹性借调给专家槽位池。
4. **Chunked LBA 合并顺序读 Prefill**：长上下文 Prefill 按块统计整层激活专家并集，按文件物理偏移升序排列并合并相邻区间，以大块顺序 DMA 读取配合 `Grouped GEMM` 一次性完成整块 Token 计算，最大化闪存顺序带宽利用率并压低首字延迟（TTFT）。

## 7. 冻结专家权重的两阶段自蒸馏算法

为消除跨 $S$ 层提前路由带来的分布偏移、同时避免重训或重量化数十 GiB 稀疏专家的高昂成本，前瞻路由头训练遵循 **100% 冻结原模型全部注意力、共享专家、原生路由器与路由专家权重** 的原则，分两阶段完成：

### 7.1 Stage A：单次前向全层并行路由分布蒸馏

令冻结的原模型为教师网络。每次前向传播输入校准序列，无梯度运行原模型一次即可同时采集所有层的早期输入特征 $\text{sg}(x_{\ell-S}^{\text{pre-MoE}})$（施加 `stop-gradient` 截断）与目标层原生路由器概率分布 $p_\ell^{\text{orig}}$。全模型所有 $\ell \ge S$ 的前瞻头（可选单层 Linear 或带 SiLU 瓶颈层的轻量两层 MLP）在单卡上一次并行更新，联合最小化全词表 KL 散度与 Top-$k$ 集合排序损失：
$$\mathcal{L}_{\text{StageA}} = \sum_{\ell=S}^{L-1} \Bigl(\mathrm{KL}\bigl(p_\ell^{\text{orig}} \,\|\, p_\ell^{\text{LA}}\bigr) + \lambda_{\text{topk}} \mathcal{L}_{\text{TopK}}\bigl(p_\ell^{\text{orig}}, p_\ell^{\text{LA}}\bigr)\Bigr)$$

### 7.2 Stage B：基于离线稀疏缓存的端到端输出自蒸馏功能补偿

由于 $\ell - S$ 层尚未经历中间 $S$ 层的特征变换，个别边界样本在 `commitS` 下不可避免存在少量专家替换（如 Top-8 中命中 7 个、替换 1 个近似专家）。Stage B 将全套前瞻头接入冻结主干图（各层实际按 `commitS` 承诺路由走前向并乘以前瞻门控权重 $\hat{w}_{\ell,e}$），使前瞻头学会微调门控权重配比以在功能上补偿残余专家差异：

- **离线缓存 Teacher Top-128 稀疏输出分布**：预先用冻结原模型跑一遍校准语料并落盘每个位置的输出词表 Top-128 概率与索引；Stage B 训练时无需双模型同驻显存，单张 24 GB～40 GB GPU 即可承载完整前向与仅针对前瞻头的轻量反向图；
- **端到端自蒸馏目标**：以缓存的原模型输出分布 $P_{\text{orig}}(y \mid x)$ 为软标签自蒸馏，辅以真实标签交叉熵与退火路由正则：
  $$\mathcal{L}_{\text{StageB}} = \alpha \cdot \mathrm{KL}\bigl(P_{\text{orig}}(y \mid x) \,\|\, P_{\text{commitS}}(y \mid x)\bigr) + (1 - \alpha)\cdot \mathcal{L}_{\text{CE}}(y) + \beta(t)\cdot \mathcal{L}_{\text{StageA}}$$

训练收敛后仅导出数十 MiB 的 `la.gguf` 路由头包，在一分钟内无损附加至原 `.les.gguf` 文件即可上线推理。
