# MFlashKV-MoE (SSD-LLM) 系统与算法协同设计文档（DESIGN.md v3.1 — 双流水线形式化排雷定稿版）

> **项目定位**：面向受限显存/统一内存设备（2 GB～6 GB 预算）的 **零缺页直通 SSD 稀疏 MoE 推理与 2 层承诺前瞻（Committed Lookahead）协同加速系统**，同时支持 **独显逐专家微流水 DMA（`Discrete-Staged`）** 与 **统一内存双提交双水位零拷贝（`UMA-Direct`：Apple M 系列 / 手机 SoC / PC 核显）** 双硬件范式。

## 1. 实测问题锚定与两轮流水线审计排雷记录

在 `Qwen3.6-35B-A3B`（统一 `Q4_K` `18.98 GiB`，单专家 `1.6875 MiB`）与 Colab L4（`O_DIRECT`）实测中，被动窗口 `真 B1`（`W=24: 11.70 tok/s`、`W=32: 13.03 tok/s`）使无缓存 `B0`（`6.03 tok/s`）翻倍，而未重训 1 层投机 `真 B2`（`W=24: 10.44 tok/s`）因 `+24.5%` 读盘放大、在途重复读与 `23.2%` `pfskip` 丢包发生负优化。

结合 `MFlashKV`（arXiv:2612.09588）、`TurboFieldfare`（103 组 UMA 实验）及对 `ggml` 调度器（`ggml-backend.cpp`、`ggml-metal.cpp`、`llama-graph.cpp`）的逐行核查，我们排除了初版设计的 **5 项深层时序与并发竞态漏洞**：

1. **修正独显“整层攒批搬运气泡（Layer Store-and-Forward Bubble）” $\to$ 改为逐专家 `pread`/`H2D` 微流水**：
   - **漏洞**：若等第 $\ell$ 层全部 $m_\ell$ 个缺失专家 `pread` 完才启动 `PCIe H2D`，前 $m_\ell - 1$ 个专家读盘期间 PCIe DMA 完全闲置，总耗时为 $m_\ell t_{\text{ssd}} + m_\ell t_{\text{h2d}}$。
   - **修正**：常驻 NVMe 线程每读完 **1 个专家**立刻推入 `h2d_ready_queue` 由独立 `cudaStream` 并发上传，使前 $m_\ell - 1$ 个专家的 `H2D` 完全隐藏在后续专家的 `pread` 之下，整层拉取耗时压缩至 $m_\ell t_{\text{ssd}} + \mathbf{1}\cdot t_{\text{h2d}}$。
2. **修正 UMA“虚大选择窗白扔 `L-2 MoE` 时间”与时间轴倒置**：
   - **漏洞**：MFlashKV 需扫百万历史 KV 索引才占满 `L-2 MoE` 选择窗；而 MoE 前瞻头仅 `[2048, 256]` 向量乘（GPU `< 8 µs`）+ E-Core 8 项查表（`~2 µs`）。若拖到 `L-2 MoE` 结束才发 `preadv` 会白扔整块 `L-2 MoE` 窗口。
   - **修正**：`LA` 一结束（`~2 µs` 查表后）立即发射 `preadv`，吃满 **99% 的 `L-2 MoE` + 100% 的 `L-1` 全层 + 100% 的 `L Att` + `L Wave-A`**（合计约 `2.7` 层掩盖窗口）。
3. **显式建模稳态跨层 I/O 队列接力关系 $t_{\text{io\_start}}(\ell) = \max(t_{\text{enq}}(\ell),\, t_{\text{io\_end}}(\ell-1))$**：
   - 真实稳态下第 $\ell$ 层在 $t_{\text{enq}}(\ell)$ 入队时，SSD 可能仍在收尾 $\ell-3$ 层触发的第 $\ell-1$ 层末尾专家；一旦 $\ell$ 层读完，已在 $\ell-1$ 入队的 $\ell+1$ 层无缝接力上盘，两者差值即为排队延迟 $T_{\text{queue}}(\ell)$。
4. **修正 Metal/Vulkan“同 CommandBuffer 锁死 `LA` 完成通知” $\to$ 双缓冲流水提交（Split-Commit Pipelining）**：
   - **漏洞**：若把 `L-2 Att + LA(L)` 与 `L-2 MoE` 放进同一个未提交的 `MTLCommandBuffer`，GPU 要等 `L-2 MoE` 跑完才触发回调/事件，导致 E-Core 无法在 `L-2 MoE` 期间并发跑 `preadv`。
   - **修正**：将 `CB_A(L-2 Att + LA)` 先行 `commit`（挂载 `MTLSharedEvent` 信号，**绝不调 `waitUntilCompleted`**），主线程紧接着把 `CB_B(L-2 MoE)` 连续 `commit` 进同一 `MTLCommandQueue`。GPU 在 `CB_A -> CB_B` 间硬件无缝衔接（`< 3 µs`），而 E-Core 在 `CB_A` 完成瞬间即被唤醒并发启动 `preadv`。
5. **修正固定切分 `Wave-A / Wave-B` 的“门控权重错位”与“突发 `n_miss > K_B` 脏读竞态” $\to$ 同步置换 + 双水位事件门控**：
   - **权重同步置换**：`ggml` 静态图要求 `Wave-A`（前 $K_A=5$ 路由槽）与 `Wave-B`（后 $K_B=3$ 路由槽）维度固定。`T1` 将命中专家排前、缺失专家排后写入 `permuted_slot_ids[8]` 时，**同步按同一置换重排写入 `permuted_weights[8]`**，严防权重乘错专家。
   - **双水位单调事件（Dual-Watermark Event）防脏读**：常驻 **Shared Expert** 完全不依赖路由槽位，在 `L Att` 后**绝对零等待**先行发射；对于路由专家，I/O 池优先读取溢出到 `Wave-A` 的缺失专家并推进水位 `ev = 2*seq + 1`（**稳态 $n_{\text{miss}} \le 3$ 无溢出时，`T1` 当场直接置 `ev = 2*seq + 1`，故稳态下路由 `Wave-A` 依然零等待**；突发 $n_{\text{miss}} > 3$ 时自动挡住脏读！），`Wave-B` 缺失专家全部落槽后推进水位 `ev = 2*seq + 2`。

## 2. 零缺页、零 Swap 直通 SSD 内存边界（三层硬隔离）

1. **专家区零 `mmap` 映射**：Linux `--direct-io` 关闭 `use_mmap`；macOS 在常驻前缀加载后对 `[moe_region_begin, file_size)` 显式调用 `unmap_fragment`（`munmap`），专家区占 **0 虚拟地址空间**，根除隐式缺页中断与内核顺序预读放大。
2. **双平台绕过 Page Cache**：Linux `O_DIRECT`（4 KiB 对齐）+ `POSIX_FADV_DONTNEED`；macOS 全程 `fcntl(fd, F_NOCACHE, 1)` + `POSIX_MADV_DONTNEED`。
3. **活跃内存物理锁页防 Swap**：独显使用 VRAM + `CUDA_Host` 锁页池；UMA 对 `16 KiB` 页对齐的 `.dec` 槽位缓冲与控制页执行 `mlock()`，每次实验用 `getrusage` 硬校验解码期 **`majflt_decode == 0`**。

## 3. 双硬件范式精确流水线时序规范

### 3.1 独显范式（`Discrete-Staged`：CUDA L4 / T4 / A100 / 4090）
- **控制流**：`stream_compute` 算完 `L-2 Att + LA(L)` 后记录 `cudaEvent ev_la`，**不阻塞 `L-2 MoE` 入流**；协调线程同步 `ev_la` 取回 32 字节 Top-8，完成 LFU-Aging 查表、按 `[Hit 排前 | Miss 排后]` 同步置换 `(slot_ids, weights)` 并预订 `.dec` 槽位（标 `kInFlight`）。
- **逐专家微流水数据流**：
  1. `nvme_reader_pool`（4 常驻线程）在 `L-1` 读盘收尾后立即接力对 `L` 层缺失专家 $e_1, \dots, e_m$ 执行 `O_DIRECT pread` 读入 `CUDA_Host` 锁页环（按 `[Wave-A 溢出专家 -> Wave-B 专家]` 优先级排序）；
  2. 每读完 **1 个专家** $e_j$，立刻推入 `h2d_queue`，由独立 `stream_h2d` 并发执行 `cudaMemcpyAsync` 上传至 `.dec` 显存槽位（与 $e_{j+1}$ 的 SSD `pread` 及 GPU 主流计算**三路重叠**）；
  3. `Wave-A` 所需专家上传完在 `stream_h2d` 记录 `ev_waveA`（无溢出时在规划期直接标记完成），`Wave-B` 上传完记录 `ev_waveB`；
  4. `stream_compute` 到第 `L` 层后先无条件算 `Shared Expert`，再 `cudaStreamWaitEvent(ev_waveA)` 算 `Routed Wave-A`，最后 `cudaStreamWaitEvent(ev_waveB)` 算 `Routed Wave-B` 并归约。

### 3.2 统一内存范式（`UMA-Direct`：Apple M4 Metal / 手机 Adreno 与 PC 核显 Vulkan）
- **双提交无停顿前端**：`CB_A(L-2 Att + LA)` 写统一内存控制页并触发 `MTLSharedEvent / VkSemaphore` 后立即 `commit`，`CB_B(L-2 MoE)` 紧随其后预提交进同一硬件队列，GPU 零排空续跑。
- **零拷贝直落槽位与双水位放行**：
  1. E-Core 线程（`~2 µs`）指针直读统一内存 `Top-8`，完成 LFU-Aging 查表、`(slot_ids, weights)` 同步置换与槽位预订；若 $n_{\text{miss}} \le K_B$，当场推进 `io_event = 2*seq + 1`；
  2. E-Core I/O 池（2～4 线程）对 `16 KiB` 对齐的共享 GPU 槽位（修复 Vulkan UMA `is_host` 与 Linux `O_DIRECT` 回退）执行 `preadv` 硬件 Scatter-Gather 直写 `gate.dec / up.dec / down.dec`（**0 暂存池、0 `memcpy`**）；`Wave-A` 溢出读完（若有）推进 `2*seq + 1`，`Wave-B` 全部读完推进 `2*seq + 2`；
  3. GPU 到第 `L` 层后：**`Shared Expert` 绝对零等待开算** $\to$ 硬件命令前端检查 `2*seq + 1` 放行 `Routed Wave-A` $\to$ 检查 `2*seq + 2` 放行 `Routed Wave-B`，全程无需退回 CPU 主线程重编码。

## 4. 缓存冷启动消除与两阶段自蒸馏（100% 冻结专家权重）

- **Prefill 尾部零 I/O 种子预热 + LFU-Aging + 偏斜层配额**：Prefill 末尾 `32～64` Token 结束转 Decode 时，将尚在内存 Prefill Bank 中的高频专家零 I/O 拷入 `.dec` 窗口消除首步 `0%` 命中悬崖；采用 `LFU-Aging` 替换并向 `L0, L1` 无前驱层与浅层谷底倾斜配额。
- **两阶段自蒸馏**：100% 冻结原模型注意力与 `17.13 GiB` 路由专家字节；Stage A 单次前向全层并行蒸馏 $\text{sg}(x_{\ell-S}^{\text{pre-MoE}})$ 路由分布与 Top-$k$，Stage B 利用离线缓存的 Teacher Top-128 输出概率做端到端功能补偿自蒸馏，`convert_les_gguf.py attach` 1 分钟无损拼入原 `.les.gguf`。
