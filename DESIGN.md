# MFlashKV-MoE (SSD-LLM) 系统与算法协同设计文档（DESIGN.md v3 — 经 MFlashKV 与 UMA 实证文献校准版）

> **项目定位**：面向受限显存/统一内存设备（2 GB～6 GB 预算）的 **零缺页直通 SSD 稀疏 MoE 推理与 2 层承诺前瞻（Committed Lookahead）协同加速系统**，同时支持 **独显四级异步 DMA（`Discrete-Staged`）** 与 **统一内存零拷贝事件门控（`UMA-Direct`：Apple M 系列 / 手机 SoC / PC 核显）** 双硬件范式。

## 1. 文献交叉审计：对标 MFlashKV 原文与 UMA 实证研究修正的五大流水线隐患

对照本地 `MFlashKV` 原论文（arXiv:2612.09588，第 4.2 节式 (1)–(2)、第 6 节缓存规划与冷启动预热、第 7.2 节图内异步提交、第 8.3 节图 15 拆解）以及 Apple Silicon UMA 开源实证（`TurboFieldfare` 103 组实验记录与 `InferSSD`），我们对初版流水线做了一次严格排雷，修正了以下 **5 个核心设计漏洞**：

### 隐患 1：`Selection`（前瞻打分与规划）不能阻塞源层 `L-2 MoE` 启动（对照 MFlashKV 式 (2) 与图 8）
- **原设计漏洞**：若在第 $\ell-2$ 层算完前瞻头 `LA` 后立刻插一个 CPU 同步栅栏跑 `process()`，GPU 必须排空停机等 CPU 规划完槽位才能启动 `L-2 MoE`，白白把 `Selection` 暴露在关键路径上。
- **MFlashKV 校准修正**：`L-2 MoE` 使用的是 $\ell-4$ 层早已定好的路由与已就绪槽位，**与 `LA(l <- l-2)` 毫无数据依赖**！必须严格落实 MFlashKV 式 (2) 的**双窗口正交分离**：
  1. **选择与规划窗口**：$T_\ell^{\text{sel}} \parallel T_{\ell-2}^{\text{MoE}}$（GPU 主流不中断直接进 `L-2 MoE`，前瞻 Top-$k$ 与槽位预约在侧流/异步事件上与 `L-2 MoE` 并行完成）；
  2. **闪存拉取窗口**：$T_\ell^{\text{fetch}} \parallel \left(T_{\ell-1}^{\text{Attn}} + T_{\ell-1}^{\text{MoE}} + T_\ell^{\text{Attn}} + T_\ell^{\text{WaveA}}\right)$。

### 隐患 2：单用户 `BS=1` 下单层计算短于读盘（Roofline 倒挂）与同层 Wave-A/B 垫刀扩展
- **物理核算**：MFlashKV 在云端跑 `BS=10..128`（单层计算 `0.5~2.2 ms`，32 块盘读 4KB 页仅 `0.14 ms`）；而在消费级单用户 `BS=1` 下，`Qwen3.6-35B-A3B` 单层纯计算在 L4 上仅 `~0.25 ms`、在 Apple M4 上约 `~0.41 ms`，但 `W=24` 下单层未命中约 `3` 个专家（`5.06 MiB`，`3.9 GB/s` SSD 需 `~1.3 ms`）。此时单纯靠 2 层跨层窗口（`0.50~0.82 ms`）仍不足以在 `BS=1` 完全吞掉 `1.3 ms` 读盘。
- **四重组合破局**：
  1. **同层两波次粗粒度重叠（Wave-A 垫刀，吸收 `TurboFieldfare` 实验结论）**：当执行到达第 $\ell$ 层 MoE 时，**不等待在途 I/O**，GPU 立即先发射 **Wave-A（常驻 Shared Expert + 已在缓存中的命中专家 $E_\ell^{\text{hit}}$，约占该层 FFN 算量的 `65%–75%`）**，只在 **Wave-B（未命中专家 $E_\ell^{\text{miss}}$）** 前等待 I/O 完成事件！这把可用掩盖窗口从 $2.0$ 层直接拉长到 **约 $2.7$ 层**（且只做粗粒度两波切分，避开 `TurboFieldfare` 实测负收益的逐专家细粒度发射）。
  2. **零废读承诺路由（`commit2`）+ LFU-Aging 缓存 + 非均匀层配额**：砍掉 `spec` 模式下 `18.5%~30%` 的误预取废读与在途双倍读，压低分子 $m_\ell$。
  3. **原生 MTP 微批验证（`ubatch=4`，利用 `Qwen3.6` 第 40 层自带 MTP 头）**：一次微批验证 4 个草稿 Token 时，未命中专家并集仅增长约 `1.8×`，但单层 GPU 计算时间放大 `2.5–3×` 且单步产出 `~3` 个 Token，使 $A_\ell > T_\ell^{\text{fetch}}$ 彻底跨过完全掩盖拐点。

### 隐患 3：并发 DMA 与主计算争抢共享内存带宽 / SLC（MFlashKV 第 8.3 节 & TurboFieldfare M5 Pro 反转坑）
- **文献实证警告**：MFlashKV 图 15 发现 Janus 后台盲目预读使并发 Attention 变慢 `1.5×`、MoE 变慢 `1.3×`；`TurboFieldfare` 在 M5 Pro 上发现激进投机预读反而拖慢端到端解码。在 UMA（共享 LPDDR5X 与系统级缓存 SLC）上，多余的 `memcpy` 或无效预读会直接抢走 GPU GEMV 的内存带宽！
- **修正设计**：① `commit2` 保证 **100% 读取皆为必用专家（0 字节无效带宽占用）**；② UMA 强制 `16 KiB` 页对齐零拷贝 `preadv` 直写最终槽位（消灭 Vulkan UMA 假独显双倍内存拷贝与 Linux `O_DIRECT` 回退 `memcpy`）；③ UMA I/O 工作线程限制在 `2–4` 个并绑定能效核（E-cores），避免抢占大核与打爆内存控制器写翻转。

### 隐患 4：Prefill → Decode 切换清空缓存导致前 20 步冷启动悬崖（对照 MFlashKV 第 6.3 节图 11）
- **现有代码漏洞**：`src/llama-moe-slot.cpp:2880` 在进入 Decode 第 1 步时调用 `clear_layer_cache` 把 40 层 `.dec` 窗口全部清零，导致首步 `0%` 命中（同步硬读 `540 MiB`），前 20 步命中率缓慢爬坡。
- **MFlashKV 式零 I/O 尾部种子预热（Prefill-Tail Seeding）**：借鉴 MFlashKV 图 11“用 Prefill 末尾 Token 选集预热可将首步命中率从 0% 拉到 74%–84%”的发现，在 Prefill 最后一个 chunk 处理末尾 $x$（默认 `16–64`）个 Prompt Token 时，统计各层高频激活专家，并将**此时正驻留在 Prefill 共享 Bank 内存里的对应专家直接拷入/提升进物理隔离的 `.dec` 窗口**（纯内存内操作，**0 额外 SSD I/O**），彻底削平首步冷启动悬崖。

### 隐患 5：纯按层均分 LRU 在层间偏斜与高频专家下的次优性（对照 MFlashKV 图 10 & FlashMoE / TurboFieldfare）
- **文献与实测对齐**：MFlashKV 图 10 证明各层未命中率严重偏斜（谷底浅层未命中是冷层的 2～6 倍，与我们实测 `Qwen3.6` 的 `L0=6.67, L1=5.46` vs `L14=2.34` 完全吻合）；`TurboFieldfare` 实测 **LFU（带新近度平局决胜）** 比纯 LRU 降低 `10.7%` 读盘耗时。
- **修正设计**：槽位替换升级为 **LFU-Aging（频次 + 步进衰减 + 承诺槽位世代锁 `reserved_step`）**，避免语法高频专家被偶发长尾专家冲掉；并支持基于实测未命中分布自动生成总槽位数不变的**非均匀层配额（Skew-Aware Layer Quota）**（对 `L0, L1` 无前驱层与浅层谷底倾斜高配额）。

## 2. 零缺页、零 Swap 直通 SSD 内存边界（双平台三层硬隔离）

1. **专家区零 `mmap` 映射**：Linux `--direct-io` 关闭 `use_mmap`；macOS 在常驻前缀加载后对 `[moe_region_begin, file_size)` 显式执行 `unmap_fragment`（`munmap`），17.13 GiB 专家区占 **0 虚拟地址空间**，从硬件 MMU 层面根除隐式缺页中断与内核顺序预读放大。
2. **双平台绕过 Page Cache**：Linux `O_DIRECT`（4 KiB 对齐）+ `POSIX_FADV_DONTNEED`；macOS 全程 `fcntl(fd, F_NOCACHE, 1)` + `POSIX_MADV_DONTNEED`。
3. **活跃内存物理锁页防 Swap**：独显使用 VRAM + `CUDA_Host` 锁页中转池；UMA 对 `16 KiB` 页对齐的 `.dec` 槽位缓冲与控制页执行 `mlock()`，阻断 `kswapd` / `vm_compressor` 换页，每次实验通过 `getrusage` 硬校验解码期 **`majflt_decode == 0`**。

## 3. UMA 设备专属时序设计（`UMA-Direct`：Apple M 系列 Metal + 手机/核显 Vulkan）

在统一内存设备（Apple M4、高通骁龙 Adreno 手机、AMD/Intel 核显）上，不仅没有 PCIe 总线拷贝，更核心的是 **CPU、GPU 与 NVMe/UFS DMA 控制器共享同一物理地址空间与硬件一致性缓存**。我们据此设计 **“预先定槽 + 零拷贝散写 + 硬件共享事件门控 + 同层两波垫刀”** 的五拍 UMA 专属时序：

1. **T0 — 非阻塞前瞻拍板（Layer $\ell-2$ Attention 尾，GPU 不停机）**：
   GPU 算完 `L-2 Attn` 后紧接执行 `LA(l <- l-2)` 轻量头（`< 10 µs`），将第 $\ell$ 层最终提交的 Top-$k$ ID 与门控权重直接写入统一内存控制页，触发轻量信号 `la_ready(step, l)`；**GPU 命令缓冲绝不在此处排空等待 CPU**，而是无缝继续执行 `L-2 MoE`（消费两层前早已就绪的槽位）。
2. **T1 — 能效核零拷贝查表与预先定槽（与 `L-2 MoE` 并行，约 `3 µs`）**：
   绑定在 E-core 的协调线程直接解引用统一内存指针读取 `Top-k ID`（0 API 拷贝），查询第 $\ell$ 层 LFU-Aging 表，划分为命中集 $E_\ell^{\text{hit}}$ 与缺失集 $E_\ell^{\text{miss}}$，**在读盘开始前就为每个缺失专家预订好目标 `.dec` 槽位号**（标 `kInFlight` 与世代保护），并将完整槽位索引表直接写回统一内存供 GPU 后续直接绑定。
3. **T2 — 闪存硬件 Scatter-Gather 直写 GPU 槽位（横跨 `L-2 MoE` 尾 + `L-1` 全层 + `L Attn`）**：
   常驻 E-core I/O 线程对 `16 KiB` 对齐的共享 GPU 槽位（Metal `MTLResourceStorageModeShared` / Vulkan UMA `HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL` 持久映射缓冲，修复 `ggml-vulkan` `is_host` 缺失与 Linux `O_DIRECT` 回退）发起 `preadv`（Linux/Android 可选 `io_uring` 注册固定缓冲）：NVMe/UFS DMA 一步把连续专家块散写进 `gate.dec / up.dec / down.dec`，**0 暂存池、0 `memcpy`**；全部返回后在内存原子推进 `MTLSharedEvent` / Vulkan Timeline Semaphore 至 `io_done(step, l)`。
4. **T3 — 同层 Wave-A 零等待垫刀（Layer $\ell$ Attention 后立即执行）**：
   GPU 算完 `L Attn`（及 `LA(l+2)`）后，**无需询问 CPU、无需等 `io_done(step, l)`**，立即先执行第 $\ell$ 层的 **常驻 Shared Expert + 已命中路由专家 $E_\ell^{\text{hit}}$**，白赚约 `0.7` 层 FFN 的额外掩盖窗口。
5. **T4 — GPU 硬件前端事件放行与 Wave-B 收尾**：
   仅在发射缺失专家分支 **Wave-B ($E_\ell^{\text{miss}}$)** 前，由 GPU 硬件命令处理器执行 `encodeWaitForEvent(io_done, step, l)`：若 `T2` 已在长达 `2.7` 层的窗口内完成，GPU **零停顿（`< 1 µs`）直接冲过栅栏**算完 Wave-B 并做残差归约；即使极端突发慢盘差最后一点尾巴，也仅原地等剩余尾差而不触发整图回退 CPU 重编码。

## 4. 两阶段自蒸馏（Self-Distillation）重训练设计（100% 冻结专家权重）

保持原模型注意力与 `17.13 GiB` 路由专家字节 **100% 冻结**（新训练的 `~76 MiB` 前瞻头通过 `convert_les_gguf.py attach` 1 分钟无损拼入原 `.les.gguf`）：
- **Stage A（全层并行路由分布 + Top-$k$ 蒸馏）**：参照 MFlashKV 第 5.1/5.5 节，对早期残差施加停止梯度 $\text{sg}(x_{\ell-S}^{\text{pre-MoE}})$ 并经独立可学习 RMSNorm 对齐尺度，单次前向并行训练全部 $\ell \ge S$ 层前瞻头（对比纯线性头与浅层低秩瓶颈头）。
- **Stage B（离线稀疏 Teacher Logits 缓存的端到端功能补偿自蒸馏）**：前向硬切换为承诺路由 $(z_\ell^{\text{la}}, \mathcal{E}_\ell^{\text{la}})$，利用离线缓存的教师模型 Top-128 输出概率分布优化 $D_{\text{KL}}(P_{\text{teacher}} \| P_{\text{commit}})$，自动微调命中主专家的混合门控权重以补偿末尾低权重专家差异。
