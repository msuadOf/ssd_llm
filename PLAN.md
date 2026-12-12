# MFlashKV-MoE (SSD-LLM) 实施与实验执行计划（PLAN.md v2）

> 本文档与 [`DESIGN.md`](./DESIGN.md) 严格对齐，锚定已完成的基线进度，并将接下来的**零缺页内存隔离、四级异步 `commitS` 流水线、分阶段时序剖析器、两阶段自蒸馏训练及论文实验矩阵**拆解为 **5 个工程工作包（WP1 ～ WP5）**。每完成一个工作包均通过编译测试、实测指标门槛并独立 Git 提交（前缀：`code:` / `bench:` / `plan:`），模型与结果统一归档至 Google Drive `MyDrive/ssd_llm/`。

## 0. 已完成基线里程碑回顾

- **[已完成] 仓库与跨平台底座（Commits `e0961e0` ～ `d9d5427`）**：
  - 独立仓库 `code/ssd_llm` 锚定 `baseline-les-76819dd`，打通 NVIDIA CUDA 离散显存 `make_alloc_only_buft`、64 KiB 对齐 `CUDA_Host` 锁页暂存池（`pinned_stage_pool`）与 Linux `O_DIRECT` 双描述符通道；
  - 修复上游 `.dec` 解码窗口预取槽位宽度不一致与 `window_mode` 复位 Bug（`7e4bae2`）；
  - 建立 **GitHub 代码工作簿同步 + Google Drive (`MyDrive/ssd_llm/{models,checkpoints,results}`)** 跨平台协同架构；
  - 在 Google Colab NVIDIA L4 上完成 `Qwen3.6-35B-A3B`（统一 `Q4_K` `18.98 GiB`）两轮 `O_DIRECT` 实测，拿到 `B0`（`6.03 tok/s`）、`真 B1`（`W=24: 11.70 tok/s`、`W=32: 13.03 tok/s`）与 `真 B2`（`W=24: 10.44 tok/s`，揭示 1 层未训投机 `+24.5%` 读盘放大、在途重复读与 `23.2%` 丢包反超现象），为后续方案提供了确凿实验起点。

## WP1：零缺页 / 防 Swap 直通 SSD 硬化 + 对标 MFlashKV 的微秒级流水线时序探针

### 目标
在动前瞻调度器之前，先把“内存/磁盘边界”和“流水线显微镜”一次性装好：确保在 Linux 与 macOS 上均实现 **0 专家区 `mmap`、0 硬缺页中断（`majflt_decode == 0`）、0 Swap 换页污染**，并能输出 MFlashKV 论文同款的分阶段流水线时序拆解表。

### 具体修改文件与源码定位
1. **专家区零 `mmap` 与防 Swap 锁页硬化**：
   - `src/llama-mmap.cpp` & `src/llama-model-loader.cpp`（第 `566–582`、`1673–1705` 行）：
     - 在 macOS 上使 `--direct-io` 对 `llama_file` 同步启用 `fcntl(fd, F_NOCACHE, 1)`；
     - 当 `moe_region_begin != (size_t)-1` 且仍启用前缀 `mmap` 时，在 `init_mappings` 后立即调用 `mapping->unmap_fragment(moe_region_begin, file->size())` 解除 `[moe_region_begin, EOF)` 的虚拟地址映射，并对 `expert_fd` 调用 `posix_fadvise(fd, moe_region_begin, 0, POSIX_FADV_DONTNEED)` 驱逐历史残留 Page Cache；
   - `src/llama-moe-slot.cpp`（`init()` 槽位缓冲区初始化处）：
     - 对主机可寻址槽位缓冲（macOS Metal UMA / CPU）新增 `LLAMA_MOE_MLOCK_SLOTS=1`（及跟随 `--mlock`）支持，对 `.dec` 与 `bank` 槽位池执行 `mlock()` 锁页（失败时打印 `ulimit -l` 提示并安全继续），彻底阻断 macOS `vm_compressor` 或 Linux `kswapd` 将活跃槽位换入 Swap。
2. **微秒级流水线阶段探针（Pipeline Stage Profiler）**：
   - `src/llama-moe-slot.h` & `src/llama-moe-slot.cpp`：
     - 新增 `struct layer_stage_metrics` 与环形采样表（由 `LLAMA_MOE_PROFILE_STAGES=1` 或 `--moe-profile-stages <csv_path>` 激活）；
     - 精确打点每层 `t_enq`、`t_io_start`、`t_io_end`、`t_h2d_end`、`t_consume` 以及每步 `t_layer_enter[l]` / `t_moe_enter[l]` / `t_layer_exit[l]`；
     - 在 Decode 起点（warmup 与 prefill 结束后）与终点调用 `getrusage(RUSAGE_SELF)` 精确统计 `majflt_decode` 与 `minflt_decode`；
     - 自动导出 `pipeline_stages.csv`（逐层逐 Token 明细）并在日志末尾打印汇总指标：
       `T_window`、`T_queue`、`T_ssd`、`T_h2d`、`T_slack`、`T_stall_join`、`T_stall_sync`、掩盖效率 $\eta_{\text{hide}}$、裕度比 $\rho_{\text{span}}$、带宽负载率 $\theta_{\text{bw}}$ 与 `majflt_decode`。
3. **评测脚本上下文与剖析升级**：
   - `scripts/colab_bench.sh`、`scripts/colab_cli_baseline.sh`、`scripts/mac_bench.sh`：默认显式传入 `-c ${CTX_SIZE:-4096}`（防止 `-fit on` 自动占满 256K 上下文虚增 5.3 GiB KV 显存），并接入 `bench/plot_pipeline_timeline.py` 自动汇总各阶段时间占比。

### WP1 验收门槛
- 本机 M4 与 Colab L4 编译通过；跑 `真 B1` / `真 B2` 时 `majflt_decode == 0`，峰值显存回到真实 `3.6～4.3 GiB`（`-c 4096`），且 `pipeline_stages.csv` 能清晰看到 `B2` 的 `T_stall_join`、`T_queue` 与重复读字节计数。

## WP2：四级解耦异步流水线 + 参数化跨度 `commitS`（默认 $S=2$）C++ 引擎实现

### 目标
在 C++ 引擎内完整复现 MFlashKV 的承诺式前瞻与四级硬件流水线重叠，消灭在途重复读、消灭 `pfskip` 丢包、解耦 `pread` 与 `h2d` 线程，并打通 `--moe-lookahead-mode {off,spec1,spec2,commit2}` 与 `--moe-lookahead-span S`（$S \in \{1,2,3,4\}$，默认 $2$）。

### 具体修改文件与源码定位
1. **命令行开关与前瞻张量注册**：
   - `include/llama.h`、`common/common.h`、`common/arg.cpp`：新增 `--moe-lookahead-mode {off,spec,commit}` 与 `--moe-lookahead-span <1..4>`（保留 `spec1`/`spec2`/`commit2` 快捷别名）；
   - `src/llama-arch.h`、`src/llama-arch.cpp`：新增前瞻路由器张量枚举：
     - `LLM_TENSOR_FFN_GATE_INP_LA`（`blk.%d.ffn_gate_inp_la.weight`，线性头）
     - `LLM_TENSOR_FFN_GATE_INP_LA_NORM`（`blk.%d.ffn_gate_inp_la_norm.weight`，可选独立 RMSNorm）
     - `LLM_TENSOR_FFN_GATE_INP_LA_DOWN` / `UP`（`blk.%d.ffn_gate_inp_la_down/up.weight`，可选低秩残差瓶颈 MLP 头）
     注册至 `qwen35moe`、`olmoe`、`gemma4`、`qwen4exp`、`minicpm5_moe`；
   - `src/llama-model.cpp`：放开模型加载器对前瞻张量的架构限制，读取 `les.moe.layout` 中的 `"predictor": {"kind": "committed_lookahead", "scope": S}` 元数据自动匹配默认跨度 $S$。
2. **四级解耦流水线与在途合并（核心重构 `src/llama-moe-slot.cpp`）**：
   - **多槽环形任务队列**：将 `lookahead_expert_prefetch` 的单布尔槽升级为容量 `16` 的 `std::deque<prefetch_batch>`，彻底令 `pfskip == 0`；
   - **逐专家在途状态表与 Join**：在 `layer_state` 中新增 `std::vector<int32_t> expert_inflight_slot`（初始化 `-1`）与 `std::condition_variable inflight_cv`。
     - `claim_slot_in_window` 认领槽位时同步设置 `expert_inflight_slot[e] = slot` 及 `pin_until_step[slot] = cur_step`（保护跨 $S$ 层已就绪/在途专家不被中间层淘汰）；
     - 若主线程 `process(layer)` 到达时发现所需专家 `expert_inflight_slot[e] >= 0`，**绝不重新发起第二次 `pread`**，而是直接等待该专家 `publish_slot_in_window` 完成并记入 `T_stall_join`；
   - **`pread` 与 `h2d` 双级线程池解耦**：
     - 常驻 `nvme_reader_pool`（`4～8` 线程，启动时创建一次）：从环形任务队列取缺失专家，`O_DIRECT` / `F_NOCACHE` `pread` 至 `pinned_stage_pool` 槽位；在 UMA 路径直接零拷贝发布，在 CUDA 离散显存路径推入 `h2d_ready_queue` 后立刻去读下一个专家；
     - 常驻 `h2d_uploader_pool`（`1～2` 线程，独立 `cudaStreamPerThread`）：消费 `h2d_ready_queue`，将单专家连续块异步 DMA 拷入 `.dec` 显存槽位，同步完成后归还 `pinned_stage_pool` 槽位并触发 `publish_slot_in_window` + `inflight_cv.notify_all()`；
   - **发射置顶**：在 `process(il)` 中，进入函数后**第一时间先触发 `arm_lookahead(il + S, pred_ids)`**，再处理当前第 `il` 层的槽位映射或 `join`。
3. **跨 $S$ 层提交式计算图接线（`qwen35moe.cpp` 首发，同步接入 `olmoe.cpp`）**：
   - `src/models/qwen35moe.cpp`（`build_arch_graph`）：
     - 维护 `std::vector<ggml_tensor *> committed_logits(n_layer, nullptr);`；
     - 在第 `il` 层算完 `attn_post_norm`（及残差 `ffn_residual`）后，若 `il + S < n_transformer_layers` 且启用了 `spec` 或 `commit`：
       计算第 `target = il + S` 层的前瞻 logits（若模型带重训 `ffn_gate_inp_la` 则用重训头，否则支持回退使用 `layers[target].ffn_gate_inp` 做未训消融 `B3`！），在 Decode 时取 `ggml_argsort_top_k(..., n_expert_used)` 通过 `moe_slots->set_lookahead_pred(topk, target)` 绑定到第 `il` 层槽位算子提前发射；
     - 当循环到达第 `il >= S` 层的 `build_layer_ffn` 时：若模式为 `commit`，直接向 `build_moe_ffn` 传入 `gate_inp = nullptr, probs_in = committed_logits[il]`，**完全跳过原路由器且保证 Prefill/Decode 一致、0 废读、0 Fix-up**！
   - 同步抽取公共流式槽位加载辅助函数接入 `src/models/olmoe.cpp`（16 层 64 选 8，`4.1 GB`），以便用 `OLMoE-1B-7B` 极速验证训练与推理闭环。

### WP2 验收门槛
- 在未重训权重回退下直接跑 `Qwen3.6-35B-A3B` 的 `--moe-lookahead-mode commit --moe-lookahead-span 2`（先验测试系统流水线本身）：
  - `pfskip == 0`，重复读盘次数 `dup_reads == 0`，无效投机废读 `wasted_pf_bytes == 0`；
  - 对比 `真 B1` 与 `真 B2`，观察纯系统级 `commit2` 的每步读盘量回落至与 `B1` 相当、且关键路径暴露 I/O 时间被双层流水线显著削减！

## WP3：两阶段自蒸馏（Self-Distillation）重训练与 GGUF 无损缝合套件（`train/`）

### 目标
构建支持 **`OLMoE-1B-7B`（快速验证）** 与 **`Qwen3.6-35B-A3B`（30B 级主力）** 的两阶段自蒸馏训练流水线，全部路由专家 100% 冻结，检查点与导出的 `la2` 路由器权重自动持久化到 Google Drive `MyDrive/ssd_llm/{checkpoints,models}/`，1 分钟 `attach` 进现有 `.les.gguf`。

### 具体文件规划（`code/ssd_llm/train/`）
1. **`train/arch_hooks.py`（模型钩子与前瞻头模块）**：
   - 定义 `LookaheadRouterBank`（支持 `--head-type {linear,mlp}`、可配置跨度 `--span S`，默认 `S=2`，使用原层 `ffn_norm` 与原路由器权重热启动初始化）；
   - 实现 `Qwen35MoEHookAdapter`（适配 HuggingFace `Qwen/Qwen3.6-35B-A3B`）与 `OLMoEHookAdapter`（适配 `allenai/OLMoE-1B-7B-0924`）：
     - **采集模式（Stage A）**：单次 Teacher 前向提取所有层的 `(sg(h_{l-S}^{post_attn}), z_l^{orig})`；
     - **承诺替换模式（Stage B）**：monkey-patch 第 $\ell \ge S$ 层 MoE 模块的门控入口，使其直接消费 `LookaheadRouterBank[l](sg(h_{l-S}))` 的 Top-$k$ 索引与门控权重（带 Straight-Through 梯度通路），全量专家参数 `requires_grad_(False)`。
2. **`train/distill_stage_a.py`（Stage A：全层并行路由分布 + Top-$k$ 自蒸馏）**：
   - 支持 `--load-in-4bit` / `--load-in-8bit` / `bf16` 加载冻结主干（单张 24 GB 4090 或 Colab L4/A100 均可直接跑 `Qwen3.6-35B-A3B` 的 Stage A！）；
   - 流式加载校准混合语料（FineWeb-Edu + SmolTalk + 代码 + 中文子集），单步同时反传全部 $L-S$ 个前瞻头的 $\tau^2 D_{\text{KL}} + \alpha \mathcal{L}_{\text{TopK-CE}}$；
   - 每 200 步记录逐层 `Recall@8`、`Top-1 一致率` 与 `KL` 曲线，并自动保存检查点至 `MyDrive/ssd_llm/checkpoints/`。
3. **`train/distill_stage_b.py`（Stage B：端到端输出 Logits 自蒸馏功能补偿）**：
   - 双前向（或预先缓存 Teacher Top-128 稀疏输出 Logits 以省去一半显存与算力！——**关键显存优化**：提前离线缓存校准集 Teacher 的 Top-128 输出 token 概率只需几百 MB，Stage B 训练时无需同时驻留两份模型，单张 Colab A100 40GB/80GB 或 G4 96GB 即可轻松跑通 35B MoE 的端到端自蒸馏！）；
   - 优化 $\tau_{\text{out}}^2 D_{\text{KL}}(P_{\text{teacher}} \| P_{\text{commit}}) + \beta \mathcal{L}_{\text{CE}} + \lambda \mathcal{L}_{\text{StageA}}$，仅更新 `LookaheadRouterBank`（及可选每层 `ffn_norm` 向量）。
4. **`train/export_la_gguf.py` & `tools/moe/convert_les_gguf.py` 扩展**：
   - 将训练好的 `LookaheadRouterBank` 导出为 `Qwen3.6-35B-A3B-la2.gguf`（约 `76 MiB`）；
   - 扩展 `convert_les_gguf.py` 的 `read_predictor` / `attach` 支持 `ffn_gate_inp_la*.weight` 与 `"predictor": {"kind": "committed_lookahead", "scope": S}`，在不重跑量化的前提下 60 秒内字节级拼接生成 `Qwen3.6-35B-A3B-q4k-la2.les.gguf` 并存入云盘 `MyDrive/ssd_llm/models/`。
5. **`notebooks/colab_train_la2.ipynb`**：
   - 纳入 GitHub 仓库的 Colab 直连训练工作簿（一键挂载云盘、拉取最新代码、断点续训 Stage A + Stage B、自动导出并 `attach` 生成带 `la2` 的 `.les.gguf` 写回云盘）。

### WP3 验收门槛
- 先在 `OLMoE-1B-7B` 上 1 小时内跑通 Stage A + Stage B + `attach` + C++ `commit2` 端到端闭环，验证 `llama-perplexity` WikiText-2 PPL 相比未训硬提交大幅恢复（相对原模型 $\Delta\text{PPL} \le 1.5\%$）；
- 随后在 Colab A100 / G4（或 4090 服务器）完成 `Qwen3.6-35B-A3B` 的 Stage A + Stage B 自蒸馏与 `.les.gguf` 缝合。

## WP4：对标 MFlashKV 的流水线时序评估与自适应调优实验（Span $S$ × 异构窗口 $W_\ell$）

### 目标
用 WP1 埋好的微秒级时序探针，系统性检验流水线各阶段重叠是否合理，并用数据驱动流水线参数调优（产出论文中最具说服力的系统剖析章节）。

### 实验与调优闭环步骤
1. **分阶段延迟瀑布图 / 甘特图实测（Colab L4 & 本地 M4 Metal & 4090 NVMe）**：
   - 在同一硬件上对比 `B1 (off)`、`B2 (spec1)`、`B3 (spec2 未提交)`、`Ours (commit2)` 的每层时间分解（$T_{\text{comp}}, T_{\text{queue}}, T_{\text{ssd}}, T_{\text{h2d}}, T_{\text{stall\_join}}, T_{\text{stall\_sync}}$）。
2. **前瞻跨度扫描实验（$S \in \{1, 2, 3\}$ 合理性检验）**：
   - 测量跨度从 $S=1 \to 2 \to 3$ 时：
     - 系统侧掩盖效率 $\eta_{\text{hide}}$ 与裕度比 $\rho_{\text{span}}$ 的提升曲线；
     - 算法侧自蒸馏后 `Recall@8` 与 WikiText-2 PPL 随跨度 $S$ 的衰减曲线；
     - 找到 **“系统延时掩盖收益 vs 跨层预测精度损失” 的帕累托最优跨度 $S^\star$**（定量验证 $S=2$ 在哪些硬件/微批下已完全掩盖，哪些场景下 $S=3$ 或异构窗口更优）。
3. **非均匀按层窗口调优（解决 `L0/L1` 起始边界与浅层高 Miss）**：
   - 基于实测逐层未命中率 $m_\ell$，用动态规划/贪心分配器自动生成总槽位数严格相等的 `LLAMA_MOE_LAYER_WINDOWS`（例如把总预算 `40 × 24 = 960` 槽重分配为 `L0,L1=80`，`L2..L5=36`，深层 `L10..L35=18`），实测对比均匀窗口 vs 非均匀窗口下的 $\theta_{\text{bw}}$ 下降幅度与端到端 TPOT 收益。

## WP5：论文全矩阵消融实验（吞吐、尾延迟、内存预算、PPL 与下游精度）

在固定 `-c 4096`、`majflt_decode == 0`（真 `O_DIRECT` / `F_NOCACHE` + `mlock`）和同一份量化专家字节下，完成三大论文主表与配图：
1. **主表 1（跨显存/内存预算 `2.0 GB / 3.0 GB / 4.0 GB / 6.0 GB` vs `G0` 全驻留）**：在 Colab L4/T4/A100、4090 服务器与本地 Apple M4 Mac 上对比 `B0 / B1 / B2 / B3 / Ours (commit2 + 非均匀窗口)` 的 Prefill TTFT、Decode tok/s、TPOT P50/P99 与关键路径暴露 I/O 占比。
2. **主表 2（自蒸馏精度消融表）**：对比 `Original (G0/B1)`、`Untrained Commit-2`、`Stage A Only (Linear vs MLP)`、`Stage A + Stage B (Output-Logit Self-Distillation)` 在 WikiText-2 PPL、C-Eval / MMLU / GSM8K / HumanEval 子集上的精度保持率。
3. **主图 3（对标 MFlashKV 的流水线阶段重叠剖析图）**：展示四级解耦流水线下 `GPU Compute`、`NVMe O_DIRECT Read`、`Pinned H2D DMA` 三条硬件轨道的重叠占空比与 $T_{\text{slack}}$ 分布。

## 执行推进顺序

按“**先装显微镜与零缺页隔离 $\to$ 再通 C++ 四级 `commitS` 流水线 $\to$ 小模型 1 小时训通自蒸馏闭环 $\to$ 35B 主力模型自蒸馏与流水线时序调优**”的节奏稳步推进：
1. **第一步（立即启动 WP1 + WP2）**：先在本机完成零缺页硬化、分阶段微秒级时序探针与四级解耦 `commitS` C++ 流水线改造，本机编译验证后在未训权重上先实测验证 `pfskip=0`、`dup_reads=0`、`majflt_decode=0` 与阶段重叠探针输出；
2. **第二步（启动 WP3）**：编写 `train/` 两阶段自蒸馏套件，先在 `OLMoE-1B-7B` 上极速打通 Stage A + Stage B + `attach` 验证 PPL 恢复，再在 Colab A100/G4 或 4090 上训练 `Qwen3.6-35B-A3B` 的 `la2` 路由器并写入云盘；
3. **第三步（启动 WP4 + WP5）**：基于探针采集的数据评估 $S=1,2,3$ 与非均匀窗口重叠效率，定型最优配置并产出全套论文图表。
