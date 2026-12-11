# SSD-LLM 系统设计文档（DESIGN.md）

> **项目定位**：面向消费级受限显存/统一内存设备（2 GB～6 GB 预算）的 **SSD 驻留 MoE 大模型推理与算法-系统协同加速引擎**。
> **基线底座**：基于 `tc-mb/llama.cpp-omni`（基线锚点 tag：`baseline-les-76819dd`）的 `LES`（Lookahead Expert Scheduling）单文件连续专家流式引擎构建，保留完整上游 Git 历史并独立维护。

## 1. 核心问题与总体思路

在端侧与消费级设备（手机 SoC、轻薄本统一内存、单张受限显存独显）部署 30B+ 级稀疏 MoE 大模型（如 `Qwen3.6-35B-A3B`、`Qwen4-35B-A3B`、`Gemma-4-26B-A4B`）时，路由专家权重占总体积的 **85%～92%**，而单 token 解码每层仅激活 **3%～12.5%** 的专家（如 256 选 8 或 128 选 8）。将全量专家权重留在 NVMe/UFS 闪存、仅按需把激活专家流式拉入显存槽位，是突破内存墙的最优解，但现有开源方案普遍卡在两个核心瓶颈：

1. **响应式读盘阻塞（无掩盖或单层投机猜错）**：标准推理要等第 $\ell$ 层注意力算完后才能算出第 $\ell$ 层路由结果；现有单层前瞻（拿第 $\ell-1$ 层激活猜第 $\ell$ 层路由）在跨层注意力分布突变时会产生 **20%～35% 的路由猜错率**，猜错的专家仍会掉回关键路径同步阻塞 GPU，且基线 `lookahead_expert_prefetch` 在后台单槽繁忙时直接丢弃了约 **22%** 的预取请求（`src/llama-moe-slot.cpp:188, 688`）。
2. **跨平台 I/O 与异构显存断层**：基线 `LES` 仅在 macOS 实现了可选 `F_NOCACHE`（默认关闭，容易被系统 Page Cache 虚标成绩），缺少 Linux / Android `O_DIRECT`；同时硬性要求专家槽位缓冲区 `is_host_addressable == true`（`src/llama-moe-slot.cpp:259`），导致在 RTX 4090 等独立显卡的 CUDA 显存上直接抛异常退出。

### 我们的「缝合 + 协同重训」核心方案

我们不重复造底层 GGUF 解析器与算子轮子，而是直接复用 `LES` 已验证的**单文件页对齐 `expert-major` 连续存储布局**与 **GPU 原生窗口槽位计算（`.dec` 视图）**，在其之上完成两件事：

1. **算法侧（复现并迁移 MiniMax `MFlashKV` 的 2 层前瞻协同训练）**：
   参考 `MFlashKV`（arXiv:2612.09588）将稀疏索引分支提前 2 层输入、推理时**直接提交不再重算**的思想，对开源 MoE 模型（从 `OLMoE-1B-7B` 起步验证，扩展至 `Gemma-4-26B-A4B`、`Qwen3.6-35B-A3B`、`Qwen4-35B-A3B`）的第 $\ell \ge 2$ 层路由器进行轻量级重训练，使其直接吃第 $\ell-2$ 层 FFN 前残差激活并输出第 $\ell$ 层的**最终提交路由（Committed Top-$k$）**。
2. **系统侧（双层无损异步 I/O 流水线 + UMA/独显双模槽位 + 全平台 Direct I/O）**：
   把第 $\ell$ 层的 SSD 专家读取提前到第 $\ell-2$ 层发射，用 **$T_{\ell-2}^{\text{MoE}} + T_{\ell-1}^{\text{Attn+MoE}} + T_{\ell}^{\text{Attn}}$ 整整两层计算时间**完全掩盖 NVMe/UFS 读取延时；由于路由在 $\ell-2$ 层已最终提交，第 $\ell$ 层**跳过原路由器计算、零猜错修补停顿（0 Fix-up Stall）**。

## 2. 算法设计：基于 MFlashKV 思想的 2 层前瞻提交式路由器

### 2.1 前向拓扑改造（前 2 层原生 + 后续层跨 2 层提交）

设 MoE 模型共有 $L$ 层（层下标 $\ell \in \{0, 1, \dots, L-1\}$）：

- **起始层 $\ell \in \{0, 1\}$（保持原生路由）**：
  前两层没有 $\ell-2$ 前驱，保持原模型路由器 $g_\ell(u_\ell)$ 不变（其中 $u_\ell = \text{RMSNorm}_{\ell}^{\text{ffn}}(h_\ell^{\text{post-attn}})$）。在推理引擎侧，通过已有的按层异构窗口配置 `LLAMA_MOE_LAYER_WINDOWS`（`src/llama-moe-slot.cpp:515`）为第 0、1 层分配高优先级大缓存窗口（或小模型直接常驻），消除起始层冷启动读盘。
- **前瞻层 $\ell \ge 2$（2 层前瞻提交路由）**：
  提取第 $\ell-2$ 层注意力残差合并后的 FFN 前隐藏态 $h_{\ell-2}^{\text{post-attn}}$（训练期施加停止梯度算子 $\tilde{h}_{\ell-2} = \text{sg}(h_{\ell-2}^{\text{post-attn}})$，防止路由对齐梯度污染前序特征主干）：
  1. **归一化对齐**：复用第 $\ell$ 层的 FFN 输入归一化权重（不回传参数梯度）或独立轻量 RMSNorm $\gamma_\ell^{\text{la2}}$，计算 $\hat{u}_{\ell \leftarrow \ell-2} = \text{RMSNorm}(\tilde{h}_{\ell-2}; \gamma_\ell^{\text{la2}})$。
     - *针对 `Qwen4-35B-A3B` 的 4 流超连接（Hyper-Connections，`hc_count = 4`，见 `src/models/qwen4exp.cpp:587`）*：直接取第 $\ell-2$ 层 `build_hc_mix` 已经混合折叠出的单流张量 `ffn_mix.cur`（维度 `[n_embd, n_tokens]`）作为前瞻路由输入，无需重复折叠 4 条残差流，计算代价最低且与 `qwen4exp.cpp:798` 现有钩子位置完全吻合。
     - *针对 `Gemma-4-26B-A4B`（见 `src/models/gemma4.cpp:365`）*：保持其原生路由缩放结构 $\text{RMSNorm}_{\text{no-scale}}(\tilde{h}_{\ell-2}) \cdot s_{\ell}^{\text{la2}} / \sqrt{d}$。
  2. **前瞻打分头（支持线性型与低秩瓶颈 MLP 型两种配置）**：
     - **Config-Linear（零额外算子开销，首选）**：$z_\ell^{\text{la2}} = W_\ell^{\text{la2}} \hat{u}_{\ell \leftarrow \ell-2} \in \mathbb{R}^{E}$，参数形状与原路由器 `ffn_gate_inp.weight`（`[n_embd, n_expert]`）**完全一致**。
     - **Config-MLP（当跨 2 层非线性漂移较大时的增强备选）**：$z_\ell^{\text{la2}} = W_{\ell,2}^{\text{la2}} \,\text{SiLU}(W_{\ell,1}^{\text{la2}} \hat{u}_{\ell \leftarrow \ell-2}) + W_{\ell,0}^{\text{la2}} \hat{u}_{\ell \leftarrow \ell-2}$（残差低秩瓶颈 $r = 256$），初始化时令 $W_{\ell,2}^{\text{la2}} = 0$、$W_{\ell,0}^{\text{la2}} = W_\ell^{\text{orig}}$，保证训练起点平滑过渡。
  3. **直接提交（Committed Execution）**：
     对 $z_\ell^{\text{la2}}$ 施加与原模型完全一致的门控函数（Softmax 或 Sigmoid + Bias），选出 Top-$k$ 专家集合 $\mathcal{E}_\ell^{\text{la2}}$ 与门控权重 $w_\ell^{\text{la2}}$，**直接作为第 $\ell$ 层 MoE FFN 的真实执行专家与加权系数**，第 $\ell$ 层原路由器 $W_\ell^{\text{orig}}$ 在推理期完全旁路跳过。

### 2.2 两阶段重训练流程与算力需求（4090 服务器 / Colab T4・A100・H100）

参考 `MFlashKV` 论文第 3.2 节的「KL 散度分布对齐 + 语言建模恢复」范式，我们将训练拆为极其轻量的两阶段，适配你手头的 **RTX 4090 服务器** 与 **Google Colab（T4 / A100 / H100）**：

| 阶段 | 训练目标与可训参数 | 冻结部分与显存优化 | 单卡显存需求与耗时预估 | 适用平台 |
| --- | --- | --- | --- | --- |
| **Stage A：纯路由器 KL 对齐蒸馏** | 仅训 $\ell \ge 2$ 层前瞻路由器头（`OLMoE` 仅 `~2 MB`；`Qwen3.6/4` 38 层仅 `~80 MB` FP32 参数） | 主干与全量专家权重 **100% 冻结**（大模型可用 `bitsandbytes` NF4 / FP8 加载主干提取层间隐藏态） | `OLMoE-1B-7B`：小于 12 GB（1～2 小时）`Qwen3.6-35B-A3B` NF4：约 21 GB（3～5 小时） | Colab T4 (跑 OLMoE)、**单张 4090 (24 GB)**、Colab A100/H100 |
| **Stage B：端到端 LM + KL 联合微调** | 前瞻路由器头 +（可选）每层 `ffn_norm` 与共享专家轻量 LoRA，消除路由切换残余 PPL 抖动 | 路由专家权重本体保持冻结（保证已量化的 GGUF 专家载体无需重做量化！） | `OLMoE-1B-7B` BF16：约 18 GB（2～4 小时）`Qwen3.6/Gemma4` QLoRA：约 28～42 GB | **4090 (24 GB 跑 OLMoE)**、**Colab A100 (40/80 GB) / H100 (80 GB)** |

**关键工程红利（专家本体零改动）**：
无论 Stage A 还是 Stage B，**所有路由专家矩阵（`gate_exps / up_exps / down_exps`）全程严格冻结**！这意味着：
- 我们不需要重新量化几十 GB 的专家权重；
- 同一个预先打包好的 `.les.gguf` 文件，只需要用 `tools/moe/convert_les_gguf.py attach`（`convert_les_gguf.py:397`，纯字节级拼接，耗时不到 1 分钟）把训练导出的几十 MB 前瞻路由器 `.gguf` 挂进去，就能直接在原版模型与 2 层前瞻模型之间做 **100% 公平的同量化精度 A/B 对比**！

**损失函数定义**：
- **Stage A（Teacher-Student 路由分布蒸馏）**：
  在同一批校准语料（如 FineWeb-Edu + SmolTalk + 代码混合子集，约 50M～200M tokens）上跑原模型前向提取教师路由 logits $z_\ell^{\text{orig}}(u_\ell)$，最小化带温度 $\tau$ 的双向/正向 KL 散度与 Top-$k$ 边界排序损失：
  $$\mathcal{L}_{\text{StageA}} = \sum_{\ell=2}^{L-1} \tau^2 \, D_{\text{KL}}\!\left(\text{Softmax}(z_\ell^{\text{orig}} / \tau) \;\Big\|\; \text{Softmax}(z_\ell^{\text{la2}} / \tau)\right)$$
- **Stage B（提交路由下的端到端 LM 恢复）**：
  将前向图切换为真实使用 $(z_\ell^{\text{la2}}, \mathcal{E}_\ell^{\text{la2}})$ 执行第 $\ell$ 层专家计算，联合优化自回归交叉熵与路由器 KL 正则：
  $$\mathcal{L}_{\text{StageB}} = \mathcal{L}_{\text{CE}}(y_{t+1} \mid y_{\le t}) + \lambda \sum_{\ell=2}^{L-1} D_{\text{KL}}\!\left(p_\ell^{\text{orig}} \,\|\, p_\ell^{\text{la2}}\right)$$

## 3. 系统与源码改造设计（精确对照 `code/ssd_llm` 代码）

### 3.1 GGUF 单文件布局与元数据扩展

完全兼容 `docs/les/les-gguf-format.md` 的单文件连续专家规范：

1. **物理位置不变量**：所有新增前瞻路由器张量（总计仅十几到几十 MB）必须写入 GGUF **常驻区末尾、第一个专家载体 `blk.0.moe_exps_packed.weight` 之前**（与 `tools/moe/convert_les_gguf.py:372, 439` 现有 `--predictor` 插入位置完全一致），确保加载期 `mmap` 只映射常驻前缀、专家区仍为 4096 字节页对齐的纯 `preadv` 区间。
2. **张量命名与枚举映射**（对应 `src/llama-arch.h:400`、`src/llama-arch.cpp:381`）：
   - 复用或并列扩展：
     - `blk.{L}.ffn_gate_inp_la2.weight`（形状 `[n_embd, n_expert]`，`F32`，对应 Config-Linear）；
     - 可选 `blk.{L}.ffn_gate_inp_la2_norm.weight`（形状 `[n_embd]`，`F32`，独立前瞻 RMSNorm 权重）；
     - 可选低秩分支 `blk.{L}.ffn_gate_inp_la2_down.weight` / `up.weight`（对应 Config-MLP）。
3. **布局元数据声明**：
   在 `les.moe.layout` JSON 的 `layers[L].predictor` 字段扩展：
   ```json
   "predictor": { "kind": "committed_lookahead", "scope": 2 }
   ```
   引擎支持三种运行模式（通过新增命令行参数 `--moe-lookahead-mode {off,spec1,spec2,commit2}` 自由切换，用于论文消融实验）：
   - `off`：无预取，纯按层窗口 LRU 缓存 + 同步读盘（响应式 Baseline）；
   - `spec1`：原 `LES` 单层投机预取（`scope=1`，第 $\ell$ 层仍跑原路由器）；
   - `spec2`：双层投机预取（`scope=2`，用前瞻头提前 2 层预取，但第 $\ell$ 层仍跑原路由器校验，对比猜错修补开销）；
   - `commit2`：**MFlashKV 式双层提交路由**（`scope=2`，第 $\ell-2$ 层直接拍板第 $\ell$ 层路由并异步读盘，第 $\ell$ 层跳过原路由计算，零猜错修补）。

### 3.2 四大 C++ 核心模块改造设计

#### 模块一：全平台 Direct I/O 强化（修复 Page Cache 污染坑，已落地）
- **目标文件**：`src/llama-model.h`、`src/llama-moe-slot.cpp`（`experts_nocache_desired`、`resolve_expert_fd`、`pread_staged_span`、`read_expert_directv`）。
- **已验证并落地的实现细节**：
  1. 联动环境变量 `LLAMA_MOE_F_NOCACHE=0|1|auto` 与全局命令行 `--direct-io`（`model.use_direct_io()`）；在 Linux（`#if defined(__linux__) && defined(O_DIRECT)`）下自动以 `O_RDONLY | O_CLOEXEC | O_DIRECT` 打开专家描述符 `fd_direct`，彻底堵死 Colab / Linux 服务器 `51～177 GB` 大主机内存 Page Cache 虚标 SSD 速度的漏洞；若遇到不支持 `O_DIRECT` 的文件系统（如 `tmpfs` 或 Colab `/content/drive` FUSE 挂载），自动记录告警并无损回退至 `fd_buffered`。
  2. 解决 `.les.gguf` 的 `LES_TENSOR_ALIGN = 32`（32 字节对齐）与 Linux `O_DIRECT` 块对齐（4096 字节 / `st_blksize`）之间的结构性冲突：通过 **64 KiB 对齐的 Pinned Host 暂存池（`pinned_stage_pool`）**，对外扩对齐区间 `[align_down(offset, align), align_up(span_end, align)]` 执行单次对齐 `pread`（兼容文件末尾非整块短读），再按各专家 family 精确偏移分发写入。

#### 模块二：独立显卡（NVIDIA CUDA：4090 / Colab T4・L4・A100・G4・H100）锁页暂存与 H2D 槽位通道（已落地）
- **目标文件**：`src/llama-model.cpp`、`ggml/src/ggml-cpu/ggml-cpu.cpp`、`src/llama-moe-slot.h`、`src/llama-moe-slot.cpp`。
- **源码级关键不变量与实现细节**：
  1. **`make_alloc_only_buft` 跨后端适配（遵守 `ggml-cuda.cu` 指针相等断言）**：
     - `ggml/src/ggml-cuda/ggml-cuda.cu:1546, 1994` 强制断言 `buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device)`，因此绝不能对 CUDA 克隆伪造 buffer type；而 `ggml-cuda.cu:2199` 中 `props.caps.buffer_from_host_ptr == false`，使得 `llama_model::load_tensors` 永远不会把默认 `CUDA0`/`CUDA1` 缓冲区包进只读 `mmap`，且绕过不支持 `view_src` 与 `GGML_OP_MUL_MAT_ID` 的 `CUDA_Split` 缓冲区。因此对 `!props.caps.buffer_from_host_ptr` 的离散 GPU 直接返回 `ggml_backend_dev_buffer_type(dev)`，并为 CPU 后端在 `ggml-cpu.cpp` 注册 `"CPU_AllocOnly"` 以支持 `-ngl 0` / 混合层卸载回退。
  2. **UMA 零拷贝与离散显存 Pinned Staging 双通道自动分流**：
     - **Apple Metal UMA（`host_addressable && !is_direct`）**：100% 保留原有单次 `preadv` 直写 `b.tensor->data` 零拷贝快路径，零额外内存占用；
     - **NVIDIA CUDA 离散显存（`!host_addressable`）**：在初始化期通过 `ggml_backend_dev_host_buffer_type(stage_dev)`（即 `CUDA_Host` / `cudaMallocHost`）预分配 64 KiB 对齐的锁页主机内存池（`max(2 * io_threads + 4, 12)` 槽位，约 `24～32 MiB`）。I/O 线程或后台 `lookahead.worker()` 线程先 `pread` 进锁页槽位，再调用 `ggml_backend_tensor_set`（内部自动调用 `ggml_cuda_set_device(ctx->device)` 并在各线程独立的 `cudaStreamPerThread` 上发起 `cudaMemcpyAsync`，天然与主计算 Stream 并发重叠），同时在 `counters` 与 `[les]` 日志中单独计量 `h2d=` 耗时。
  3. **设备安全的自定义算子回调**：`map_custom_deferred` 与 `map_custom_lookahead_only` 统一改走 `read_i32_ids` / `write_i32_ids`，消除对 `tensor->data` 主机可直接解引用的隐式假设。

#### 模块三：双层无损环形预取队列与提交式图调度（修复 22% 丢包与重算坑）
- **目标文件**：
  - `src/llama-moe-slot.h`、`src/llama-moe-slot.cpp`（`lookahead_expert_prefetch` 第 `113–240` 行、`process()` 第 `810` 行）；
  - `src/llama-graph.cpp`（`build_moe_ffn` 第 `1525–1645` 行）；
  - `src/models/qwen35moe.cpp`、`src/models/qwen4exp.cpp`、`src/models/olmoe.cpp`、`src/models/gemma4.cpp`。
- **设计细节**：
  1. **有界环形预取队列（消除 `n_arm_skipped`）**：
     将 `lookahead_expert_prefetch` 中单一的 `job_pending` 布尔位替换为容量为 `8` 的环形任务队列 `std::deque<prefetch_job>`（或定长环形数组）。当第 $\ell-2$ 层推进队列时，即便第 $\ell-3$ 层触发的 I/O 仍在收尾，新任务也直接入队而**绝不丢弃**；同时后台常驻固定 I/O 线程池（避免原先每层 `std::thread` 反复创建销毁的内核调度开销，见 `llama-moe-slot.cpp:218`）。
  2. **跨 2 层提交式路由图接线（零重算复用 `probs_in`）**：
     注意到 `src/llama-graph.cpp:1525, 1534` 的 `build_moe_ffn` **原生已预留 `ggml_tensor * probs_in` 参数**（当 `probs_in != nullptr` 时直接令 `logits = probs_in`，跳过 `build_lora_mm(gate_inp, cur)`！）：
     - 在各模型的 `build_arch_graph` 层循环外声明 `std::vector<ggml_tensor *> committed_logits(n_layer, nullptr);`；
     - 在第 `il` 层（当 `il + 2 < n_layer` 且 `commit2` 模式启用时）：用当前层 FFN 输入前的激活计算第 `il + 2` 层的前瞻路由 `committed_logits[il + 2]`，对其取 `ggml_argsort_top_k(..., n_expert_used)` 送入 `moe_slots->set_lookahead_pred(topk_la2, /*target_layer=*/il + 2)` 立即在后台启动 SSD 预取；
     - 当循环推进到第 `target = il + 2` 层时：
       - Decode 阶段（`ubatch.n_tokens == 1`）：经过第 `il` 层 MoE、第 `il + 1` 层全层、第 `target` 层 Attention 整整两层 GPU 计算后，后台预取早已将目标专家写入第 `target` 层的 `.dec` 窗口并标好 `expert_to_slot`；
       - 调用 `build_moe_ffn(cur, /*gate_inp=*/nullptr, p_up, p_gate, p_down, ..., /*probs_in=*/committed_logits[target], ...)`：直接消费两层前算好的 `committed_logits[target]`，**不再执行原路由器，且 `selected_experts` 与两层前预取的 Top-$k$ 逐元素 100% 相等，窗口命中率理论逼近 100%！**
       - Prefill 阶段（`ubatch.n_tokens > 1`）：同样使用 `committed_logits[target]` 保持 Prefill 与 Decode 数学严格等价（零训练-推理解耦偏差），同时按原逻辑走共享大槽位批量顺序合并读盘。

#### 模块四：补齐 `OLMoE` 与 `Gemma 4` 的 `LES` 槽位接线
- **目标文件**：`src/models/olmoe.cpp`、`src/models/gemma4.cpp`、`src/llama-model.cpp:1375`。
- **设计细节**：
  1. 解除 `src/llama-model.cpp:1375` 中 `--moe-predictor` 仅允许 `LLM_ARCH_MINICPM5_MOE` 的硬编码限制，改为检查模型架构是否注册了前瞻张量支持。
  2. 将 `qwen35moe.cpp` 中成熟的分族虚拟槽位分配逻辑（`create_routed_tensor` + `alias_expert_slot_tensor` + `window_expert_slot_tensor` `.dec` 视图）封装为 `llama_model` 公共辅助方法，一次性接入 `olmoe.cpp`（16 层，64 专家选 8）和 `gemma4.cpp`（30 层，128 专家选 8，含 `ffn_gate_inp_s` 路由缩放兼容）。

## 4. 实验平台分工与公平对比矩阵

### 4.1 跨设备分工协同

- **本机 macOS（Apple M4，24 GB 统一内存）**：
  主开发仓库、Metal GPU 零拷贝流式推理测试台。同时承担 **G0（全模型驻留 24 GB 统一内存上限参考）** 与 **2 GB / 3 GB / 4 GB / 6 GB 严格槽位预算（强制 `LLAMA_MOE_F_NOCACHE=1`）** 的同机公平对比。
- **RTX 4090 服务器（24 GB GDDR6X）与 Google Colab（T4 / A100 / H100）**：
  1. 承担 `train/` 目录下的双层前瞻路由器蒸馏与微调（`OLMoE` → `Qwen3.6` → `Gemma 4` → `Qwen4`）；
  2. 承担独立显卡模式下 **NVMe `O_DIRECT` → Pinned Host → CUDA VRAM 受限槽位** 的端到端吞吐与 PCIe 传输掩盖评测。
- **远程 Linux EPYC 服务器（`/data2`，4.3 TB 磁盘，247 GB 内存，无 GPU）**：
  承担大体量 HuggingFace 权重下载、`llama-quantize` 固定专家类型量化、`convert_les_gguf.py pack / verify / attach` 双倍空间重排打包（彻底解救本机剩余空间），以及大规模路由轨迹的缓存大小参数扫描。

### 4.2 核心消融实验矩阵（论文主表结构）

在同一台硬件、同一个 `.les.gguf` 专家量化字节、强制开启 Direct I/O（`F_NOCACHE=1` / `O_DIRECT`）前提下，横向对比 5 组梯度：

1. **G0（Resident Oracle）**：`--moe-slot-bank 0`，全量权重常驻内存/显存（物理吞吐天花板参考，但在 2～6 GB 边缘设备上不可运行 / OOM）；
2. **B1（Reactive Window LRU）**：开启受限槽位窗口（如 `c=16/24/32`），关闭前瞻（`--moe-lookahead-mode off`），纯靠跨 token 专家局部性命中，未命中同步阻塞读盘；
3. **B2（1-Layer Untrained Speculative，原版 LES）**：`--moe-lookahead-mode spec1`，用下一层原路由器在上一层做单层投机预取；
4. **B3（2-Layer Untrained/Trained Speculative，仅预取不提交）**：`--moe-lookahead-mode spec2`，提前 2 层投机预取，但目标层仍跑原路由器并同步修补猜错专家；
5. **Ours（MFlashKV-MoE 2-Layer Committed Lookahead + Lossless Dual-Queue）**：`--moe-lookahead-mode commit2`，提前 2 层最终提交路由 + 无丢包双层异步 I/O 队列，对比其在 2 GB / 3 GB / 4 GB / 6 GB 预算下的 **Decode tok/s、TPOT P99 尾延迟、关键路径阻塞 I/O 字节数（`bytes=` vs `readall=`）、以及 WikiText-2 PPL / 下游任务精度保持率**。

## 5. 仓库新增目录规划

在保留上游 `llama.cpp-omni` 原有目录结构以便随时对比 `baseline-les-76819dd` 的基础上，我们仅以最小侵入度新增三个清晰模块：

- `DESIGN.md` & `PLAN.md`：本架构设计文档与对照源码的分步实施计划；
- `train/`：通用 PyTorch / HuggingFace 双层前瞻路由器训练与导出套件（支持本地调试、4090 服务器脚本、以及一键打开运行的 Colab Notebook）；
- `bench/`：跨 macOS Metal 与 Linux 4090 CUDA 的自动化内存预算梯度评测、Direct I/O 校验与论文图表生成脚本。
