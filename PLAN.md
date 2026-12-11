# SSD-LLM 分步开发与实验执行计划（PLAN.md）

> 本文档与 [`DESIGN.md`](./DESIGN.md) 配套，严格对照 `code/ssd_llm` 仓库内的真实源码路径、结构体、函数与行号，将后续开发、训练、缝合与对比评测拆解为 **6 个阶段（Phase 0 ～ Phase 5）**。每完成一个阶段均在 `code/ssd_llm` 独立 Git 仓库中打一次清晰提交（前缀规范：`plan:` / `code:` / `bench:`），做到每步可编译、可回退、有实证指标闭环。

## 总体路线概览

1. **Phase 0：仓库初始化与双平台（M4 Metal / Linux CUDA）原生基线跑通**（已完成仓库建立，紧接着验证本地编译与小模型 `OLMoE` 打包跑通）
2. **Phase 1：打通诚实 Direct I/O + 补齐 `OLMoE` / `Gemma 4` 流式槽位接线 + 采集未修改 Baseline 数据**
3. **Phase 2：补齐独立显卡（RTX 4090 CUDA）Pinned Host 环形暂存与异步 H2D 槽位通道**
4. **Phase 3：升级 C++ 双层无损预取队列 + 实现 `commit2` 提交式前瞻路由图调度（跳过原路由重算）**
5. **Phase 4：构建通用 PyTorch 2 层前瞻路由训练流水线（4090 服务器 / Colab T4・A100・H100）与 GGUF 一键缝合**
6. **Phase 5：多模型 × 多内存预算（G0 vs 2/3/4/6 GB）全矩阵消融实验与论文图表整理**

## Phase 0：仓库基线锚定与最小闭环验证

### 目标
确保独立 Git 仓库 `code/ssd_llm` 基线干净可溯源，先用体量最小、迭代最快的开源纯 MoE 模型 **`allenai/OLMoE-1B-7B-0924`**（16 层，每层 64 专家选 8，Q4 量化后总文件仅约 `4.1 GB`）建立端到端「量化 → LES 打包 → 流式推理」冒烟测试流程。

### 对照源码与具体步骤
1. **步骤 0.1 — 独立 Git 基线固化（已完成）**
   - 保留 `tc-mb/llama.cpp-omni` 完整提交记录，远程重命名为 `upstream`，在 `76819dd` 打标签 `baseline-les-76819dd`，切出独立开发主分支 `main`。
   - 更新 `.gitignore` 忽略后续新增的 `train/outputs/`、`train/data/`、`bench/results/raw/`，保持源码树洁净。
2. **步骤 0.2 — 本机 Apple M4 Metal 原生编译验证**
   - 编译命令（仅编译核心目标 `llama-cli`、`llama-bench`、`llama-perplexity`、`llama-quantize`，跳过耗时多媒体前端）：
     ```bash
     cmake -B build -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
     cmake --build build --target llama-cli llama-bench llama-perplexity llama-quantize -j 8
     ```
3. **步骤 0.3 — 远程 `/data2` 或 4090 服务器转换工具链准备**
   - 在空间充裕的远程 `/data2` 服务器（4.3 TB 空闲）或 4090 服务器上同步 `tools/moe/convert_les_gguf.py` 与 `gguf-py/`；
   - 按 `tools/moe/convert_les_gguf.py:29–39` 的强制规范（必须用 `--tensor-type` 固定每层 `ffn_gate_exps / ffn_up_exps / ffn_down_exps` 为同一量化类型，**严禁**使用上游残缺的 `llama-quantize --les-experts`），生成并校验 `OLMoE-1B-7B` 与 `Qwen3.6-35B-A3B` 的标准 `.les.gguf` 基线包。

### 阶段验收门槛（Gate 0）
- `build/bin/llama-cli` 与 `llama-perplexity` 在 Apple M4 上成功编译；
- `python3 tools/moe/convert_les_gguf.py verify --model plain.gguf --packed les.gguf` 输出 `OK: ... byte-identical`。

## Phase 1：跨平台真 Direct I/O + 全模型槽位接线 + 诚实 Baseline 测绘

### 目标
在动任何算法之前，遵循 **Characterization First（先测准再优化）**：堵死 OS Page Cache 偷缓存文件的漏洞，把快速实验主力 `OLMoE` 和 `Gemma 4` 接入 `LES` 流式槽位，测出最真实的 **G0 / B1 / B2** 基线吞吐、PPL 与 I/O 阻塞占比。

### 对照源码修改清单
1. **步骤 1.1 — 补齐 Linux / Android `O_DIRECT` 与 macOS `F_NOCACHE` 强校验**
   - **修改文件**：`src/llama-moe-slot.cpp`
     - 第 `475–484` 行 `nocache_mode()`：支持与全局 `--direct-io`（`common/arg.cpp:2270` -> `llama_model_params::use_direct_io`）联动；当用户传 `--direct-io` 或 `LLAMA_MOE_F_NOCACHE=1` 时强制开启绕过页缓存，并在 `[les] init` 日志（第 `268` 行）显式打印 `direct_io=F_NOCACHE|O_DIRECT|page_cache` 状态，防止误测。
     - 第 `510–530` 行 `fd_for()`：新增 `#if defined(__linux__)` 分支，开启 `O_DIRECT` 打开模型文件（若底层文件系统返回 `EINVAL` 则回退并打印警告）。
     - 第 `533–665` 行 `readv_span()` / `read_expert_directv()`：针对 Linux `O_DIRECT` 的 4096 字节逻辑块对齐要求，检测 `(offset | len | uintptr_t(iov_base)) & 4095`；若全部 4096 对齐则直接零拷贝 `preadv`，否则走每线程预分配的 4096 对齐 `thread_local` 缓冲页（2 MiB `posix_memalign`）一次读入再切分到 3 个 family 槽位。
2. **步骤 1.2 — 抽取公共流式专家张量加载器并接入 `OLMoE` 与 `Gemma 4`**
   - **参考模板**：`src/models/qwen35moe.cpp:75–375` 与 `src/models/minicpm5-moe.cpp:45–270` 中完全同构的 `create_routed_tensor` + `(family, bytes_per_expert)` 分组共享 `base` + `.dec` 按层解码窗口视图代码。
   - **修改文件**：
     - `src/llama-model.h` / `src/llama-model.cpp`：将上述重复了 3 遍的约 90 行虚拟槽位与 `.dec` 窗口构建代码提炼为 `llama_model` 成员辅助类/函数，避免第 4、第 5 个模型继续复制粘贴；
     - `src/models/olmoe.cpp`（第 `12–52` 行 `load_arch_tensors`、第 `134–148` 行 `build_arch_graph`）：把 `ffn_gate_exps / ffn_up_exps / ffn_down_exps` 切换为 `create_routed_tensor`，并在 Decode 阶段按 `moe_decode_phase` 选用 `.dec` 视图及挂接 `set_lookahead_pred`；
     - `src/models/gemma4.cpp`（第 `108–124` 行 `load_arch_tensors`、第 `228–252` 行 `build_arch_graph`）：同样接入 `create_routed_tensor` 与 `.dec` 视图，保留 Gemma 4 特有的 `attn_out -> rms_norm -> scale(1/sqrt(n_embd)) -> mul(ffn_gate_inp_s)` 路由计算链；
     - `src/llama-model.cpp:1375`：移除 `"moe_expert_predictor is currently supported only for minicpm5_moe"` 的硬编码拦截，放开给 `olmoe`、`qwen35moe`、`qwen4exp`、`gemma4`。
3. **步骤 1.3 — 编写 `bench/run_baseline_matrix.sh` 采集 M4 基线数据**
   - 固定测试条件：`LLAMA_MOE_F_NOCACHE=1`、`LLAMA_MOE_LOG_EVERY_STEP=1`，采集 `OLMoE-1B-7B`（及 `Qwen3.6-35B-A3B` Q3_K/Q4_K）在 G0（全驻留）与受限窗口（`c=8, 16, 24, 32`）下的 `tok/s`、`pread_wall`、`pfskip`（验证 22% 丢包现象）以及 `LLAMA_MOE_SWEEP` 导出的原路由跨 1 层 / 跨 2 层未训练重合率。

### 阶段验收门槛（Gate 1）
- `OLMoE-1B-7B` 在 `--moe-slot-bank 0`（G0）与 `--moe-slot-bank 64` + `LLAMA_MOE_DECODE_WINDOW=1`（流式）下的 greedy 输出 token 序列或 WikiText-2 PPL **逐位/数值一致**（误差小于 `1e-4`）；
- 拿到 `LLAMA_MOE_F_NOCACHE=1` 下的真实 I/O 耗时分解表与 `pfskip` 实测基线。

## Phase 2：独立显卡（NVIDIA CUDA：4090 / Colab T4・L4・A100・G4・H100）与 Linux `O_DIRECT` 通道（已完成代码落地）

### 目标与优先级调整
按最新计划优先打通 **NVIDIA CUDA 全系显卡（RTX 4090 服务器 + Google Colab T4 / L4 / A100 / G4 Blackwell / H100）** 与 **Linux `O_DIRECT`** 流式推理通道（暂不扩展额外模型架构，先把现成支持的 `Qwen3.5/3.6-MoE`、`Qwen4-Exp`、`MiniCPM5-MoE` 在 NV 显卡与 Colab 上跑稳测准）。

### 已落地源码改动清单
1. **`src/llama-model.h`、`src/llama-model.cpp` & `ggml/src/ggml-cpu/ggml-cpu.cpp`**：
   - `make_alloc_only_buft` 适配离散 GPU（`!props.caps.buffer_from_host_ptr` 直接返回设备默认 `CUDA` buft，严格满足 `ggml-cuda.cu:1546, 1994` 指针相等断言且绝不落入 `mmap`），并在 `ggml-cpu.cpp` 注册 `"CPU_AllocOnly"` 支持 CPU 回退与混合层卸载；
   - 修复 `create_tensor_own_alloc` 与 `create_expert_tensor_from_manifest` 的设备解析与实例级 `alloc_only_buft_list` 线程安全问题，公开 `llama_model::use_direct_io()`。
2. **`src/llama-moe-slot.h` & `src/llama-moe-slot.cpp`**：
   - 新增 64 KiB 对齐的 `pinned_stage_pool`（优先调用 `ggml_backend_dev_host_buffer_type` 分配 `CUDA_Host` 锁页内存，回退 `posix_memalign`），一举解决 Linux `O_DIRECT` 4 KiB 块对齐要求（克服 `.les.gguf` 32B 对齐限制）与 PCIe Pinned DMA 高速异步上传；
   - 新增 `expert_fd` 双描述符管理，联动 `LLAMA_MOE_F_NOCACHE` 与 `--direct-io`，对不支持 `O_DIRECT` 的 FUSE/tmpfs 或非整块文件尾自动安全回退；
   - Apple Metal UMA 保持零拷贝 `preadv` 快路径零退化；离散 GPU 通过 `ggml_backend_tensor_set`（`cudaStreamPerThread` 并发 DMA）上传并独立统计 `h2d` 耗时；
   - 新增 `scripts/colab_bench.sh` 一键完成 Colab GPU 检测、`/content/drive` 至本地 `/content` 拷贝防坑、CUDA 编译与受限槽位对比评测。

### Colab 计算资源选型分工（配合 Google AI Ultra 内置每月 2,000 CU 额度）
- **日常 C++ CUDA 流式联调 & 物理突破 15 GB 显存墙演示**：**T4（15 GB，`~1.07 CU/h`）** 或 **L4（22.5 GB，Ada SM89 与 4090 同架构，`~1.54 CU/h`）**；
- **30B 级模型 `G0` 全显存常驻基线 vs 2～6 GB 受限槽位同卡对比 & Stage B 微调**：**A100 40GB / 80GB（`~5.30 / 6.77 CU/h`）** 或 **G4 RTX PRO 6000 Blackwell（96 GB VRAM + 176 GB RAM，`~8.90–10.05 CU/h`，性价比显著优于 `~18.05 CU/h` 的 H100）**；
- **防坑铁律**：模型必须拷入 Colab 实例本地 `/content`（约 236 GB ext4 盘）再跑，严禁在 `/content/drive` FUSE 上测 I/O；评测必须开启 `LLAMA_MOE_F_NOCACHE=1` / `--direct-io` 绕过主机大内存 Page Cache。

## Phase 3：双层无损环形预取队列 + MFlashKV 式 `commit2` 图调度

### 目标
在 C++ 引擎侧完成「系统管道改造」：彻底消灭 `arm()` 繁忙丢包（`pfskip = 0`），并支持 **跨 2 层提交式前瞻路由（`commit2`）**，使得第 $\ell-2$ 层算出的路由既驱动后台双层异步 I/O，又直接作为第 $\ell$ 层 `build_moe_ffn` 的 `probs_in` 输入（完全跳过第 $\ell$ 层原路由器重算，实现 0 猜错修补）。

### 对照源码修改清单
1. **步骤 3.1 — 新增前瞻模式参数与 GGUF 张量枚举**
   - **修改文件**：
     - `include/llama.h:325`、`common/common.h:504`、`common/arg.cpp:2280`：新增 `--moe-lookahead-mode {off,spec1,spec2,commit2}`（环境变量 `LLAMA_ARG_MOE_LOOKAHEAD_MODE`）；
     - `src/llama-arch.h:400`、`src/llama-arch.cpp:381, 679`：在 `LLM_TENSOR_FFN_GATE_INP_PRED` 旁新增 `LLM_TENSOR_FFN_GATE_INP_LA2`（对应 `"blk.%d.ffn_gate_inp_la2"`）及可选 `LLM_TENSOR_FFN_GATE_INP_LA2_NORM`（`"blk.%d.ffn_gate_inp_la2_norm"`），并注册到 `olmoe`、`qwen35moe`、`qwen4exp`、`gemma4` 的合法张量表。
2. **步骤 3.2 — 将 `lookahead_expert_prefetch` 改造为常驻线程池 + 多槽环形队列**
   - **修改文件**：`src/llama-moe-slot.cpp:113–248`
     - 用容量为 `8` 的环形任务队列替换单布尔 `job_pending`，`arm(target_layer, need_read, keep)` 只要队列未满一律入队（支持第 $\ell$ 层为 $\ell+2$ 入队时，$\ell-1$ 层为 $\ell+1$ 入队的任务仍在并发读盘）；
     - 将 `worker()` 内每层临时 `std::vector<std::thread> helpers`（第 `231` 行）改为 `init()` 时一次性启动的常驻 I/O 工作线程池（默认 `4` 线程，由 `LLAMA_MOE_IO_THREADS` 控制），消除每 token 40 次创建/销毁操作系统线程的额外开销；
     - 升级 `predicted` 淘汰保护表（`src/llama-moe-slot.cpp:299`）为同时保护「未来 1 层与未来 2 层」即将消费的已命中专家，防止第 $\ell-1$ 层的预取把第 $\ell-2$ 层刚预取进来的热专家误淘汰。
3. **步骤 3.3 — 扩展 `set_lookahead_pred` 支持显式 `target_layer` 与跨 2 层 `probs_in` 直通**
   - **修改文件**：
     - `src/llama-moe-slot.h:35`、`src/llama-moe-slot.cpp:740, 998`：将 `lookahead_pending` 从无目标层号的单指针扩展为 `struct pending_pred { ggml_tensor * pred_ids; int target_layer; }`，使第 `il` 层的 `process()` 回调可以把预取精准投递给 `target_layer = il + 2`（而非写死的 `layer + 1`，见原第 `998` 行 `pimpl->arm_lookahead(layer + 1, pred)`）；
     - `src/models/{olmoe,qwen35moe,qwen4exp,gemma4}.cpp` 的 `build_arch_graph`：
       - 维护 `std::vector<ggml_tensor *> la2_logits(n_layer, nullptr);`；
       - 在第 `il` 层（当 `il + 2 < n_layer` 且第 `il + 2` 层存在 `ffn_gate_inp_la2`）：
         1. 对当前层 FFN 前激活施加第 `il + 2` 层的 `ffn_gate_inp_la2_norm`（或复用第 `il + 2` 层的 `ffn_norm` / `hc_ffn_norm`）；
         2. 乘以 `layers[il + 2].ffn_gate_inp_la2` 得到 `la2_logits[il + 2]`；
         3. 若为 Decode 模式，计算 `topk_la2 = ggml_argsort_top_k(ctx0, scores_la2, n_expert_used)` 并注册 `moe_slots->set_lookahead_pred(topk_la2, il + 2)`；
       - 在第 `il >= 2` 层构建 MoE FFN 时：
         - 若为 `commit2` 模式，直接向 `build_moe_ffn`（`src/llama-graph.cpp:1525`）传入 `gate_inp = nullptr, probs_in = la2_logits[il]`，**彻底跳过当前层原路由器计算**！
         - 若为 `spec2` 对照消融模式，则仍传入原 `gate_inp = layers[il].ffn_gate_inp, probs_in = nullptr`，用于定量测量「提前 2 层投机 vs 提前 2 层提交」的系统停顿差距。

### 阶段验收门槛（Gate 3）
- 用初始化为原路由器权重的伪 `ffn_gate_inp_la2` 测试包跑通 `--moe-lookahead-mode commit2`：
  - 日志显示 `pfskip=0`（0 丢包）；
  - 在 `commit2` 模式下，一旦窗口容量 `w >= 2 * n_expert_used` 且单层读盘耗时小于两层 GPU 计算时间，第 $\ell \ge 2$ 层的**关键路径未命中数（`miss=`）降至接近 0**（所有读取均转移到后台 `pfread=` 并被两层计算完全掩盖）！

## Phase 4：通用 2 层前瞻路由训练套件（4090 / Colab）与 GGUF 缝合

### 目标
在 `code/ssd_llm/train/` 下构建一套**模型无关（Model-Agnostic）、配置驱动**的 PyTorch 重训练与导出工具链，适配你提供的 **4090 服务器** 与 **Google Colab（T4 / A100 / H100）**，先把 `OLMoE-1B-7B` 训通并验证 PPL 无损恢复，再平推到 `Qwen3.6-35B-A3B`、`Gemma-4-26B-A4B`（及 `Qwen4-35B-A3B`）。

### 目录结构与具体步骤
在 `code/ssd_llm/train/` 下建立以下精简文件（文件名全部采用简单英文单词、中文注释与文档）：
- `train/README.md`：4090 服务器与 Colab（T4/A100/H100）环境一键启动说明；
- `train/adapters.py`：统一封装不同 HuggingFace MoE 架构的钩子适配器（`OLMoEAdapter`、`Qwen35MoEAdapter`、`Gemma4MoEAdapter`、`Qwen4ExpAdapter`），通过 PyTorch `register_forward_pre_hook` / 模块替换统一暴露每一层的 `(pre_ffn_hidden, ffn_norm_fn, router_module)`，实现**换模型只换一行 `--model-id`，不改一行训练循环代码**；
- `train/train_lookahead_router.py`：
  - **Stage A（路由器 KL 蒸馏）**：支持 `--load-in-4bit`（NF4 冻结主干 + FP32 可训前瞻头 `la2_routers`），在单张 24 GB 4090 或 Colab A100（`OLMoE` 甚至在免费 Colab T4）上跑混合校准数据集（FineWeb-Edu + SmolTalk + StarCoder 子集），实时打印每层的 **Top-8 专家集合重合率（Recall@8）** 与 **路由 KL 散度**；
  - **Stage B（提交式端到端 LM + KL 联合恢复）**：将第 $\ell \ge 2$ 层路由硬切换为 `la2_routers(sg(h_{l-2}))` 的输出驱动真实专家前向，冻结全量专家权重（确保 GGUF 已打包的量化专家字节无需重排重算！），仅微调 `la2_routers` + 每层 `ffn_norm`（及可选共享专家/注意力轻量 LoRA），把提交式路由下的 WikiText-2 PPL 恢复到与原模型持平；
- `train/export_la2_gguf.py`：将训练好的 `la2_routers` 权重导出为独立小体积 `predictor_la2.gguf`（仅 `2 MB ～ 85 MB`）；
- `tools/moe/convert_les_gguf.py`（扩展约 40 行）：让 `pack` 与 `attach` 子命令同时支持 `ffn_gate_inp_la2.weight` 与 `"predictor": {"kind": "committed_lookahead", "scope": 2}` 元数据写入，**1 分钟内无损拼接到已有 `.les.gguf`**；
- `train/colab_train_la2.ipynb`：专为 Google Colab 准备的一键运行 Notebook（自动检测 T4 / A100 / H100 显存并选择 BF16 或 NF4 配置，训完自动导出 `.gguf` 到 Google Drive）。

### 模型推进梯度（由快到重，稳扎稳打）
1. **第一棒（快速打通闭环）**：`allenai/OLMoE-1B-7B-0924`（16 层，7B 总参 / 1B 激活）—— 在单张 4090 或 Colab A100 上 1～2 小时即可跑完 Stage A + Stage B 全流程，快速检验「KL 蒸馏 vs Stage B 联合微调」对 PPL 的恢复幅度。
2. **第二棒（主力 30B 级单流架构）**：`Qwen/Qwen3.6-35B-A3B`（40 层，256 专家选 8）与 `google/gemma-4-26B-A4B`（30 层，128 专家选 8）—— 验证跨模型架构通用性。
3. **第三棒（前沿混合架构冲刺）**：`Qwen/Qwen4-35B-A3B`（40 层，4 流超连接 + Gated DeltaNet + QSA + PLE）—— 验证在最新超连接混合稀疏模型上的 2 层前瞻路由效果。

### 阶段验收门槛（Gate 4）
- 导出的 `la2.gguf` 通过 `convert_les_gguf.py attach` 缝合进基线 `.les.gguf`；
- 在 `llama-perplexity` 评测中，`--moe-lookahead-mode commit2`（使用重训后的 2 层提交路由）相比未重训直接跨 2 层硬提交，WikiText-2 PPL 显著回落并逼近原版基线（PPL 相对差距控制在 `1%～2%` 以内，显著优于粗暴裁剪 Top-$k$）。

## Phase 5：多平台全矩阵评测、端侧可移植验证与论文沉淀

### 目标
产出完整的系统性能与算法精度实验矩阵，支撑毕业论文核心章节与图表。

### 具体实验清单
1. **实验 1 — 内存/显存梯度对比（Apple M4 24 GB UMA + RTX 4090 24 GB CUDA）**：
   - 在强制 `LLAMA_MOE_F_NOCACHE=1` / `O_DIRECT` 下，固定提示词长度与生成长度（如 `pp512 + tg256`），扫描总专家缓存预算 **1.5 GB / 2.0 GB / 3.0 GB / 4.0 GB / 6.0 GB** vs **G0 全驻留**，对比 `B1 (off)`、`B2 (spec1)`、`B3 (spec2)`、`Ours (commit2)` 四条曲线的 Decode `tok/s` 与 TPOT P50/P99。
2. **实验 2 — I/O 掩盖率与流水线剖析（Breakdown）**：
   - 提取 `[les]` 探针输出的 `bytes=`（关键路径阻塞读字节）、`readall=`（含后台预取总读字节）、`pread_wall=`、`pfskip=`、`h2d_ns=`，绘制每 token 延迟拆解堆叠柱状图，直观证明 **2 层提交式流水线将关键路径 I/O 等待压缩至接近 0**。
3. **实验 3 — 精度与通用性消融表**：
   - 汇总 `OLMoE-1B-7B`、`Gemma-4-26B-A4B`、`Qwen3.6-35B-A3B`（及 `Qwen4-35B-A3B`）在原版、未训练跨 2 层、Stage A 仅 KL 蒸馏、Stage B 端到端联合微调下的 WikiText-2 PPL、HellaSwag / MMLU 子集准确率与每层 Top-$k$ 重合率曲线。
4. **实验 4 — 边缘端（Vulkan / Linux / 骁龙 Android 交叉编译）便携性验证**：
   - 验证同一份 C++ 源码在 `-DGGML_VULKAN=ON`（模拟核显/端侧通用 GPU）及 Android NDK 交叉编译下零依赖构建通过，证明无特定厂商 NPU 强耦合。

## 下一步立即行动项（从 Phase 0.2 & Phase 1.1 开始）

设计文档与路线图落盘提交后，我们的第一步实操非常明确：
1. 在本机 M4 上先跑一次 `cmake` 编译，确认 `code/ssd_llm` 基线 `llama-cli` / `llama-perplexity` 正常构建；
2. 紧接着着手实施 **Phase 1.1（全平台 Direct I/O 强化）** 与 **Phase 1.2（接入 `OLMoE` 流式槽位）**，同时你可以在 4090 服务器或 Colab 上准备第一个小模型 `OLMoE-1B-7B` 的环境。
