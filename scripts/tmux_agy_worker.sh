#!/usr/bin/env bash
# ==============================================================================
# 在用户原生 tmux 会话中通过 agy CLI (hy 模型) 自动执行并盯盘修复后的真 B1/B2 对比实验
# ==============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PATH="${SCRIPT_DIR}/bin:/Users/asuad/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "${REPO_ROOT}"

echo "======================================================================"
echo "  SSD-LLM 修复后真 B1 vs 真 B2 重测任务 (Colab L4 | agy CLI + hy 模型)"
echo "  当前最新提交: $(git log -n 1 --oneline)"
echo "======================================================================"

echo "[1/2] 查询 agy models 匹配 hy 模型..."
MODELS_OUT="$(/opt/homebrew/bin/agy models 2>&1 || true)"
echo "${MODELS_OUT}"

HY_MODEL="${AGY_MODEL:-}"
if [[ -z "${HY_MODEL}" ]]; then
    HY_MODEL="$(python3 - "${MODELS_OUT}" <<'PY'
import re, sys
text = sys.argv[1]
cands = []
for line in text.splitlines():
    if line.strip().startswith(("Fetching", "Available", "Usage:", "Error:")):
        continue
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9._/-]{1,60}", line):
        low = tok.lower()
        if low in ("hy", "hunyuan") or low.startswith(("hy-", "hy_", "hunyuan-", "hunyuan_", "tencent/")) or "/hy" in low or "hunyuan" in low:
            cands.append(tok)
print(cands[0] if cands else "hy")
PY
)"
fi

echo ""
echo "[2/2] 选定模型: ${HY_MODEL}，正在启动 agy 监控重跑修复后的真 B1 与真 B2..."
echo ""

read -r -d '' AGY_TASK <<'EOF' || true
你正在 /Users/asuad/workplace/graduation/code/ssd_llm 仓库（最新提交 7e4bae2）中工作，请立刻在 Google Colab L4 GPU 上执行并全程监控**修复 .dec 窗口绑定与预取开关 Bug 之后**的 Qwen3.6-35B-A3B 统一 Q4_K 真 B1 与真 B2 对比实验。

背景与关键验收点：
1. 上一轮基线（保存在 `bench/results/colab_L4_20261212/`）暴露出上游 `.dec` 窗口 `ne2=24` 与运行期期望 `24+8=32` 不一致导致窗口回退关闭（`FALLBACK-SHARED`，Decode 命中率 0.0%）。现在 commit `7e4bae2` 已修复 `src/llama-model.cpp`、`src/llama-moe-slot.cpp` 及评测脚本中的 `LLAMA_MOE_LOOKAHEAD_PREFETCH` / `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` 变量与 CMake 开关。
2. 当前 PATH 中已有 `colab` CLI（严禁调用需要人工交互的 `colab drivemount` / `colab auth` / 无参数 `colab repl`）。
3. 执行步骤要求：
   - 先运行 `colab usage` 和 `colab sessions` 查看当前是否有仍在运行的 L4 会话：
     * 若已有活跃 L4 会话，检查 `/content/Qwen3.6-35B-A3B-q4k.les.gguf` 是否仍在盘上，若在可直接上传最新 `git archive` 源码增量重编译 `build-cuda`，省去重复下载打包；
     * 若无活跃会话，可直接运行 `bash scripts/colab_cli_baseline.sh L4`（或按其逻辑分步 `colab new -s ssd-l4-fixed --gpu L4` -> 上传最新 HEAD 源码 -> 编译 `llama-quantize` 与 `llama-cli` -> 生成/校验 `/content/Qwen3.6-35B-A3B-q4k.les.gguf`）。
   - 在 `LLAMA_MOE_F_NOCACHE=1 --direct-io` (Linux `O_DIRECT`) 下跑完 6 组核心实验：
     * 真 B1（`LLAMA_MOE_LOOKAHEAD_PREFETCH=0`、`LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=0`）：`win=16`、`win=24`、`win=32`；
     * 真 B2（`LLAMA_MOE_LOOKAHEAD_PREFETCH=1`、`LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8`）：`win=16`、`win=24`（同时开 `LLAMA_MOE_SWEEP`）、`win=32`。
   - **重点实时盯盘校验**：第一组跑起来时立刻检查日志里必须出现 `[les] decode-cache: 41 层绑定 decode 张量` 且**绝不再出现 `绑定失败`**，且 Decode 步的 `hit=` 大于 0、`B2` 的 `pfread=` 大于 0！
   - 跑完后将全部 `.log` 与 `sweep_win24_la8.txt` 拉回本机 `bench/results/colab_L4_fixed_<时间戳>/`，运行 `python3 bench/parse_les_logs.py` 生成 `summary.md` 与 `summary.csv`，并与 `bench/results/colab_L4_20261212/`（无缓存 B0 = 6.03 tok/s）做一份简明对比表。
   - 无论成功或异常结束，最后**必须执行 `colab stop` 并用 `colab sessions` 确认活跃实例数为 0**，严禁遗留计费实例！
EOF

/opt/homebrew/bin/agy \
    --model "${HY_MODEL}" \
    --mode auto \
    --dangerously-skip-permissions \
    -i "${AGY_TASK}"
