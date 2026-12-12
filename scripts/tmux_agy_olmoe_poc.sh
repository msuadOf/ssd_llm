#!/usr/bin/env bash
# ==============================================================================
# 并行 tmux 工作会话：通过 agy CLI 开启独立第 2 台 Colab L4 实例，
# 并行跑通 OLMoE-1B-7B 自蒸馏 + la_commit2.gguf 拼包 + 对话质量/PPL/O_DIRECT 测速全闭环
# （严格隔离会话名 ssd-l4-olmoe-poc，绝不干扰 tmux 0 正在跑的 Qwen3.6 实例）
# ==============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PATH="${SCRIPT_DIR}/bin:/Users/asuad/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "${REPO_ROOT}"

STAMP="$(date +%Y%m%d_%H%M%S)"
COLAB_SESSION="${1:-ssd-l4-olmoe-${STAMP}}"
GPU_TARGET="${2:-L4}"

echo "======================================================================"
echo "  [并行会话] OLMoE-1B-7B 端到端可行性闭环 (agy CLI -> Colab ${GPU_TARGET})"
echo "  仓库提交: $(git log -n 1 --oneline)"
echo "  专属 Colab 会话名: ${COLAB_SESSION} (与其它并行会话严格隔离)"
echo "======================================================================"

MODELS_OUT="$(/opt/homebrew/bin/agy models 2>&1 || true)"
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

read -r -d '' AGY_TASK <<EOF || true
你正在 /Users/asuad/workplace/graduation/code/ssd_llm 仓库中并行执行 **第 4 步：OLMoE-1B-7B 真模型自蒸馏 + 拼包 + 对话测速端到端验证**。
注意：当前用户的另一个 tmux 会话正在另一台 Colab 实例上并行跑 Qwen3.6-35B-A3B 实验，你必须 **只操作你自己的专属会话 \`${COLAB_SESSION}\`**，严禁执行无参数的停止或关停其它任何 Colab 会话！

请立即按步骤执行：
1. 先在本地仓库 \`/Users/asuad/workplace/graduation/code/ssd_llm\` 执行 \`git push origin main\`，确保最新提交（含 \`scripts/poc_olmoe_e2e.sh\`）已同步到 GitHub \`https://github.com/msuadOf/ssd_llm.git\`。
2. 新建你自己的独立 Colab ${GPU_TARGET} 实例：
   \`colab new -s ${COLAB_SESSION} --gpu ${GPU_TARGET}\`
3. 将本机已授权好的 \`~/.config/rclone/rclone.conf\` 上传到 \`${COLAB_SESSION}\` 的 \`/root/.config/rclone/rclone.conf\`（并在远端安装 rclone 若未装），从 GitHub 克隆最新 \`https://github.com/msuadOf/ssd_llm.git\` 到 \`/content/ssd_llm\`。
4. 在远端后台启动完整一键闭环脚本并定时轮询日志直到结束：
   \`bash /content/ssd_llm/scripts/poc_olmoe_e2e.sh\`
   （该脚本会自动完成：编译 C++ 引擎 -> 同源 HF 权重转 Q4_K 并打包 16KiB 对齐 \`.les.gguf\` -> Stage A + Top-128 缓存 + Stage B 自蒸馏产出 \`la_commit2.gguf\` -> 无损 attach 拼成 \`OLMoE-1B-7B-q4k-commit2.les.gguf\` -> 3 道对话盲测 + WikiText-2 PPL + 384 槽等内存 \`O_DIRECT\` 速度对比）。
5. 跑完后将远端 \`/content/poc_olmoe/results_*/\` 下的全部产物（\`dialogue_quality_check.md\`、\`ppl_*.log\`、\`summary.md\`、\`summary.csv\`、\`stage_breakdown.md\`、\`stage_a_metrics.json\`、\`stage_b_metrics.json\`）以及 \`la_commit2.gguf\` 打包下载回本地 \`/Users/asuad/workplace/graduation/code/ssd_llm/bench/results/poc_olmoe_${STAMP}/\`（同时确保远端已通过 rclone 归档至 \`gdrive:ssd_llm/\`）。
6. 最后 **仅释放你自己的实例**：\`colab stop -s ${COLAB_SESSION}\`（绝不要碰其它会话！），并打印完整的对话对比、PPL 对比与 \`tok/s\` 最终成绩单。
EOF

/opt/homebrew/bin/agy \
    --model "${HY_MODEL}" \
    --mode auto \
    --dangerously-skip-permissions \
    -i "${AGY_TASK}"
