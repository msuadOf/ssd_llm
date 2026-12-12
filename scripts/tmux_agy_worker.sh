#!/usr/bin/env bash
# ==============================================================================
# 在用户原生 tmux 会话中通过 agy CLI (hy 模型) 自动执行并盯盘 Colab 实验
# （统一架构：GitHub 推送/拉取代码 + Google Drive MyDrive/ssd_llm/ 存取模型与实验结果）
# ==============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PATH="${SCRIPT_DIR}/bin:/Users/asuad/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "${REPO_ROOT}"

COLAB_SESSION="${1:-ssd-l4}"
GPU_TARGET="${2:-L4}"

echo "======================================================================"
echo "  SSD-LLM 实验盯盘任务 (GitHub + Google Drive | agy CLI + hy 模型)"
echo "  当前最新提交: $(git log -n 1 --oneline)"
echo "  目标 Colab 会话: ${COLAB_SESSION} (${GPU_TARGET})"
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
echo "[2/2] 选定模型: ${HY_MODEL}，正在启动 agy (GitHub + Google Drive 模式)..."
echo ""

read -r -d '' AGY_TASK <<EOF || true
你正在 /Users/asuad/workplace/graduation/code/ssd_llm 仓库中工作。项目现已全面切换为 **GitHub 同步源码 + Google Drive (/content/drive/MyDrive/ssd_llm/) 存储模型与实验结果** 的标准架构（严禁再打 ssd_llm_src.tar.gz 代码包上传）。

执行规范与步骤：
1. 检查本地 Git 状态与远程 \`origin\`：确保本地最新提交已 \`git push origin main\`。
2. 检查 \`colab usage\` 与 \`colab sessions\`：
   - 若用户已通过 \`bash scripts/colab_mount_session.sh ${GPU_TARGET} ${COLAB_SESSION}\` 创建并挂载好 Google Drive 的会话 \`${COLAB_SESSION}\`，直接运行：
     \`bash scripts/colab_cli_baseline.sh ${GPU_TARGET} --session ${COLAB_SESSION} --stop-after\`
   - 远端会自动从 GitHub 检出精确 commit SHA，优先从 \`/content/drive/MyDrive/ssd_llm/models/Qwen3.6-35B-A3B-q4k.les.gguf\` 暂存模型到本地 \`/content/\` SSD（首次缺失时自动打包并写回云盘永久复用），跑完真 B1 与真 B2 矩阵后同时归档至云盘 \`MyDrive/ssd_llm/results/\` 与本地 \`bench/results/\`。
3. 实时检查日志：确认 \`[les] decode-cache: 41 层绑定 decode 张量\` 生效、Decode 命中率 > 0、B2 的 \`pfread\` > 0。
4. 实验结束后确认 \`colab sessions\` 无遗留空转计费实例。
EOF

/opt/homebrew/bin/agy \
    --model "${HY_MODEL}" \
    --mode auto \
    --dangerously-skip-permissions \
    -i "${AGY_TASK}"
