#!/usr/bin/env bash
# ==============================================================================
# 在用户原生 tmux 会话中通过 agy CLI (hy 模型) 自动推送 GitHub 并执行 Colab WP1+WP2+WP3 评测
# ==============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PATH="${SCRIPT_DIR}/bin:/Users/asuad/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "${REPO_ROOT}"

COLAB_SESSION="${1:-ssd-l4}"
GPU_TARGET="${2:-L4}"

echo "======================================================================"
echo "  SSD-LLM WP1+WP2+WP3 实验盯盘任务 (GitHub + Google Drive | agy CLI)"
echo "  当前最新提交: $(git log -n 1 --oneline)"
echo "  目标 Colab 会话: ${COLAB_SESSION} (${GPU_TARGET})"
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
你正在 /Users/asuad/workplace/graduation/code/ssd_llm 仓库中工作，本地已完成 WP1+WP2 共享槽位核心与双平台特化传输流水线、WP3 两阶段自蒸馏套件及 WP4 微秒探针分析器。

请按顺序执行：
1. 同步代码至 GitHub \`origin\`：
   - 若 \`git remote get-url origin\` 尚未配置，运行 \`bash scripts/setup_github_remote.sh --public\` 创建公开纯代码仓并推送 \`main\`；
   - 若已配置 \`origin\`，直接运行 \`git push -u origin main\`。
2. 启动/复用 Colab ${GPU_TARGET} 会话并验证 WP1+WP2+WP3：
   - 先运行 \`bash scripts/colab_cli_baseline.sh ${GPU_TARGET}\`（若已有挂载好 Google Drive 的会话 \`${COLAB_SESSION}\` 则加 \`--session ${COLAB_SESSION} --stop-after\`）；
   - 在远端实例上同时执行 \`python3 /content/ssd_llm/train/verify_wp3_pipeline.py\` 验证 PyTorch 两阶段自蒸馏 + \`la.gguf\` 导出闭环；
   - 拉回本地 \`bench/results/\` 后，运行 \`python3 bench/analyze_stage_profile.py <本次结果目录> --base-c 24 --md <本次结果目录>/stage_breakdown.md\` 生成四段时序拆解与非均匀窗口配额表。
3. 验收核查：
   - \`verify_moe_pipeline.py\` 在 CUDA \`-ngl 99\` 下全部通过；
   - \`01..07\` 消融日志中 \`transport=discrete-staged-h2d-subpipe\`、\`pfskip=0\`、\`dup_reads=0\`、\`majflt_decode=0\`、\`seeded > 0\`；
   - 实验结束后确认 \`colab sessions\` 无遗留空转计费实例。
EOF

/opt/homebrew/bin/agy \
    --model "${HY_MODEL}" \
    --mode auto \
    --dangerously-skip-permissions \
    -i "${AGY_TASK}"
