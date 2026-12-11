#!/usr/bin/env bash
# ==============================================================================
# 创建（或重建）可供本地直接 `tmux attach -t ssd-baseline` 的双窗格监控会话
#
# 用法：
#   bash scripts/start_tmux_agy_l4.sh             # 若会话不存在则后台创建
#   bash scripts/start_tmux_agy_l4.sh --rebuild   # 在你本机原生终端重建（直接继承本机已登录的 agy 凭证）
#   AGY_MODEL=hy-2.0 bash scripts/start_tmux_agy_l4.sh --rebuild
# ==============================================================================
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-ssd-baseline}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TMUX_BIN="/opt/homebrew/bin/tmux"

if [[ ! -x "${TMUX_BIN}" ]]; then
    TMUX_BIN="$(command -v tmux)"
fi

if [[ "${1:-}" == "--rebuild" ]]; then
    "${TMUX_BIN}" kill-session -t "${SESSION_NAME}" 2>/dev/null || true
fi

if "${TMUX_BIN}" has-session -t "${SESSION_NAME}" 2>/dev/null; then
    echo "tmux 会话 '${SESSION_NAME}' 已在运行中！"
else
    "${TMUX_BIN}" new-session -d -s "${SESSION_NAME}" -n "colab-l4" -c "${REPO_ROOT}" \
        "AGY_MODEL='${AGY_MODEL:-}' bash '${SCRIPT_DIR}/tmux_agy_worker.sh'"
    "${TMUX_BIN}" split-window -v -p 30 -t "${SESSION_NAME}:0.0" -c "${REPO_ROOT}" \
        "bash '${SCRIPT_DIR}/tmux_colab_monitor.sh'"
    "${TMUX_BIN}" select-pane -t "${SESSION_NAME}:0.0"
    echo "已成功创建双窗格 tmux 会话 '${SESSION_NAME}'（上窗格: agy + hy 模型执行台；下窗格: Colab CU & 会话实时监控）！"
fi

echo ""
echo "现在可以在你的 Mac 终端随时接入查看/交互："
echo "  tmux attach -t ${SESSION_NAME}"
