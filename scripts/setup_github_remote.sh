#!/usr/bin/env bash
# ==============================================================================
# 一键初始化 / 绑定 GitHub 远程仓库 (origin) 并推送当前代码分支
#
# 设计原则：
#   - 源码与脚本统一走 GitHub (`origin`) 同步至 Colab / /data2 服务器 / 4090 服务器
#   - 大体积 .les.gguf 模型、路由器检查点与实验原始日志统一存放在 Google Drive (MyDrive/ssd_llm/)
#
# 用法：
#   1) 使用本机已登录的 gh CLI 自动创建私有仓库并推送（默认）：
#      bash scripts/setup_github_remote.sh
#   2) 自动创建公开仓库（Colab / 服务器可免 Token 直接 git clone）：
#      bash scripts/setup_github_remote.sh --public
#   3) 绑定已有 GitHub 仓库地址并推送：
#      bash scripts/setup_github_remote.sh https://github.com/<用户名>/ssd_llm.git
#      bash scripts/setup_github_remote.sh git@github.com:<用户名>/ssd_llm.git
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

ARG="${1:-}"
REPO_NAME="${GITHUB_REPO_NAME:-ssd_llm}"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"

echo "=== [1/3] 校验工作区大文件隔离规则 (.gitignore) ==="
LARGE_TRACKED="$(git ls-files | xargs -I{} sh -c 'test -f "{}" && find "{}" -size +50M' 2>/dev/null || true)"
if [[ -n "${LARGE_TRACKED}" ]]; then
    echo "错误：检测到已被 Git 追踪的 >50MB 大文件，请先移入 Google Drive (MyDrive/ssd_llm/)：" >&2
    echo "${LARGE_TRACKED}" >&2
    exit 1
fi

if git remote get-url origin >/dev/null 2>&1; then
    CURRENT_ORIGIN="$(git remote get-url origin)"
    if [[ -n "${ARG}" && "${ARG}" != "--private" && "${ARG}" != "--public" && "${ARG}" != "${CURRENT_ORIGIN}" ]]; then
        echo "=== [2/3] 更新 origin 远程地址: ${CURRENT_ORIGIN} -> ${ARG} ==="
        git remote set-url origin "${ARG}"
    else
        echo "=== [2/3] 已存在 origin 远程仓库: ${CURRENT_ORIGIN} ==="
    fi
    echo "=== [3/3] 推送分支 ${BRANCH} 至 origin ==="
    git push -u origin "${BRANCH}"
    echo "完成！远端节点可通过以下命令拉取最新代码："
    echo "  git clone $(git remote get-url origin)"
    exit 0
fi

if [[ "${ARG}" == http://* || "${ARG}" == https://* || "${ARG}" == git@* || "${ARG}" == ssh://* ]]; then
    echo "=== [2/3] 绑定已有 GitHub 仓库 origin -> ${ARG} ==="
    git remote add origin "${ARG}"
    echo "=== [3/3] 推送分支 ${BRANCH} 至 origin ==="
    git push -u origin "${BRANCH}"
    echo "完成！GitHub origin 已就绪：${ARG}"
    exit 0
fi

VISIBILITY="--private"
if [[ "${ARG}" == "--public" ]]; then
    VISIBILITY="--public"
fi

if ! command -v gh >/dev/null 2>&1; then
    echo "错误：未检测到 gh CLI，请传入已有 GitHub 仓库 URL，或先运行 brew install gh && gh auth login。" >&2
    exit 1
fi

echo "=== [2/3] 检查 GitHub CLI 登录状态 ==="
gh auth status

echo "=== [3/3] 在 GitHub 创建仓库 (${REPO_NAME}, ${VISIBILITY}) 并推送 ${BRANCH} ==="
gh repo create "${REPO_NAME}" "${VISIBILITY}" \
    --description "MFlashKV-MoE / SSD-LLM: Bounded-memory NVMe SSD expert streaming & lookahead router co-design" \
    --source="${REPO_ROOT}" \
    --remote=origin \
    --push

ORIGIN_URL="$(git remote get-url origin)"
echo ""
echo "GitHub 远程仓库创建并推送成功：${ORIGIN_URL}"
echo "若为私有仓库，在 Colab 中可通过左侧 Secrets 配置 GITHUB_TOKEN，或在 CLI 中导出 GITHUB_TOKEN=\$(gh auth token)。"
