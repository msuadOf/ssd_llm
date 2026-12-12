#!/usr/bin/env bash
# ==============================================================================
# 一键初始化 / 绑定 GitHub 远程仓库 (origin)，自动写入 Colab GitHub 直连地址并推送
#
# 用法：
#   bash scripts/setup_github_remote.sh --public  # 推荐：公开纯代码仓，Colab 打开 .ipynb + VM 内 git clone 全程免 Token
#   bash scripts/setup_github_remote.sh           # 创建私有仓（Colab 勾选 Include private repos 可直接打开 .ipynb）
#   bash scripts/setup_github_remote.sh https://github.com/<用户名>/ssd_llm.git
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

ARG="${1:-}"
REPO_NAME="${GITHUB_REPO_NAME:-ssd_llm}"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"

echo "=== [1/4] 校验工作区大文件隔离规则 (.gitignore) ==="
LARGE_TRACKED="$(git ls-files | xargs -I{} sh -c 'test -f "{}" && find "{}" -size +50M' 2>/dev/null || true)"
if [[ -n "${LARGE_TRACKED}" ]]; then
    echo "错误：检测到已被 Git 追踪的 >50MB 大文件，请先移入 Google Drive (MyDrive/ssd_llm/)：" >&2
    echo "${LARGE_TRACKED}" >&2
    exit 1
fi

if ! git remote get-url origin >/dev/null 2>&1; then
    if [[ "${ARG}" == http://* || "${ARG}" == https://* || "${ARG}" == git@* || "${ARG}" == ssh://* ]]; then
        echo "=== [2/4] 绑定已有 GitHub 仓库 origin -> ${ARG} ==="
        git remote add origin "${ARG}"
    else
        VISIBILITY="--private"
        if [[ "${ARG}" == "--public" ]]; then
            VISIBILITY="--public"
        fi
        if ! command -v gh >/dev/null 2>&1; then
            echo "错误：未检测到 gh CLI，请传入已有 GitHub 仓库 URL，或先运行 brew install gh && gh auth login。" >&2
            exit 1
        fi
        echo "=== [2/4] 检查 GitHub CLI 登录状态并创建仓库 (${REPO_NAME}, ${VISIBILITY}) ==="
        gh auth status
        gh repo create "${REPO_NAME}" "${VISIBILITY}" \
            --description "MFlashKV-MoE / SSD-LLM: Bounded-memory NVMe SSD expert streaming & lookahead router co-design" \
            --source="${REPO_ROOT}" \
            --remote=origin
    fi
else
    CURRENT_ORIGIN="$(git remote get-url origin)"
    if [[ -n "${ARG}" && "${ARG}" != "--private" && "${ARG}" != "--public" && "${ARG}" != "${CURRENT_ORIGIN}" ]]; then
        echo "=== [2/4] 更新 origin 远程地址: ${CURRENT_ORIGIN} -> ${ARG} ==="
        git remote set-url origin "${ARG}"
    else
        echo "=== [2/4] 已存在 origin 远程仓库: ${CURRENT_ORIGIN} ==="
    fi
fi

ORIGIN_URL="$(git remote get-url origin)"
REPO_SLUG=""
if [[ "${ORIGIN_URL}" =~ github\.com[:/]([^/]+/[^/.]+)(\.git)?$ ]]; then
    REPO_SLUG="${BASH_REMATCH[1]}"
fi

if [[ -n "${REPO_SLUG}" ]]; then
    echo "=== [3/4] 自动写入仓库标识 (${REPO_SLUG}) 至 notebooks/colab_bench.ipynb 与 WORKFLOW.md ==="
    python3 - "${REPO_SLUG}" <<'PY'
import sys
from pathlib import Path

slug = sys.argv[1]
for rel in ("notebooks/colab_bench.ipynb", "WORKFLOW.md"):
    p = Path(rel)
    if p.exists():
        txt = p.read_text(encoding="utf-8")
        new_txt = txt.replace("YOUR_GITHUB_USER/ssd_llm", slug).replace("<你的用户名>/ssd_llm", slug)
        if new_txt != txt:
            p.write_text(new_txt, encoding="utf-8")
            print(f"  已更新 {rel} -> {slug}")
PY
    if ! git diff --quiet -- notebooks/colab_bench.ipynb WORKFLOW.md 2>/dev/null; then
        git add notebooks/colab_bench.ipynb WORKFLOW.md
        git commit -m "bench: 自动绑定GitHub仓库地址(${REPO_SLUG})至Colab工作簿"
    fi
fi

echo "=== [4/4] 推送分支 ${BRANCH} 至 GitHub origin ==="
git push -u origin "${BRANCH}"

echo ""
echo "GitHub 远程仓库同步完成：${ORIGIN_URL}"
if [[ -n "${REPO_SLUG}" ]]; then
    echo "Colab 直连打开地址（无需把 .ipynb 放云盘，直接从 GitHub 打开）："
    echo "  https://colab.research.google.com/github/${REPO_SLUG}/blob/${BRANCH}/notebooks/colab_bench.ipynb"
fi
