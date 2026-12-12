#!/usr/bin/env bash
# ==============================================================================
# OLMoE-1B-7B 最小可行性（PoC）端到端验证一键脚本 (`scripts/poc_olmoe_e2e.sh`)
#
# 目标：在 Google Colab 单卡 GPU（L4 / T4 / A100）上用最轻量开源 MoE 模型快速跑通：
#   [1/5] 编译 C++ 引擎（llama-quantize / llama-completion / llama-perplexity）
#   [2/5] 从同一份 HuggingFace 权重转出 Q4_K 并打成 16 KiB 对齐的 OLMoE .les.gguf (~3.9 GiB)
#   [3/5] 100% 冻结主干与专家，跑 Stage A + Top-128 缓存 + Stage B 训出 la_commit2.gguf (~5 MiB)
#   [4/5] 无损 attach 拼成 OLMoE-1B-7B-q4k-commit2.les.gguf（写入 les.moe.commit_span=2）
#   [5/5] 直接对话肉眼验质 + WikiText-2 PPL 验损 + 同等受限内存(384槽/37.5%) O_DIRECT 速度对比
#
# 用法（在 Colab 或 Linux GPU 机器上一行运行）：
#   bash scripts/poc_olmoe_e2e.sh
#
# 可选环境变量覆盖：
#   HF_MODEL=allenai/OLMoE-1B-7B-0924-Instruct
#   MAX_SEQS=256 STAGE_A_EPOCHS=4 STAGE_B_EPOCHS=2 RUN_PPL_CHECK=1
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HF_MODEL="${HF_MODEL:-allenai/OLMoE-1B-7B-0924-Instruct}"
COMMIT_SPAN="${COMMIT_SPAN:-2}"
HEAD_TYPE="${HEAD_TYPE:-mlp}"
LA_RANK="${LA_RANK:-128}"
SEQ_LEN="${SEQ_LEN:-512}"
MAX_SEQS="${MAX_SEQS:-256}"
VAL_SEQS="${VAL_SEQS:-32}"
STAGE_A_EPOCHS="${STAGE_A_EPOCHS:-4}"
STAGE_B_EPOCHS="${STAGE_B_EPOCHS:-2}"
BATCH_SIZE_A="${BATCH_SIZE_A:-4}"
BATCH_SIZE_B="${BATCH_SIZE_B:-2}"
GRAD_ACCUM_B="${GRAD_ACCUM_B:-2}"
N_PREDICT="${N_PREDICT:-128}"
IO_THREADS="${LLAMA_MOE_IO_THREADS:-4}"
RUN_PPL_CHECK="${RUN_PPL_CHECK:-1}"

# 本地高速 SSD 工作目录（必须位于 ext4/APFS 本地盘以保证真实 O_DIRECT / F_NOCACHE）
if [[ -d "/content" && -w "/content" ]]; then
    FAST_ROOT="${FAST_ROOT:-/content/poc_olmoe}"
else
    FAST_ROOT="${FAST_ROOT:-${REPO_ROOT}/checkpoints/poc_olmoe}"
fi
DRIVE_ROOT="${SSD_LLM_DRIVE_DIR:-/content/drive/MyDrive/ssd_llm}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${FAST_ROOT}/results_${STAMP}"
WORK_DIR="${FAST_ROOT}/train_commit${COMMIT_SPAN}"
HF_SNAP_DIR="${FAST_ROOT}/hf_olmoe_snapshot"
BASE_LES="${FAST_ROOT}/OLMoE-1B-7B-q4k.les.gguf"
COMMIT_LES="${FAST_ROOT}/OLMoE-1B-7B-q4k-commit${COMMIT_SPAN}.les.gguf"
LA_GGUF="${WORK_DIR}/la_commit${COMMIT_SPAN}.gguf"

mkdir -p "${FAST_ROOT}" "${OUT_DIR}" "${WORK_DIR}"

# 判定硬件后端与构建目录
if [[ "$(uname -s)" == "Darwin" ]]; then
    BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build}"
    CMAKE_GPU_ARGS=(-DGGML_METAL=ON)
    N_JOBS="$(sysctl -n hw.logicalcpu)"
    DTYPE="${DTYPE:-fp32}"
else
    BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-cuda}"
    CMAKE_GPU_ARGS=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native)
    N_JOBS="$(nproc)"
    # T4 (SM 7.5) 用 fp16，L4/A100/4090 (SM >= 8.0) 用 bf16
    if [[ -z "${DTYPE:-}" ]]; then
        DTYPE="$(python3 - <<'PY'
try:
    import torch
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    print("bf16" if cc[0] >= 8 else "fp16")
except Exception:
    print("fp16")
PY
)"
    fi
fi

echo "======================================================================"
echo "  SSD-LLM 第 4 步最小可行性验证 (OLMoE-1B-7B End-to-End PoC)"
echo "  模型: ${HF_MODEL} (dtype=${DTYPE}, span=${COMMIT_SPAN}, rank=${LA_RANK})"
echo "  本地高速盘目录: ${FAST_ROOT}"
echo "======================================================================"

# ------------------------------------------------------------------------------
# [1/5] 编译最小必需 C++ 目标
# ------------------------------------------------------------------------------
echo ""
echo "=== [1/5] 检查 / 编译 C++ 推理与量化引擎 (${BUILD_DIR}) ==="
if [[ ! -x "${BUILD_DIR}/bin/llama-completion" || ! -x "${BUILD_DIR}/bin/llama-quantize" || ! -x "${BUILD_DIR}/bin/llama-perplexity" ]]; then
    cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" \
        "${CMAKE_GPU_ARGS[@]}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_BUILD_UI=OFF
    cmake --build "${BUILD_DIR}" --target llama-quantize llama-completion llama-perplexity -j "${N_JOBS}"
else
    echo "复用已编译二进制: ${BUILD_DIR}/bin/llama-completion"
fi

# ------------------------------------------------------------------------------
# [2/5] 下载单份 HF 权重并构建 16 KiB 对齐 OLMoE .les.gguf (~3.9 GiB)
# ------------------------------------------------------------------------------
echo ""
echo "=== [2/5] 准备 HuggingFace 权重与 16 KiB 对齐 OLMoE .les.gguf ==="
python3 -m pip install -q -U "huggingface_hub" "datasets" "transformers" "accelerate" "safetensors" "sentencepiece"

python3 - "${HF_MODEL}" "${HF_SNAP_DIR}" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
p = Path(local_dir)
if not (p / "config.json").exists():
    print(f"正在拉取 {repo_id} -> {local_dir} ...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", "original/*"],
    )
else:
    print(f"复用本地 HF 权重目录: {local_dir}", flush=True)
PY

# 检查云盘或 rclone 是否已有缓存好的基础 .les.gguf
if [[ ! -f "${BASE_LES}" ]]; then
    if [[ -f "${DRIVE_ROOT}/models/$(basename "${BASE_LES}")" ]]; then
        echo "从已挂载 Google Drive 拷贝基础模型至本地 SSD ..."
        cp -v "${DRIVE_ROOT}/models/$(basename "${BASE_LES}")" "${BASE_LES}"
    elif command -v rclone >/dev/null 2>&1 && rclone lsf "gdrive:ssd_llm/models/$(basename "${BASE_LES}")" 2>/dev/null | grep -q "OLMoE"; then
        echo "通过 rclone 从 gdrive:ssd_llm/models 拉取基础模型至本地 SSD ..."
        rclone copy -P "gdrive:ssd_llm/models/$(basename "${BASE_LES}")" "${FAST_ROOT}/"
    fi
fi

if [[ ! -f "${BASE_LES}" ]]; then
    F16_TMP="${FAST_ROOT}/olmoe_f16_tmp.gguf"
    Q4_PLAIN="${FAST_ROOT}/olmoe_q4k_plain_tmp.gguf"
    echo "[2a] convert_hf_to_gguf.py -> F16 GGUF ..."
    python3 "${REPO_ROOT}/convert_hf_to_gguf.py" "${HF_SNAP_DIR}" --outtype f16 --outfile "${F16_TMP}"

    echo "[2b] llama-quantize -> 统一专家 Q4_K (主干 Q4_K_M) ..."
    "${BUILD_DIR}/bin/llama-quantize" \
        --allow-requantize \
        --leave-output-tensor \
        --tensor-type ffn_gate_exps=q4_k \
        --tensor-type ffn_up_exps=q4_k \
        --tensor-type ffn_down_exps=q4_k \
        "${F16_TMP}" "${Q4_PLAIN}" Q4_K_M
    rm -f "${F16_TMP}"

    echo "[2c] convert_les_gguf.py pack (--align 16384) & verify -> ${BASE_LES} ..."
    python3 "${REPO_ROOT}/tools/moe/convert_les_gguf.py" pack \
        --model "${Q4_PLAIN}" --out "${BASE_LES}" --align 16384 --force
    python3 "${REPO_ROOT}/tools/moe/convert_les_gguf.py" verify \
        --model "${Q4_PLAIN}" --packed "${BASE_LES}"
    rm -f "${Q4_PLAIN}"

    if [[ -d "${DRIVE_ROOT}/models" && -w "${DRIVE_ROOT}/models" ]]; then
        cp -v "${BASE_LES}" "${DRIVE_ROOT}/models/" || true
    elif command -v rclone >/dev/null 2>&1 && rclone listremotes 2>/dev/null | grep -q "^gdrive:"; then
        rclone copy -P "${BASE_LES}" "gdrive:ssd_llm/models/" || true
    fi
else
    echo "本地高速 SSD 已就绪基础模型: ${BASE_LES} ($(du -h "${BASE_LES}" | cut -f1))"
fi

# ------------------------------------------------------------------------------
# [3/5] & [4/5] 冻结专家两阶段自蒸馏 -> 导出 la_commit2.gguf -> 无损拼入 .les.gguf
# ------------------------------------------------------------------------------
echo ""
echo "=== [3/5 & 4/5] 训练跨 ${COMMIT_SPAN} 层前瞻头并无损拼装 ${COMMIT_LES} ==="
HF_MODEL="${HF_SNAP_DIR}" \
COMMIT_SPAN="${COMMIT_SPAN}" \
HEAD_TYPE="${HEAD_TYPE}" \
LA_RANK="${LA_RANK}" \
SEQ_LEN="${SEQ_LEN}" \
MAX_SEQS="${MAX_SEQS}" \
VAL_SEQS="${VAL_SEQS}" \
STAGE_A_EPOCHS="${STAGE_A_EPOCHS}" \
STAGE_B_EPOCHS="${STAGE_B_EPOCHS}" \
BATCH_SIZE_A="${BATCH_SIZE_A}" \
BATCH_SIZE_B="${BATCH_SIZE_B}" \
GRAD_ACCUM_B="${GRAD_ACCUM_B}" \
DTYPE="${DTYPE}" \
WORK_DIR="${WORK_DIR}" \
PACKED_LES_GGUF="${BASE_LES}" \
ATTACHED_OUT="${COMMIT_LES}" \
bash "${REPO_ROOT}/train/run_closed_loop.sh"

# 释放不再需要的大型 PyTorch 稀疏缓存分片以留足 SSD 空间（保留 metrics.json 与 la_commit2.gguf）
rm -rf "${WORK_DIR}/teacher_top128"/teacher_topk_shard_*.pt 2>/dev/null || true

# ------------------------------------------------------------------------------
# [5/5] 三合一验效：直观对话质量 + WikiText-2 PPL + 同等受限内存 O_DIRECT 速度
# ------------------------------------------------------------------------------
echo ""
echo "=== [5A/5] 直观对话生成质量对比（贪婪解码 temp=0，肉眼检验回答是否正常） ==="
DIALOG_REPORT="${OUT_DIR}/dialogue_quality_check.md"
python3 - "${BUILD_DIR}/bin/llama-completion" "${BASE_LES}" "${COMMIT_LES}" "${DIALOG_REPORT}" <<'PY'
import os
import subprocess
import sys
from pathlib import Path

bin_p, base_m, commit_m, out_md = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])

prompts = [
    ("常识与原理解释", "<|user|>\nExplain in three clear bullet points why solid-state drives have much lower random read latency than spinning hard drives.\n<|assistant|>\n"),
    ("代码生成检查", "<|user|>\nWrite a clean Python function `binary_search(arr, target)` that returns the index of `target` in a sorted list or -1 if missing.\n<|assistant|>\n"),
    ("逻辑推理检查", "<|user|>\nA server has 64 experts per layer and caches 24 experts in memory. What percentage of experts are cached, and how many are missed if 8 random misses occur?\n<|assistant|>\n"),
]

modes = [
    ("1. 原版原生路由 (G0 Native Oracle)", base_m, [], {}),
    ("2. 不重训强行跨2层承诺路由 (Untrained Commit-2)", base_m, [], {"LLAMA_MOE_COMMIT_SPAN": "2"}),
    ("3. 自蒸馏重训后跨2层承诺路由 (Ours: Trained Stage A+B Commit-2)", commit_m, ["--moe-predictor"], {}),
]

lines = ["# OLMoE-1B-7B 对话生成质量三方盲测对比 (temp=0)\n"]
for title, p_txt in prompts:
    lines.append(f"## 测试题：{title}\n")
    print(f"\n--- [对话测试: {title}] ---", flush=True)
    for m_label, m_path, extra_cli, extra_env in modes:
        env = os.environ.copy()
        for k in list(env.keys()):
            if k.startswith("LLAMA_MOE_"):
                del env[k]
        env.update(extra_env)
        cmd = [
            bin_p, "-m", m_path, "-ngl", "999", "-c", "1024", "-n", "120",
            "--temp", "0", "--seed", "42", "--no-jinja", "-no-cnv", "--simple-io",
            "--no-display-prompt", *extra_cli, "-p", p_txt,
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
        ans = res.stdout.strip()
        print(f"  [{m_label}]:\n    " + ans.replace("\n", "\n    "), flush=True)
        lines.append(f"### {m_label}\n\n```text\n{ans}\n```\n")

out_md.write_text("\n".join(lines), encoding="utf-8")
print(f"\n[已保存对话对比报告] {out_md}", flush=True)
PY

if [[ "${RUN_PPL_CHECK}" == "1" ]]; then
    echo ""
    echo "=== [5B/5] C++ Q4_K 量化模型 WikiText-2 困惑度 (PPL) 实测对比 ==="
    WT2_TXT="${FAST_ROOT}/wikitext2_test.txt"
    if [[ ! -f "${WT2_TXT}" ]]; then
        python3 - "${WT2_TXT}" <<'PY'
import sys
from pathlib import Path
from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
Path(sys.argv[1]).write_text("\n".join(x["text"] for x in ds if x.get("text")), encoding="utf-8")
PY
    fi

    run_ppl() {
        local tag="$1"
        local mpath="$2"
        shift 2
        local logf="${OUT_DIR}/ppl_${tag}.log"
        local -a e_args=()
        local -a c_args=()
        for item in "$@"; do
            if [[ "${item}" == --* ]]; then
                c_args+=("${item}")
            else
                e_args+=("${item}")
            fi
        done
        env "${e_args[@]}" "${BUILD_DIR}/bin/llama-perplexity" \
            -m "${mpath}" "${c_args[@]}" -f "${WT2_TXT}" -ngl 999 -c 512 --chunks 40 2>&1 | tee "${logf}" | tail -n 5
    }
    echo ">>> [PPL 1/3] 原版原生路由 (Native Q4_K) ..."
    run_ppl "native" "${BASE_LES}"
    echo ">>> [PPL 2/3] 未重训跨2层承诺路由 (Untrained Commit-2, LLAMA_MOE_COMMIT_PREFILL=1) ..."
    run_ppl "untrained_commit2" "${BASE_LES}" LLAMA_MOE_COMMIT_SPAN=2 LLAMA_MOE_COMMIT_PREFILL=1
    echo ">>> [PPL 3/3] 重训后跨2层承诺路由 (Trained Stage A+B Commit-2, LLAMA_MOE_COMMIT_PREFILL=1) ..."
    run_ppl "trained_commit2" "${COMMIT_LES}" LLAMA_MOE_COMMIT_PREFILL=1 --moe-predictor
fi

echo ""
echo "=== [5C/5] 同等受限内存预算（每层 24/64 = 37.5% 专家槽位，共 384 槽）直通 SSD 测速 ==="
BENCH_PROMPT="Explain step by step how modern sparse Mixture-of-Experts language models route tokens across specialized FFN experts and how asynchronous NVMe SSD prefetching hides flash read latency during autoregressive decoding."

run_speed_case() {
    local label="$1"
    local mpath="$2"
    local bank="$3"
    local win="$4"
    local la_depth="$5"
    shift 5 || true

    local -a env_args=(
        "LLAMA_MOE_F_NOCACHE=1"
        "LLAMA_MOE_IO_THREADS=${IO_THREADS}"
        "LLAMA_MOE_PROFILE_STAGES=1"
        "LLAMA_MOE_PROFILE_CSV=${OUT_DIR}/${label}_stages.csv"
    )
    local -a cli_args=()
    if [[ "${bank}" -gt 0 ]]; then
        cli_args+=("--moe-slot-bank" "${bank}")
        env_args+=("LLAMA_MOE_DECODE_WINDOW=${win}")
        if [[ "${la_depth}" -le 0 ]]; then
            env_args+=("LLAMA_MOE_LOOKAHEAD_PREFETCH=0" "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=0")
        else
            env_args+=("LLAMA_MOE_LOOKAHEAD_PREFETCH=1" "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=${la_depth}")
        fi
    fi
    for item in "$@"; do
        if [[ "${item}" == --* ]]; then
            cli_args+=("${item}")
        else
            env_args+=("${item}")
        fi
    done

    echo ""
    echo ">>> 测速 [${label}] model=$(basename "${mpath}") bank=${bank} win=${win} la=${la_depth} extra=$*"
    env "${env_args[@]}" "${BUILD_DIR}/bin/llama-completion" \
        -m "${mpath}" -ngl 999 --direct-io --no-jinja -no-cnv \
        "${cli_args[@]}" \
        -c 2048 -n "${N_PREDICT}" --temp 0 --seed 42 \
        -p "${BENCH_PROMPT}" 2>&1 | tee "${OUT_DIR}/${label}.log" | grep -E "\[les\]|eval time"
}

# 00: 全显存驻留天花板 (G0, 64/64 专家全在显存)
run_speed_case "00_G0_Full_VRAM_64slots"            "${BASE_LES}"   0  0  0
# 01: 无缓存窗口按需直读基线 (B0)
run_speed_case "01_B0_No_Window"                    "${BASE_LES}"   64 0  0
# 02: 纯被动缓存 (B1: 24+0 = 24 槽/层, 全模型共 384 槽)
run_speed_case "02_B1_Passive_24slots"              "${BASE_LES}"   64 24 0
# 03: 未重训 1 层投机预取 (B2: 16+8 = 24 槽/层, 全模型共 384 槽)
run_speed_case "03_B2_Spec1_24slots"                "${BASE_LES}"   64 16 8
# 04: 重训后跨 2 层承诺路由 - 均匀窗口 (Ours: 16+8 = 24 槽/层, 全模型共 384 槽, 0% 废读)
run_speed_case "04_Ours_Trained_Commit2_24slots"    "${COMMIT_LES}" 64 16 8 --moe-predictor
# 05: 重训后跨 2 层承诺路由 - 等预算首两层倾斜窗口 (L0,L1=23+8=31槽, L2..15=15+8=23槽 -> 2*31+14*23 = 384 槽!)
run_speed_case "05_Ours_Trained_Commit2_Skew_384"   "${COMMIT_LES}" 64 15 8 --moe-predictor LLAMA_MOE_LAYER_WINDOWS=0:23,1:23

echo ""
echo "======================================================================"
echo "  OLMoE-1B-7B 可行性验证最终成绩单"
echo "======================================================================"
echo "--- [A. Stage A/B 自蒸馏训练指标] ---"
cat "${WORK_DIR}/stage_b/stage_b_metrics.json"
echo ""

if [[ "${RUN_PPL_CHECK}" == "1" ]]; then
    echo "--- [B. C++ Q4_K 量化模型 WikiText-2 PPL 对比] ---"
    for f in "${OUT_DIR}"/ppl_*.log; do
        [[ -f "$f" ]] && echo "  $(basename "$f"): $(grep -E "Final estimate:" "$f" || tail -n 1 "$f")"
    done
    echo ""
fi

echo "--- [C. 同等 37.5% 专家内存预算 (384 槽) O_DIRECT 速度与读盘汇总] ---"
python3 "${REPO_ROOT}/bench/parse_les_logs.py" "${OUT_DIR}"/0*.log \
    --csv "${OUT_DIR}/summary.csv" \
    --md "${OUT_DIR}/summary.md"

echo "--- [D. 微秒级四段耗时拆解与 Read Stall 占比] ---"
python3 "${REPO_ROOT}/bench/analyze_stage_profile.py" "${OUT_DIR}"/0*_stages.csv \
    --base-c 16 \
    --md "${OUT_DIR}/stage_breakdown.md"

cp -v "${WORK_DIR}/stage_a/stage_a_metrics.json" "${OUT_DIR}/" 2>/dev/null || true
cp -v "${WORK_DIR}/stage_b/stage_b_metrics.json" "${OUT_DIR}/" 2>/dev/null || true

if [[ -d "${DRIVE_ROOT}/results" && -w "${DRIVE_ROOT}/results" ]]; then
    DEST="${DRIVE_ROOT}/results/poc_olmoe_${STAMP}"
    mkdir -p "${DEST}"
    cp -rv "${OUT_DIR}"/* "${DEST}/"
    cp -v "${LA_GGUF}" "${DRIVE_ROOT}/checkpoints/olmoe_la_commit${COMMIT_SPAN}_${STAMP}.gguf" || true
    echo "已归档至 Google Drive: ${DEST}"
elif command -v rclone >/dev/null 2>&1 && rclone listremotes 2>/dev/null | grep -q "^gdrive:"; then
    rclone copy -P "${OUT_DIR}" "gdrive:ssd_llm/results/poc_olmoe_${STAMP}/" || true
    rclone copy -P "${LA_GGUF}" "gdrive:ssd_llm/checkpoints/" || true
    echo "已通过 rclone 归档至 gdrive:ssd_llm/results/poc_olmoe_${STAMP}/"
fi
