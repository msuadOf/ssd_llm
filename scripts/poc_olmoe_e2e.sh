#!/usr/bin/env bash
# ==============================================================================
# OLMoE-1B-7B 最小可行性（PoC）端到端验证脚本 (`scripts/poc_olmoe_e2e.sh`)
#
# 支持单实例串行全跑 (`POC_MODE=all`) 与双 Colab 实例并行流水线：
#   - POC_MODE=train_only     : 实例 A 跳过 C++ 编译与 GGUF 量化，0 等待直接启动 PyTorch
#                               Stage A + Top-128 缓存 + Stage B 自蒸馏产出 la_commit2.gguf，
#                               完成后通过 rclone 上传至 gdrive:ssd_llm/checkpoints/<POC_SYNC_TAG>/
#   - POC_MODE=bench_and_join : 实例 B 并行编译 C++ 引擎(-j 6 防 L4 nvcc OOM)、构建 16KiB 对齐
#                               OLMoE .les.gguf，并先行跑完 G0/B0/B1/B2 基线测速与原版/未重训 PPL；
#                               随后自动汇合拉取实例 A 产出的 la_commit2.gguf，无损 attach 拼包并完成
#                               3 题对话盲测 + 重训后 PPL + Ours 384 槽测速与成绩单汇总
#   - POC_MODE=all (默认)     : 单台机器从头到尾一键跑完 [1/5]..[5/5]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

POC_MODE="${POC_MODE:-all}"
POC_SYNC_TAG="${POC_SYNC_TAG:-olmoe_poc_latest}"
JOIN_WAIT_SEC="${JOIN_WAIT_SEC:-3600}"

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
RCLONE_SYNC_DIR="gdrive:ssd_llm/checkpoints/${POC_SYNC_TAG}"

mkdir -p "${FAST_ROOT}" "${OUT_DIR}" "${WORK_DIR}/stage_a" "${WORK_DIR}/stage_b"

if [[ "$(uname -s)" == "Darwin" ]]; then
    BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build}"
    CMAKE_GPU_ARGS=(-DGGML_METAL=ON)
    N_JOBS="${BUILD_JOBS:-$(sysctl -n hw.logicalcpu)}"
    DTYPE="${DTYPE:-fp32}"
else
    BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-cuda}"
    CMAKE_GPU_ARGS=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native)
    RAW_CORES="$(nproc)"
    # 限制 nvcc 并发数 <= 6，避免 Colab L4 12 线程并发编译 CUDA 模板触发容器 OOM 回收
    N_JOBS="${BUILD_JOBS:-$(( RAW_CORES > 6 ? 6 : RAW_CORES ))}"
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

has_rclone_gdrive() {
    command -v rclone >/dev/null 2>&1 && rclone listremotes 2>/dev/null | grep -q "^gdrive:"
}

download_hf_snapshot() {
    echo ""
    echo "=== 准备 HuggingFace 同源权重 (${HF_MODEL}) ==="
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
}

echo "======================================================================"
echo "  SSD-LLM 第 4 步最小可行性验证 (OLMoE-1B-7B End-to-End PoC)"
echo "  运行模式: POC_MODE=${POC_MODE} (sync_tag=${POC_SYNC_TAG})"
echo "  模型: ${HF_MODEL} (dtype=${DTYPE}, span=${COMMIT_SPAN}, rank=${LA_RANK}, build_jobs=${N_JOBS})"
echo "  本地高速盘目录: ${FAST_ROOT}"
echo "======================================================================"

# ==============================================================================
# 分支模式 1：仅运行 PyTorch 自蒸馏训练并推送 la_commit2.gguf (供并行实例 A 使用)
# ==============================================================================
if [[ "${POC_MODE}" == "train_only" ]]; then
    if has_rclone_gdrive && [[ "${KEEP_REMOTE_READY:-0}" != "1" ]]; then
        rclone deletefile "${RCLONE_SYNC_DIR}/READY.json" 2>/dev/null || true
    fi

    download_hf_snapshot

    echo ""
    echo "=== [Train-Only] 启动 Stage A + Top-128 缓存 + Stage B 自蒸馏 -> ${LA_GGUF} ==="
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
    PACKED_LES_GGUF="" \
    ATTACHED_OUT="" \
    bash "${REPO_ROOT}/train/run_closed_loop.sh"

    rm -rf "${WORK_DIR}/teacher_top128"/teacher_topk_shard_*.pt 2>/dev/null || true

    python3 - "${LA_GGUF}" "${WORK_DIR}/READY.json" "${HF_MODEL}" "${COMMIT_SPAN}" "${LA_RANK}" "${STAMP}" <<'PY'
import hashlib, json, sys
from pathlib import Path
la_path, ready_path, hf_model, span, rank, stamp = sys.argv[1:]
h = hashlib.sha256(Path(la_path).read_bytes()).hexdigest()
payload = {
    "status": "ready",
    "timestamp": stamp,
    "hf_model": hf_model,
    "commit_span": int(span),
    "la_rank": int(rank),
    "la_filename": Path(la_path).name,
    "la_bytes": Path(la_path).stat().st_size,
    "sha256": h,
}
Path(ready_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
print("[Train-Only] 生成就绪信标:", json.dumps(payload, ensure_ascii=False), flush=True)
PY

    if has_rclone_gdrive; then
        echo "=== [Train-Only] 推送 la_commit${COMMIT_SPAN}.gguf 与训练指标至 ${RCLONE_SYNC_DIR}/ ==="
        rclone copy -P "${LA_GGUF}" "${RCLONE_SYNC_DIR}/"
        [[ -f "${WORK_DIR}/stage_a/stage_a_metrics.json" ]] && rclone copy -P "${WORK_DIR}/stage_a/stage_a_metrics.json" "${RCLONE_SYNC_DIR}/"
        [[ -f "${WORK_DIR}/stage_b/stage_b_metrics.json" ]] && rclone copy -P "${WORK_DIR}/stage_b/stage_b_metrics.json" "${RCLONE_SYNC_DIR}/"
        rclone copy -P "${WORK_DIR}/la_commit${COMMIT_SPAN}.gguf" "gdrive:ssd_llm/checkpoints/olmoe_poc_${STAMP}/" || true
        # 最后上传 READY.json 作为原子完成信号
        rclone copy -P "${WORK_DIR}/READY.json" "${RCLONE_SYNC_DIR}/"
        echo "[Train-Only] 已上传 READY.json 至 ${RCLONE_SYNC_DIR}/READY.json！"
    fi
    cat "${WORK_DIR}/stage_b/stage_b_metrics.json"
    exit 0
fi

# ==============================================================================
# [1/5] 编译最小必需 C++ 目标 (all / bench_and_join)
# ==============================================================================
echo ""
echo "=== [1/5] 检查 / 编译 C++ 推理与量化引擎 (${BUILD_DIR}, -j ${N_JOBS}) ==="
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

# ==============================================================================
# [2/5] 准备 16 KiB 对齐 OLMoE .les.gguf (~3.9 GiB)
# ==============================================================================
echo ""
echo "=== [2/5] 准备 16 KiB 对齐 OLMoE .les.gguf ==="
python3 -m pip install -q -U "huggingface_hub" "datasets" "transformers" "accelerate" "safetensors" "sentencepiece"

if [[ ! -f "${BASE_LES}" ]]; then
    if [[ -f "${DRIVE_ROOT}/models/$(basename "${BASE_LES}")" ]]; then
        echo "从已挂载 Google Drive 拷贝基础模型至本地 SSD ..."
        cp -v "${DRIVE_ROOT}/models/$(basename "${BASE_LES}")" "${BASE_LES}"
    elif has_rclone_gdrive && rclone lsf "gdrive:ssd_llm/models/$(basename "${BASE_LES}")" 2>/dev/null | grep -q "OLMoE"; then
        echo "通过 rclone 从 gdrive:ssd_llm/models 拉取基础模型至本地 SSD ..."
        rclone copy -P "gdrive:ssd_llm/models/$(basename "${BASE_LES}")" "${FAST_ROOT}/"
    fi
fi

if [[ ! -f "${BASE_LES}" ]]; then
    download_hf_snapshot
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
    elif has_rclone_gdrive; then
        rclone copy -P "${BASE_LES}" "gdrive:ssd_llm/models/" || true
    fi
else
    echo "本地高速 SSD 已就绪基础模型: ${BASE_LES} ($(du -h "${BASE_LES}" | cut -f1))"
fi

# 评测辅助函数定义（供 bench_and_join 先跑基础组、汇合后再跑重训组）
WT2_TXT="${FAST_ROOT}/wikitext2_test.txt"
prepare_wt2() {
    if [[ ! -f "${WT2_TXT}" ]]; then
        python3 - "${WT2_TXT}" <<'PY'
import sys
from pathlib import Path
from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
Path(sys.argv[1]).write_text("\n".join(x["text"] for x in ds if x.get("text")), encoding="utf-8")
PY
    fi
}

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

# ==============================================================================
# 在 bench_and_join 模式下：不等训练完，先把所有不依赖 la_commit2.gguf 的基线全测掉！
# ==============================================================================
BASELINES_PRE_RAN=0
if [[ "${POC_MODE}" == "bench_and_join" ]]; then
    echo ""
    echo "=== [并行流水线预跑] 在等待训练实例产出 la_commit${COMMIT_SPAN}.gguf 期间，先行跑完原版 PPL 与 G0/B0/B1/B2 测速 ==="
    if [[ "${RUN_PPL_CHECK}" == "1" ]]; then
        prepare_wt2
        echo ">>> [PPL 1/3] 原版原生路由 (Native Q4_K) ..."
        run_ppl "native" "${BASE_LES}"
        echo ">>> [PPL 2/3] 未重训跨2层承诺路由 (Untrained Commit-2, LLAMA_MOE_COMMIT_PREFILL=1) ..."
        run_ppl "untrained_commit2" "${BASE_LES}" LLAMA_MOE_COMMIT_SPAN=2 LLAMA_MOE_COMMIT_PREFILL=1
    fi
    run_speed_case "00_G0_Full_VRAM_64slots" "${BASE_LES}" 0  0  0
    run_speed_case "01_B0_No_Window"         "${BASE_LES}" 64 0  0
    run_speed_case "02_B1_Passive_24slots"   "${BASE_LES}" 64 24 0
    run_speed_case "03_B2_Spec1_24slots"     "${BASE_LES}" 64 16 8
    BASELINES_PRE_RAN=1

    echo ""
    echo "=== [汇合阶段] 轮询 ${RCLONE_SYNC_DIR}/READY.json 拉取并行训练实例产出的 la_commit${COMMIT_SPAN}.gguf ==="
    JOINED_OK=0
    if has_rclone_gdrive; then
        DEADLINE=$(( $(date +%s) + JOIN_WAIT_SEC ))
        while [[ $(date +%s) -lt ${DEADLINE} ]]; do
            if rclone lsf "${RCLONE_SYNC_DIR}/READY.json" 2>/dev/null | grep -q "READY.json"; then
                echo "检测到训练完成信标 READY.json，开始拉取 la_commit${COMMIT_SPAN}.gguf 与训练指标 ..."
                rclone copy -P "${RCLONE_SYNC_DIR}/" "${WORK_DIR}/"
                [[ -f "${WORK_DIR}/stage_a_metrics.json" ]] && cp -f "${WORK_DIR}/stage_a_metrics.json" "${WORK_DIR}/stage_a/stage_a_metrics.json"
                [[ -f "${WORK_DIR}/stage_b_metrics.json" ]] && cp -f "${WORK_DIR}/stage_b_metrics.json" "${WORK_DIR}/stage_b/stage_b_metrics.json"
                if [[ -f "${LA_GGUF}" ]]; then
                    python3 "${REPO_ROOT}/tools/moe/convert_les_gguf.py" attach \
                        --model "${BASE_LES}" \
                        --la "${LA_GGUF}" \
                        --out "${COMMIT_LES}" \
                        --span "${COMMIT_SPAN}" \
                        --align 16384
                    JOINED_OK=1
                    break
                fi
            fi
            echo "[$(date +%H:%M:%S)] 并行训练实例仍在训练中，20 秒后再次检查 ${RCLONE_SYNC_DIR}/READY.json ..."
            sleep 20
        done
    fi

    if [[ "${JOINED_OK}" != "1" ]]; then
        echo "未从远端汇合到 la_commit${COMMIT_SPAN}.gguf，自动回退至本机执行自蒸馏训练与 attach ..."
        download_hf_snapshot
        HF_MODEL="${HF_SNAP_DIR}" COMMIT_SPAN="${COMMIT_SPAN}" HEAD_TYPE="${HEAD_TYPE}" \
        LA_RANK="${LA_RANK}" SEQ_LEN="${SEQ_LEN}" MAX_SEQS="${MAX_SEQS}" VAL_SEQS="${VAL_SEQS}" \
        STAGE_A_EPOCHS="${STAGE_A_EPOCHS}" STAGE_B_EPOCHS="${STAGE_B_EPOCHS}" \
        BATCH_SIZE_A="${BATCH_SIZE_A}" BATCH_SIZE_B="${BATCH_SIZE_B}" GRAD_ACCUM_B="${GRAD_ACCUM_B}" \
        DTYPE="${DTYPE}" WORK_DIR="${WORK_DIR}" PACKED_LES_GGUF="${BASE_LES}" ATTACHED_OUT="${COMMIT_LES}" \
        bash "${REPO_ROOT}/train/run_closed_loop.sh"
    fi
else
    # 单实例全闭环模式 (POC_MODE=all)
    download_hf_snapshot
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
    rm -rf "${WORK_DIR}/teacher_top128"/teacher_topk_shard_*.pt 2>/dev/null || true
fi

# ==============================================================================
# [5/5] 三合一验效：直观对话质量 + WikiText-2 PPL + 同等受限内存 O_DIRECT 速度
# ==============================================================================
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
    prepare_wt2
    if [[ "${BASELINES_PRE_RAN}" != "1" ]]; then
        echo ">>> [PPL 1/3] 原版原生路由 (Native Q4_K) ..."
        run_ppl "native" "${BASE_LES}"
        echo ">>> [PPL 2/3] 未重训跨2层承诺路由 (Untrained Commit-2, LLAMA_MOE_COMMIT_PREFILL=1) ..."
        run_ppl "untrained_commit2" "${BASE_LES}" LLAMA_MOE_COMMIT_SPAN=2 LLAMA_MOE_COMMIT_PREFILL=1
    fi
    echo ">>> [PPL 3/3] 重训后跨2层承诺路由 (Trained Stage A+B Commit-2, LLAMA_MOE_COMMIT_PREFILL=1) ..."
    run_ppl "trained_commit2" "${COMMIT_LES}" LLAMA_MOE_COMMIT_PREFILL=1 --moe-predictor
fi

echo ""
echo "=== [5C/5] 同等受限内存预算（每层 24/64 = 37.5% 专家槽位，共 384 槽）直通 SSD 测速 ==="
if [[ "${BASELINES_PRE_RAN}" != "1" ]]; then
    run_speed_case "00_G0_Full_VRAM_64slots" "${BASE_LES}" 0  0  0
    run_speed_case "01_B0_No_Window"         "${BASE_LES}" 64 0  0
    run_speed_case "02_B1_Passive_24slots"   "${BASE_LES}" 64 24 0
    run_speed_case "03_B2_Spec1_24slots"     "${BASE_LES}" 64 16 8
fi
run_speed_case "04_Ours_Trained_Commit2_24slots"  "${COMMIT_LES}" 64 16 8 --moe-predictor
run_speed_case "05_Ours_Trained_Commit2_Skew_384" "${COMMIT_LES}" 64 15 8 --moe-predictor LLAMA_MOE_LAYER_WINDOWS=0:23,1:23

echo ""
echo "======================================================================"
echo "  OLMoE-1B-7B 可行性验证最终成绩单"
echo "======================================================================"
echo "--- [A. Stage A/B 自蒸馏训练指标] ---"
[[ -f "${WORK_DIR}/stage_b/stage_b_metrics.json" ]] && cat "${WORK_DIR}/stage_b/stage_b_metrics.json"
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
    [[ -f "${LA_GGUF}" ]] && cp -v "${LA_GGUF}" "${DRIVE_ROOT}/checkpoints/olmoe_la_commit${COMMIT_SPAN}_${STAMP}.gguf" || true
    echo "已归档至 Google Drive: ${DEST}"
elif has_rclone_gdrive; then
    rclone copy -P "${OUT_DIR}" "gdrive:ssd_llm/results/poc_olmoe_${STAMP}/" || true
    [[ -f "${LA_GGUF}" ]] && rclone copy -P "${LA_GGUF}" "gdrive:ssd_llm/checkpoints/" || true
    echo "已通过 rclone 归档至 gdrive:ssd_llm/results/poc_olmoe_${STAMP}/"
fi
