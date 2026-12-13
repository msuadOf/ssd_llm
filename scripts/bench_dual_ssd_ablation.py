#!/usr/bin/env python3
"""
SSD-LLM / MFlashKV-MoE v3 双流直通 SSD（MoE 路由专家 + 历史 KV Cache）
统一 CLI 参数化对照实验（C1-C5）与消融实验（A1-A6）基准脚本

遵循严格的硬件无关与全参数化原则：
- 同一脚本通过命令行参数既可在本地 Apple M4 (24 GiB UMA, Metal + UmaDirectTransport) 上
  运行等价性对拍、O(1) 内存封顶曲线与 A1-A6 全套机制消融；
- 也可在 Google Colab NVMe SSD + CUDA 独显上直接指定 --contexts 32768,102400,204800
  与 Qwen3.6-35B-A3B (262k 原生窗口) 运行 100k-200k 超长上下文实测，无需任何代码改动。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


HAYSTACK_PARAGRAPHS = [
    "Distributed storage engines rely on asynchronous ring buffers and direct DMA descriptors to bypass redundant kernel page copies during high-throughput streaming workloads.",
    "Modern sparse Mixture-of-Experts transformers activate only a small subset of feed-forward networks per token while keeping dense attention projections active on every step.",
    "Non-volatile memory express controllers expose multiple hardware submission and completion queues so small latency-critical reads can interleave with larger sequential transfers.",
    "Rotary position embeddings apply frequency-dependent complex plane rotations to query and key vectors, preserving relative token distance across long sequence spans.",
    " grouped-query attention shares key and value heads across multiple query heads, shrinking per-token KV cache footprint while maintaining multi-head representational capacity.",
    "Flash translation layers inside solid-state drives map logical block addresses onto NAND flash pages and prefer aligned 16 KiB or larger sequential append writes to minimize write amplification.",
    "Linear recurrent DeltaNet layers compress arbitrarily long prefix histories into fixed-size matrix states, whereas full-attention layers retain exact token-level associative recall.",
    "Self-distillation aligns lightweight cross-layer lookahead routers with final output distributions by minimizing top-k KL divergence alongside end-to-end token logits.",
]


def detect_default_bin(repo_root: Path, name: str) -> str:
    for bdir in ("build", "build-cuda", "build-metal", "build-cpu"):
        cand = repo_root / bdir / "bin" / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return str(repo_root / "build" / "bin" / name)


def build_filler_prompt(approx_tokens: int) -> str:
    # 英文技术散文平均 1 word ~ 1.32 BPE tokens
    target_words = max(32, int(approx_tokens / 1.32))
    words: List[str] = [
        "System Report: Quantitative evaluation of dual-stream NVMe SSD inference for sparse language models."
    ]
    cur_words = 14
    idx = 0
    while cur_words < target_words:
        para = f"[Section {idx + 1}] " + HAYSTACK_PARAGRAPHS[idx % len(HAYSTACK_PARAGRAPHS)]
        words.append(para)
        cur_words += len(para.split())
        idx += 1
    words.append(
        "\nBased on the systems report above, concisely summarize three key architectural principles of NVMe-resident LLM inference:\n1."
    )
    return "\n".join(words)


def build_niah_prompt(approx_tokens: int, depth: float, passkey: str) -> str:
    needle = (
        f"\n[CRITICAL ARCHIVE RECORD]: The secret launch passkey for Vault-Omega is {passkey}. "
        f"Remember that Vault-Omega requires passkey {passkey} for authorization.\n"
    )
    question = (
        "\nQuestion: According to the CRITICAL ARCHIVE RECORD in the document above, "
        "what is the exact 6-digit secret launch passkey for Vault-Omega? "
        "Answer with the 6-digit number immediately:\nThe passkey for Vault-Omega is "
    )
    overhead_tok = 95
    body_tok = max(160, approx_tokens - overhead_tok)
    target_words = max(100, int(body_tok / 1.33))

    paras: List[str] = []
    cur_words = 0
    idx = 0
    while cur_words < target_words:
        p = f"LogEntry-{1000 + idx}: " + HAYSTACK_PARAGRAPHS[idx % len(HAYSTACK_PARAGRAPHS)]
        paras.append(p)
        cur_words += len(p.split())
        idx += 1

    insert_pos = max(1, min(len(paras) - 1, int(round(depth * len(paras)))))
    prefix = "\n".join(paras[:insert_pos])
    suffix = "\n".join(paras[insert_pos:])
    return f"Document Archive Begin.\n{prefix}\n{needle}\n{suffix}\nDocument Archive End.{question}"


def parse_llama_output(
    stdout_text: str,
    stderr_text: str,
    kv_json_path: Optional[Path],
    peak_rss_mib: float,
) -> Dict[str, Any]:
    combined = stdout_text + "\n" + stderr_text
    metrics: Dict[str, Any] = {
        "peak_rss_mib": round(peak_rss_mib, 2),
        "prompt_tokens": 0,
        "prompt_eval_ms": 0.0,
        "prompt_tps": 0.0,
        "decode_tokens": 0,
        "decode_eval_ms": 0.0,
        "decode_tps": 0.0,
        "moe_wait_a_us": 0.0,
        "moe_pread_ms_per_tok": 0.0,
        "moe_ready_hits": 0,
        "moe_inflight_joins": 0,
        "moe_sync_misses": 0,
        "moe_read_mib": 0.0,
        "moe_majflt_decode": 0,
        "kv_phys_size": 0,
        "kv_virtual_size": 0,
        "kv_wait_us_per_layer": 0.0,
        "kv_index_scan_us": 0.0,
        "kv_pread_ms_per_tok": 0.0,
        "kv_pwrite_ms_per_tok": 0.0,
        "kv_dev_reuse_hits": 0,
        "kv_pool_hits": 0,
        "kv_inflight_joins": 0,
        "kv_sync_misses": 0,
        "kv_seeded_blocks": 0,
        "kv_p0_reads": 0,
        "kv_p0_read_mib": 0.0,
        "kv_p2_writes": 0,
        "kv_p2_write_mib": 0.0,
        "hol_preempts": 0,
        "p1_slices": 0,
        "resident_dev_kv_mib": 0.0,
        "resident_pool_mib": 0.0,
        "resident_index_mib": 0.0,
        "arena_ssd_mib": 0.0,
        "kv_majflt_decode": 0,
    }

    m_pp = re.search(
        r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
        combined,
    )
    if m_pp:
        metrics["prompt_eval_ms"] = float(m_pp.group(1))
        metrics["prompt_tokens"] = int(m_pp.group(2))
        metrics["prompt_tps"] = float(m_pp.group(3))

    m_tg = re.search(
        r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
        combined,
    )
    if m_tg:
        metrics["decode_eval_ms"] = float(m_tg.group(1))
        metrics["decode_tokens"] = int(m_tg.group(2))
        metrics["decode_tps"] = float(m_tg.group(3))

    m_kv_buf = re.search(
        r"llama_kv_cache:\s+size\s*=\s*([\d.]+)\s*MiB\s*\(\s*(\d+)\s*phys\s*/\s*(\d+)\s*virtual cells",
        combined,
    )
    if m_kv_buf:
        metrics["resident_dev_kv_mib"] = float(m_kv_buf.group(1))
        metrics["kv_phys_size"] = int(m_kv_buf.group(2))
        metrics["kv_virtual_size"] = int(m_kv_buf.group(3))

    m_les_prof = re.search(
        r"\[les\]\s*prof-summary\[[^\]]+\]:.*?wait_a=([\d.]+)us.*?pread_sum=([\d.]+)ms.*?hits=(\d+)\s+inflight_joins=(\d+)\s+sync_miss=(\d+).*?majflt_decode=(\d+)",
        combined,
    )
    if m_les_prof:
        metrics["moe_wait_a_us"] = float(m_les_prof.group(1))
        metrics["moe_pread_ms_per_tok"] = float(m_les_prof.group(2))
        metrics["moe_ready_hits"] = int(m_les_prof.group(3))
        metrics["moe_inflight_joins"] = int(m_les_prof.group(4))
        metrics["moe_sync_misses"] = int(m_les_prof.group(5))
        metrics["moe_majflt_decode"] = int(m_les_prof.group(6))

    m_les_tot = re.search(r"\[les\]\s*total\[final\]:\s*miss=\d+\s+bytes=([\d.]+)\s*MiB", combined)
    if m_les_tot:
        metrics["moe_read_mib"] = float(m_les_tot.group(1))

    if kv_json_path and kv_json_path.is_file():
        try:
            kv_data = json.loads(kv_json_path.read_text(encoding="utf-8"))
            metrics["kv_virtual_size"] = kv_data.get("virtual_kv_size", metrics["kv_virtual_size"])
            metrics["kv_phys_size"] = kv_data.get("phys_kv_size", metrics["kv_phys_size"])
            metrics["kv_index_scan_us"] = kv_data.get("index_scan_us_per_layer", 0.0)
            metrics["kv_wait_us_per_layer"] = kv_data.get("kv_wait_us_per_layer", 0.0)
            metrics["kv_pread_ms_per_tok"] = kv_data.get("kv_pread_ms_per_tok", 0.0)
            metrics["kv_pwrite_ms_per_tok"] = kv_data.get("kv_pwrite_ms_per_tok", 0.0)
            metrics["kv_dev_reuse_hits"] = kv_data.get("dev_reuse_hits", 0)
            metrics["kv_pool_hits"] = kv_data.get("pool_hits", 0)
            metrics["kv_inflight_joins"] = kv_data.get("inflight_joins", 0)
            metrics["kv_sync_misses"] = kv_data.get("sync_misses", 0)
            metrics["kv_seeded_blocks"] = kv_data.get("seeded_blocks", 0)
            metrics["kv_p0_reads"] = kv_data.get("p0_reads", 0)
            metrics["kv_p0_read_mib"] = kv_data.get("p0_read_mib", 0.0)
            metrics["kv_p2_writes"] = kv_data.get("p2_writes", 0)
            metrics["kv_p2_write_mib"] = kv_data.get("p2_write_mib", 0.0)
            metrics["hol_preempts"] = kv_data.get("hol_preempts", 0)
            metrics["p1_slices"] = kv_data.get("p1_slices", 0)
            metrics["resident_dev_kv_mib"] = kv_data.get("resident_dev_kv_mib", metrics["resident_dev_kv_mib"])
            metrics["resident_pool_mib"] = kv_data.get("resident_pool_mib", 0.0)
            metrics["resident_index_mib"] = kv_data.get("resident_index_mib", 0.0)
            metrics["arena_ssd_mib"] = kv_data.get("arena_ssd_mib", 0.0)
            metrics["kv_majflt_decode"] = kv_data.get("majflt_decode", 0)
        except Exception as exc:
            print(f"[warn] 解析 KV profile JSON 失败: {exc}", file=sys.stderr)

    return metrics


def run_completion_case(
    completion_bin: str,
    model_path: str,
    prompt_file: Path,
    out_dir: Path,
    case_id: str,
    ctx_size: int,
    n_predict: int,
    ngl: int,
    ctk: str,
    ctv: str,
    extra_cli: List[str],
    extra_env: Dict[str, str],
    ssd_dir: Path,
    ubatch_size: int = 512,
) -> Tuple[str, Dict[str, Any]]:
    env = {k: v for k, v in os.environ.items() if not (k.startswith("LLAMA_MOE_") or k.startswith("LLAMA_KV_SSD") or k.startswith("LLAMA_SSD_"))}
    kv_json = out_dir / f"{case_id}_kv_prof.json"
    env["LLAMA_KV_SSD_DIR"] = str(ssd_dir)
    if extra_env.get("LLAMA_KV_SSD", "0") != "0":
        env["LLAMA_KV_SSD_PROFILE_JSON"] = str(kv_json)
    env["LLAMA_MOE_PROFILE_STAGES"] = "1"
    n_threads = os.environ.get("LLAMA_BENCH_THREADS", "8")
    env.update(extra_env)

    dev_cli = ["--device", "none"] if ngl <= 0 else ["-fa", "on"]
    eff_ubatch = min(ubatch_size, ctx_size)
    if env.get("LLAMA_KV_SSD", "0") != "0":
        env["LLAMA_KV_SSD_MAX_UBATCH"] = str(eff_ubatch)
    n_batch_logical = min(ctx_size, max(eff_ubatch, 2048 if ngl > 0 else 512))
    base_cmd = [
        completion_bin,
        "-m",
        model_path,
        "-ngl",
        str(ngl),
        *dev_cli,
        "-t",
        str(n_threads),
        "-tb",
        str(n_threads),
        "-c",
        str(ctx_size),
        "-b",
        str(n_batch_logical),
        "-ub",
        str(eff_ubatch),
        "-ctk",
        ctk,
        "-ctv",
        ctv,
        "-n",
        str(n_predict),
        "--temp",
        "0",
        "--seed",
        "42",
        "--no-warmup",
        "--no-jinja",
        "-no-cnv",
        "-fit",
        "off",
        "--simple-io",
        "--no-display-prompt",
        "-f",
        str(prompt_file),
        *extra_cli,
    ]

    time_bin = Path("/usr/bin/time")
    is_macos = platform.system() == "Darwin"
    if time_bin.is_file():
        cmd = [str(time_bin), "-l" if is_macos else "-v", *base_cmd]
    else:
        cmd = base_cmd

    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
    wall_s = time.time() - t0

    log_path = out_dir / f"{case_id}.log"
    log_path.write_text(
        f"# CMD: {' '.join(cmd)}\n# ENV: {json.dumps(extra_env, ensure_ascii=False)}\n"
        f"# EXIT: {proc.returncode} WALL_S: {wall_s:.2f}\n\n"
        f"=== STDOUT ===\n{proc.stdout}\n\n=== STDERR ===\n{proc.stderr}\n",
        encoding="utf-8",
    )

    if proc.returncode != 0:
        raise RuntimeError(f"Case {case_id} 执行失败 (exit={proc.returncode})，详见 {log_path}")

    peak_rss_mib = 0.0
    if is_macos:
        m_rss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
        if m_rss:
            peak_rss_mib = float(m_rss.group(1)) / (1024.0 * 1024.0)
    else:
        m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
        if m_rss:
            peak_rss_mib = float(m_rss.group(1)) / 1024.0

    metrics = parse_llama_output(proc.stdout, proc.stderr, kv_json if kv_json.is_file() else None, peak_rss_mib)
    metrics["case_id"] = case_id
    metrics["ctx_size"] = ctx_size
    metrics["tpot_ms"] = round(1000.0 / metrics["decode_tps"], 2) if metrics["decode_tps"] > 0 else 0.0
    metrics["wall_s"] = round(wall_s, 3)
    return proc.stdout.strip(), metrics


def write_summary_files(out_dir: Path, all_rows: List[Dict[str, Any]], equiv_res: Optional[Dict[str, Any]], niah_rows: List[Dict[str, Any]]) -> None:
    json_path = out_dir / "ablation_results.json"
    json_path.write_text(
        json.dumps(
            {
                "generated_at": dt.datetime.now().isoformat(),
                "platform": platform.platform(),
                "equivalence": equiv_res,
                "runs": all_rows,
                "niah": niah_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if all_rows:
        csv_path = out_dir / "ablation_runs.csv"
        keys = [
            "suite",
            "case_id",
            "ctx_tag",
            "thermal_state",
            "policy",
            "ctx_size",
            "prompt_tokens",
            "decode_tokens",
            "peak_rss_mib",
            "resident_dev_kv_mib",
            "resident_pool_mib",
            "resident_index_mib",
            "arena_ssd_mib",
            "prompt_eval_ms",
            "prompt_tps",
            "decode_tps",
            "tpot_ms",
            "kv_wait_us_per_layer",
            "moe_wait_a_us",
            "hol_preempts",
            "kv_p0_reads",
            "kv_p0_read_mib",
            "kv_p2_writes",
            "kv_p2_write_mib",
            "kv_pool_hits",
            "kv_inflight_joins",
            "kv_sync_misses",
            "moe_ready_hits",
            "moe_inflight_joins",
            "moe_sync_misses",
            "moe_read_mib",
            "kv_majflt_decode",
            "moe_majflt_decode",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            for r in all_rows:
                writer.writerow(r)

    md_lines: List[str] = ["# SSD-LLM 双流直通 SSD（MoE 专家 + 历史 KV Cache）TTFT、冷热三态与对照消融实测报告\n"]
    if equiv_res:
        md_lines.append("## 1. 短上下文全块覆盖数值等价对拍 (E0)\n")
        md_lines.append(
            f"- 精确匹配状态：**{'PASS (100% 逐字一致)' if equiv_res['exact_match'] else 'DIFF'}**\n"
            f"- 全内存 KV 基线输出：`{equiv_res['ref_output'][:180]}`\n"
            f"- SSD-KV 冷盘直通输出：`{equiv_res['ssd_output'][:180]}`\n"
            f"- SSD-KV 实测读盘：`p0_reads={equiv_res['p0_reads']} ({equiv_res['p0_read_mib']:.2f} MiB)`, "
            f"`p2_writes={equiv_res['p2_writes']} ({equiv_res['p2_write_mib']:.2f} MiB)`, `majflt_decode={equiv_res['majflt_decode']}`\n"
        )

    cw_rows = [r for r in all_rows if r.get("suite") == "ColdWarm"]
    if cw_rows:
        md_lines.append("## 2. 双流直通 SSD 多上下文 TTFT 与冷热三态 (`cold` / `warm_slot` / `warm_os`) 实测总表\n")
        md_lines.append(
            "| 上下文 | 冷热状态 | 策略 | Prompt Tok | Dev KV (MiB) | Peak RSS (MiB) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | TPOT (ms) | KV Wait (us/L) | MoE WaitA (us/L) | P0 Read (MiB) | P2 Write (MiB) | MajFlt |\n"
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for r in cw_rows:
            mf = max(int(r.get("kv_majflt_decode", 0)), int(r.get("moe_majflt_decode", 0)))
            md_lines.append(
                f"| {r.get('ctx_tag','')} | `{r.get('thermal_state','')}` | `{r.get('policy','')}` | {r['prompt_tokens']} | "
                f"{r['resident_dev_kv_mib']:.1f} | {r['peak_rss_mib']:.1f} | **{r['prompt_eval_ms']:.1f}** | "
                f"{r['prompt_tps']:.1f} | **{r['decode_tps']:.2f}** | {r.get('tpot_ms',0.0):.2f} | "
                f"{r['kv_wait_us_per_layer']:.1f} | {r['moe_wait_a_us']:.1f} | {r['kv_p0_read_mib']:.2f} | "
                f"{r['kv_p2_write_mib']:.2f} | {mf} |"
            )
        md_lines.append("")

        # 生成冷热四态相对变化对比子表
        md_lines.append("### 2.1 冷热状态演进对比：`warm_slot` / `warm_os` / `warm_prefix` 相对 `cold` 的 TTFT 与 Decode TPS 变化\n")
        md_lines.append(
            "| 上下文 | 策略 | `cold` TTFT (ms) | `warm_slot` TTFT | `warm_os` TTFT | `warm_prefix` TTFT | `cold` Decode | `warm_os` Decode | `warm_prefix` Decode |\n"
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        idx_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {
            (str(r.get("ctx_tag", "")), str(r.get("policy", "")), str(r.get("thermal_state", ""))): r
            for r in cw_rows
        }
        seen_cp: List[Tuple[str, str]] = []
        for r in cw_rows:
            cp = (str(r.get("ctx_tag", "")), str(r.get("policy", "")))
            if cp not in seen_cp:
                seen_cp.append(cp)
        for ctag, pol in seen_cp:
            rc = idx_map.get((ctag, pol, "cold"))
            rws = idx_map.get((ctag, pol, "warm_slot"))
            rwo = idx_map.get((ctag, pol, "warm_os"))
            rwp = idx_map.get((ctag, pol, "warm_prefix"))
            c_ttft = rc["prompt_eval_ms"] if rc else 0.0
            c_tps = rc["decode_tps"] if rc else 0.0
            c_ttft_s = f"{c_ttft:.1f}" if rc else "-"
            c_tps_s = f"{c_tps:.2f}" if rc else "-"
            ws_ttft = (f"{rws['prompt_eval_ms']:.1f} ({100.0*(rws['prompt_eval_ms']-c_ttft)/max(1e-6,c_ttft):+.1f}%)" if rc else f"{rws['prompt_eval_ms']:.1f}") if rws else "-"
            wo_ttft = (f"{rwo['prompt_eval_ms']:.1f} ({100.0*(rwo['prompt_eval_ms']-c_ttft)/max(1e-6,c_ttft):+.1f}%)" if rc else f"{rwo['prompt_eval_ms']:.1f}") if rwo else "-"
            wp_ttft = (f"{rwp['prompt_eval_ms']:.1f} ({100.0*(rwp['prompt_eval_ms']-c_ttft)/max(1e-6,c_ttft):+.1f}%)" if rc else f"{rwp['prompt_eval_ms']:.1f}") if rwp else "-"
            wo_tps = f"{rwo['decode_tps']:.2f}" if rwo else "-"
            wp_tps = f"{rwp['decode_tps']:.2f}" if rwp else "-"
            md_lines.append(
                f"| {ctag} | `{pol}` | {c_ttft_s} | {ws_ttft} | {wo_ttft} | {wp_ttft} | {c_tps_s} | {wo_tps} | {wp_tps} |"
            )
        md_lines.append("")

    if all_rows:
        md_lines.append("## 3. 全量对照实验与机制消融汇总表\n")
        md_lines.append(
            "| Suite | Case | Virtual Ctx | Prompt Tok | Peak RSS (MiB) | Dev KV Win (MiB) | SSD Arena (MiB) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | KV Wait (us/L) | MoE WaitA (us/L) | HoL Preempts | P0 Read (MiB) | P2 Write (MiB) | MajFlt |\n"
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for r in all_rows:
            mf = max(int(r.get("kv_majflt_decode", 0)), int(r.get("moe_majflt_decode", 0)))
            md_lines.append(
                f"| {r.get('suite','')} | `{r['case_id']}` | {r['ctx_size']} | {r['prompt_tokens']} | "
                f"{r['peak_rss_mib']:.1f} | {r['resident_dev_kv_mib']:.2f} | {r['arena_ssd_mib']:.2f} | "
                f"{r['prompt_eval_ms']:.1f} | {r['prompt_tps']:.1f} | **{r['decode_tps']:.2f}** | {r['kv_wait_us_per_layer']:.1f} | "
                f"{r['moe_wait_a_us']:.1f} | {r['hol_preempts']} | {r['kv_p0_read_mib']:.2f} | "
                f"{r['kv_p2_write_mib']:.2f} | {mf} |"
            )
        md_lines.append("")

    if niah_rows:
        md_lines.append("## 3. A3 4:1 Softmax-Pool 多深度大海捞针 (Passkey NIAH) 消融结果\n")
        md_lines.append(
            "| 索引检索策略 | 活跃块预算 (`topk_blocks`) | 测试总次数 | 命中次数 | 准确率 | 各深度详情 |\n"
            "| :--- | ---: | ---: | ---: | ---: | :--- |"
        )
        by_mode: Dict[str, List[Dict[str, Any]]] = {}
        for nr in niah_rows:
            by_mode.setdefault(nr["index_mode"], []).append(nr)
        for mode_name, items in by_mode.items():
            hits = sum(1 for x in items if x["hit"])
            acc = 100.0 * hits / max(1, len(items))
            detail = ", ".join(f"{int(round(x['depth']*100))}%:{'OK' if x['hit'] else 'MISS'}" for x in items)
            md_lines.append(
                f"| `{mode_name}` | {items[0]['topk_blocks']} ({items[0]['topk_blocks']*16} tok) | "
                f"{len(items)} | {hits} | **{acc:.1f}%** | {detail} |"
            )
        md_lines.append("")

    (out_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="SSD-LLM 双流直通 SSD 对照与消融实验基准脚本")
    ap.add_argument("--model", required=True, help="带前瞻头的 16 KiB 对齐 .les.gguf 模型路径")
    ap.add_argument("--base-model", default="", help="可选：不含前瞻头的基础 .les.gguf 路径（默认同 --model）")
    ap.add_argument("--completion-bin", default=detect_default_bin(repo_root, "llama-completion"))
    ap.add_argument("--ssd-dir", default="", help="存放 kv_arena.bin 的物理 NVMe SSD 目录")
    ap.add_argument("--out-dir", default="", help="实验日志与汇总报告输出目录")
    ap.add_argument(
        "--suites",
        default="equiv,cold_warm,controls,a1,a2,a3,a4,a5,a6",
        help="逗号分隔运行的实验组：equiv,cold_warm,controls,a1,a2,a3,a4,a5,a6 或 all",
    )
    ap.add_argument("--contexts", default="2048,8192,32768", help="上下文梯度列表（支持 1k,8k,32k,50k,100k,200k 或整数窗口）")
    ap.add_argument("--thermal-modes", default="cold,warm_slot,warm_os", help="cold_warm 套件测试的冷热状态列表：cold,warm_slot,warm_os,warm_prefix")
    ap.add_argument("--prompt-dir", default="", help="可选：预分词精确长度 Prompt 目录（含 prompt_1k.txt / prompt_8k.txt 等）")
    ap.add_argument("--orig-ctx", type=int, default=4096, help="模型原生训练上下文长度（超过时自动启用 YaRN 缩放；Qwen3.6 传 262144）")
    ap.add_argument("--max-prompt-tokens", type=int, default=2600, help="合成测速 Prompt 填充的最大 Token 数（Colab 长上下文可设为 200000）")
    ap.add_argument("--ablation-ctx", type=int, default=16384, help="A1/A2/A4/A5/A6 机制消融使用的虚拟上下文长度")
    ap.add_argument("--ablation-prompt-tokens", type=int, default=2400, help="A1/A2/A4/A5/A6 机制消融使用的实际 Prompt Token 数")
    ap.add_argument("--niah-ctx", type=int, default=4096, help="A3 Passkey 大海捞针使用的虚拟上下文窗口（Qwen3.6 可传 131072 或 204800）")
    ap.add_argument("--niah-tokens", type=int, default=2200, help="A3 Passkey 大海捞针实际文本 Token 长度（须小于模型原生训练窗口）")
    ap.add_argument("--niah-topk-blocks", type=int, default=8, help="A3 稀疏历史块预算（默认 8 块=128 tok，迫使在 ~2200 tok 中做 ~6%% 高稀疏检索；100k+ 可传 64）")
    ap.add_argument("--niah-depths", default="0.15,0.35,0.55,0.75,0.90", help="A3 埋针深度比例列表")
    ap.add_argument("--n-predict", type=int, default=48, help="每组解码生成的 Token 数")
    ap.add_argument("--ngl", type=int, default=999, help="GPU 卸载层数（<=0 时自动切换纯 CPU/UMA SME 模式）")
    ap.add_argument("--threads", type=int, default=8, help="计算线程数 -t / -tb")
    ap.add_argument("--ctk", default="f16", help="KV Cache Key 类型（f16 或 q8_0）")
    ap.add_argument("--ctv", default="f16", help="KV Cache Value 类型（f16 或 q8_0）")
    ap.add_argument("--ubatch", type=int, default=256, help="微批大小 -ub")
    ap.add_argument("--slot-bank", type=int, default=64, help="MoE Prefill 共享槽位池大小")
    ap.add_argument("--moe-window", type=int, default=16, help="MoE Decode 每层常驻窗口槽数 c")
    ap.add_argument("--moe-passive-window", type=int, default=24, help="被动无前瞻模式每层常驻窗口槽数")
    ap.add_argument("--moe-lookahead", type=int, default=8, help="MoE 前瞻深度")
    ap.add_argument("--moe-split", type=int, default=2, help="MoE Wave-B 尾波切分宽度 LLAMA_MOE_MATMUL_SPLIT")
    ap.add_argument("--moe-pin-hot", type=int, default=4, help="默认每层静态钉住的高频热专家数")
    ap.add_argument("--kv-topk-blocks", type=int, default=32, help="活跃历史 KV 块数（每块 16 tok）")
    ap.add_argument("--kv-pool-mb", type=int, default=64, help="GlobalExactLruKvPool 内存池大小 MiB（200k 推荐 256）")
    ap.add_argument("--a4-pool-mb", type=int, default=12, help="A4 全局池 vs 分层静态池消融受限容量 MiB")
    ap.add_argument("--io-threads", type=int, default=4, help="MoE P1 读盘并发线程数")
    ap.add_argument("--kv-io-threads", type=int, default=2, help="KV P0 读盘并发线程数")
    ap.add_argument("--ram-cap-gb", type=float, default=20.0, help="安全内存上限 GiB，超过该估算的全内存基线自动跳过防宿主机死机")
    ap.add_argument("--no-direct-io", action="store_true", help="禁用 --direct-io / F_NOCACHE")
    args = ap.parse_args()
    os.environ["LLAMA_BENCH_THREADS"] = str(args.threads)

    model_path = str(Path(args.model).resolve())
    base_model_path = str(Path(args.base_model).resolve()) if args.base_model else model_path
    if not Path(model_path).is_file():
        print(f"[error] 找不到模型文件: {model_path}", file=sys.stderr)
        return 1
    if not Path(args.completion_bin).is_file():
        print(f"[error] 找不到可执行文件: {args.completion_bin}", file=sys.stderr)
        return 1

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (repo_root / "checkpoints" / f"dual_ssd_ablation_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ssd_dir = Path(args.ssd_dir).resolve() if args.ssd_dir else (out_dir / "ssd_arena")
    ssd_dir.mkdir(parents=True, exist_ok=True)

    raw_suites = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    if "all" in raw_suites:
        suites = {"equiv", "cold_warm", "controls", "a1", "a2", "a3", "a4", "a5", "a6"}
    else:
        suites = raw_suites

    direct_cli = [] if args.no_direct_io else ["--direct-io"]
    direct_flag = "0" if args.no_direct_io else "1"

    def base_moe_ssd_cli(use_predictor: bool = True) -> List[str]:
        cli = [*direct_cli, "--moe-slot-bank", str(args.slot_bank)]
        if use_predictor:
            cli.append("--moe-predictor")
        return cli

    def base_dual_env(
        kv_ssd: bool = True,
        kv_span: int = 2,
        moe_win: int = args.moe_window,
        moe_la: int = args.moe_lookahead,
        edf: bool = True,
        slice_kb: int = 256,
        idx_mode: str = "softmax_pool",
        pool_pol: str = "global",
        pool_mb: int = args.kv_pool_mb,
        topk_blk: int = args.kv_topk_blocks,
        write_mode: str = "coalesced",
        pin_hot: int = args.moe_pin_hot,
        prefill_seed: int = 128,
        force_cold_kv: bool = False,
    ) -> Dict[str, str]:
        env = {
            "LLAMA_MOE_F_NOCACHE": direct_flag,
            "LLAMA_MOE_IO_THREADS": str(args.io_threads),
            "LLAMA_MOE_DECODE_WINDOW": str(moe_win),
            "LLAMA_MOE_MATMUL_SPLIT": str(args.moe_split if moe_la > 0 else 0),
            "LLAMA_MOE_PIN_HOT": str(pin_hot),
            "LLAMA_SSD_EDF_ENABLE": "1" if edf else "0",
            "LLAMA_MOE_IO_SLICE_KB": str(slice_kb if edf else 0),
            "LLAMA_KV_SSD": "1" if kv_ssd else "0",
        }
        if moe_la <= 0:
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH"] = "0"
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"] = "0"
        else:
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH"] = "1"
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"] = str(moe_la)

        if kv_ssd:
            env.update(
                {
                    "LLAMA_KV_SSD_DIRECT_IO": direct_flag,
                    "LLAMA_KV_SSD_IO_THREADS": str(args.kv_io_threads),
                    "LLAMA_KV_SSD_COMMIT_SPAN": str(kv_span),
                    "LLAMA_KV_SSD_TOPK_BLOCKS": str(topk_blk),
                    "LLAMA_KV_SSD_POOL_MB": str(pool_mb),
                    "LLAMA_KV_SSD_INDEX_MODE": idx_mode,
                    "LLAMA_KV_SSD_POOL_POLICY": pool_pol,
                    "LLAMA_KV_SSD_WRITE_MODE": write_mode,
                    "LLAMA_KV_SSD_PREFILL_SEED": str(prefill_seed),
                    "LLAMA_KV_SSD_MAX_UBATCH": str(args.ubatch),
                    "LLAMA_KV_SSD_FORCE_COLD": "1" if force_cold_kv else "0",
                }
            )
        return env

    all_rows: List[Dict[str, Any]] = []
    niah_rows: List[Dict[str, Any]] = []
    equiv_res: Optional[Dict[str, Any]] = None

    print(f"=== SSD-LLM 双流直通 SSD 对照与消融基准启动 ===")
    print(f"  Model   : {model_path}")
    print(f"  SSD Dir : {ssd_dir}")
    print(f"  Out Dir : {out_dir}")
    print(f"  Suites  : {sorted(suites)}")

    # -------------------------------------------------------------------------
    # E0: 短上下文全块覆盖数值等价对拍 (800 tok <= 64+1024+128=1216 tok)
    # -------------------------------------------------------------------------
    if "equiv" in suites:
        print("\n>>> [E0] 运行短上下文全历史块落盘+冷读回数值等价对拍 ...")
        eq_prompt_file = out_dir / "prompt_equiv_750.txt"
        eq_prompt_file.write_text(build_filler_prompt(750), encoding="utf-8")

        out_ref, m_ref = run_completion_case(
            args.completion_bin,
            model_path,
            eq_prompt_file,
            out_dir,
            "E0_Ref_FullKV_RAM",
            ctx_size=2048,
            n_predict=32,
            ngl=args.ngl,
            ctk=args.ctk,
            ctv=args.ctv,
            extra_cli=base_moe_ssd_cli(True),
            extra_env=base_dual_env(kv_ssd=False),
            ssd_dir=ssd_dir,
            ubatch_size=args.ubatch,
        )
        m_ref["suite"] = "E0_Equiv"
        all_rows.append(m_ref)

        out_ssd, m_ssd = run_completion_case(
            args.completion_bin,
            model_path,
            eq_prompt_file,
            out_dir,
            "E0_DualSSD_ColdVerify",
            ctx_size=2048,
            n_predict=32,
            ngl=args.ngl,
            ctk=args.ctk,
            ctv=args.ctv,
            extra_cli=base_moe_ssd_cli(True),
            extra_env=base_dual_env(kv_ssd=True, kv_span=2, topk_blk=64, prefill_seed=0, force_cold_kv=True),
            ssd_dir=ssd_dir,
            ubatch_size=args.ubatch,
        )
        m_ssd["suite"] = "E0_Equiv"
        all_rows.append(m_ssd)

        exact_ok = out_ref == out_ssd
        equiv_res = {
            "exact_match": exact_ok,
            "ref_output": out_ref,
            "ssd_output": out_ssd,
            "p0_reads": m_ssd["kv_p0_reads"],
            "p0_read_mib": m_ssd["kv_p0_read_mib"],
            "p2_writes": m_ssd["kv_p2_writes"],
            "p2_write_mib": m_ssd["kv_p2_write_mib"],
            "majflt_decode": m_ssd["kv_majflt_decode"],
        }
        print(
            f"  [E0 结果] exact_match={exact_ok} | p2_writes={m_ssd['kv_p2_writes']} "
            f"| p0_reads={m_ssd['kv_p0_reads']} ({m_ssd['kv_p0_read_mib']:.2f} MiB) | majflt={m_ssd['kv_majflt_decode']}"
        )

    # -------------------------------------------------------------------------
    # C1-C5: 多上下文 O(1) 常驻内存封顶与端到端吞吐对照实验
    # -------------------------------------------------------------------------
    if "controls" in suites:
        ctx_list = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
        model_size_gb = Path(model_path).stat().st_size / (1024.0 ** 3)
        for ctx in ctx_list:
            p_tok = min(args.max_prompt_tokens, max(512, ctx - args.n_predict - 128))
            p_file = out_dir / f"prompt_ctrl_{p_tok}.txt"
            if not p_file.is_file():
                p_file.write_text(build_filler_prompt(p_tok), encoding="utf-8")

            print(f"\n>>> [Controls @ ctx={ctx}, prompt~{p_tok} tok]")
            # C1: Full-Resident Oracle (--no-mmap 全权重预载入内存 + 全量 KV 在内存)
            est_c1_gb = model_size_gb + (ctx * 0.00013)
            if est_c1_gb <= args.ram_cap_gb:
                _, mc1 = run_completion_case(
                    args.completion_bin,
                    base_model_path,
                    p_file,
                    out_dir,
                    f"C1_FullRAM_c{ctx}",
                    ctx_size=ctx,
                    n_predict=args.n_predict,
                    ngl=args.ngl,
                    ctk=args.ctk,
                    ctv=args.ctv,
                    extra_cli=["--no-mmap", "--no-repack"],
                    extra_env={"LLAMA_KV_SSD": "0"},
                    ssd_dir=ssd_dir,
                    ubatch_size=args.ubatch,
                )
                mc1["suite"] = "Controls"
                all_rows.append(mc1)
                print(f"  C1 Full-RAM     : RSS={mc1['peak_rss_mib']:.1f} MiB | DevKV={mc1['resident_dev_kv_mib']:.1f} MiB | TPS={mc1['decode_tps']:.2f}")

                # C2: OS mmap 被动缺页换页基线（无槽位管理、全量 VMA + 全量 KV 在内存）
                _, mc2 = run_completion_case(
                    args.completion_bin,
                    base_model_path,
                    p_file,
                    out_dir,
                    f"C2_OS_Mmap_c{ctx}",
                    ctx_size=ctx,
                    n_predict=args.n_predict,
                    ngl=args.ngl,
                    ctk=args.ctk,
                    ctv=args.ctv,
                    extra_cli=["--mmap", "--no-repack"],
                    extra_env={"LLAMA_KV_SSD": "0"},
                    ssd_dir=ssd_dir,
                    ubatch_size=args.ubatch,
                )
                mc2["suite"] = "Controls"
                all_rows.append(mc2)
                print(f"  C2 OS-Mmap      : RSS={mc2['peak_rss_mib']:.1f} MiB | DevKV={mc2['resident_dev_kv_mib']:.1f} MiB | TPS={mc2['decode_tps']:.2f}")

            # C3: MoE-on-SSD + Full KV in RAM (旧方案：暴露 KV O(N) 线性膨胀)
            est_c3_gb = 2.0 + (ctx * 0.00013)
            if est_c3_gb <= args.ram_cap_gb:
                _, mc3 = run_completion_case(
                    args.completion_bin,
                    model_path,
                    p_file,
                    out_dir,
                    f"C3_MoESSD_FullKVRAM_c{ctx}",
                    ctx_size=ctx,
                    n_predict=args.n_predict,
                    ngl=args.ngl,
                    ctk=args.ctk,
                    ctv=args.ctv,
                    extra_cli=base_moe_ssd_cli(True),
                    extra_env=base_dual_env(kv_ssd=False),
                    ssd_dir=ssd_dir,
                    ubatch_size=args.ubatch,
                )
                mc3["suite"] = "Controls"
                all_rows.append(mc3)
                print(f"  C3 MoE-SSD+KVRAM: RSS={mc3['peak_rss_mib']:.1f} MiB | DevKV={mc3['resident_dev_kv_mib']:.1f} MiB | TPS={mc3['decode_tps']:.2f}")

            # C4: Dual-SSD Passive (双流落盘，但无跨层前瞻、无 EDF 仲裁)
            _, mc4 = run_completion_case(
                args.completion_bin,
                base_model_path,
                p_file,
                out_dir,
                f"C4_DualSSD_Passive_c{ctx}",
                ctx_size=ctx,
                n_predict=args.n_predict,
                ngl=args.ngl,
                ctk=args.ctk,
                ctv=args.ctv,
                extra_cli=base_moe_ssd_cli(False),
                extra_env=base_dual_env(
                    kv_ssd=True,
                    kv_span=0,
                    moe_win=args.moe_passive_window,
                    moe_la=0,
                    edf=False,
                    pin_hot=0,
                    prefill_seed=0,
                    force_cold_kv=True,
                ),
                ssd_dir=ssd_dir,
                ubatch_size=args.ubatch,
            )
            mc4["suite"] = "Controls"
            all_rows.append(mc4)
            print(f"  C4 Dual-Passive : RSS={mc4['peak_rss_mib']:.1f} MiB | DevKV={mc4['resident_dev_kv_mib']:.1f} MiB | TPS={mc4['decode_tps']:.2f} | KV_wait={mc4['kv_wait_us_per_layer']:.1f}us")

            # C5: Ours Dual-SSD Full Pipeline (双流落盘 + 同源 Commit-2 + EDF 256K + 全局池 + 热专家常驻)
            _, mc5 = run_completion_case(
                args.completion_bin,
                model_path,
                p_file,
                out_dir,
                f"C5_Ours_DualSSD_c{ctx}",
                ctx_size=ctx,
                n_predict=args.n_predict,
                ngl=args.ngl,
                ctk=args.ctk,
                ctv=args.ctv,
                extra_cli=base_moe_ssd_cli(True),
                extra_env=base_dual_env(kv_ssd=True, kv_span=2, edf=True, slice_kb=256),
                ssd_dir=ssd_dir,
                ubatch_size=args.ubatch,
            )
            mc5["suite"] = "Controls"
            all_rows.append(mc5)
            print(f"  C5 Ours-DualSSD : RSS={mc5['peak_rss_mib']:.1f} MiB | DevKV={mc5['resident_dev_kv_mib']:.1f} MiB | TPS={mc5['decode_tps']:.2f} | KV_wait={mc5['kv_wait_us_per_layer']:.1f}us")

    # -------------------------------------------------------------------------
    # ColdWarm: 双流多上下文 TTFT 与冷热三态 (cold / warm_slot / warm_os) 对照实验
    # -------------------------------------------------------------------------
    if "cold_warm" in suites:
        preset_map = {
            "1k": (1536, 1024, "1k"),
            "2k": (2560, 2048, "2k"),
            "8k": (8704, 8192, "8k"),
            "32k": (33280, 32768, "32k"),
            "50k": (51712, 51200, "50k"),
            "100k": (102912, 102400, "100k"),
            "200k": (205312, 204800, "200k"),
        }
        thermal_list = [t.strip().lower() for t in args.thermal_modes.split(",") if t.strip()]
        prompt_dir_path = Path(args.prompt_dir).resolve() if args.prompt_dir else None
        model_size_gb = Path(model_path).stat().st_size / (1024.0 ** 3)

        for raw_c in [x.strip().lower() for x in args.contexts.split(",") if x.strip()]:
            if raw_c in preset_map:
                n_ctx_cw, p_tok_cw, ctag = preset_map[raw_c]
            else:
                val_c = int(raw_c)
                ctag = f"{val_c // 1024}k" if val_c >= 1024 and val_c % 1024 == 0 else str(val_c)
                p_tok_cw = min(args.max_prompt_tokens, max(512, val_c - args.n_predict - 256))
                n_ctx_cw = max(val_c, p_tok_cw + args.n_predict + 256)

            if prompt_dir_path and (prompt_dir_path / f"prompt_{ctag}.txt").is_file():
                cw_pfile = prompt_dir_path / f"prompt_{ctag}.txt"
            else:
                cw_pfile = out_dir / f"prompt_cw_{ctag}_{p_tok_cw}.txt"
                if not cw_pfile.is_file():
                    cw_pfile.write_text(build_filler_prompt(p_tok_cw), encoding="utf-8")

            yarn_cli: List[str] = []
            if args.orig_ctx > 0 and n_ctx_cw > args.orig_ctx:
                r_scale = round(max(1.5, float(n_ctx_cw) / float(args.orig_ctx) + 0.35), 2)
                if ctag == "8k" and args.orig_ctx == 4096:
                    r_scale = 2.5
                elif ctag == "50k" and args.orig_ctx == 4096:
                    r_scale = 13.0
                yarn_cli = ["--rope-scaling", "yarn", "--yarn-orig-ctx", str(args.orig_ctx), "--rope-scale", str(r_scale)]

            print(f"\n>>> [ColdWarm & TTFT @ {ctag} (n_ctx={n_ctx_cw}, prompt_file={cw_pfile.name})] <<<")
            # 为 warm_prefix 切出 BPE 零跨词边界的长文档前缀（保留末尾 ~128 tokens 作为新到达的用户提问）
            full_cw_text = cw_pfile.read_text(encoding="utf-8")
            cut_idx = len(full_cw_text)
            ws_matches = list(re.finditer(r" (?=[A-Za-z0-9\[])", full_cw_text))
            if len(ws_matches) > 100:
                cut_idx = ws_matches[-95].start()
            prefix_pfile = out_dir / f"_prefix_{ctag}.txt"
            prefix_pfile.write_text(full_cw_text[:cut_idx], encoding="utf-8")

            for tstate in thermal_list:
                if tstate not in ("cold", "warm_slot", "warm_os", "warm_prefix"):
                    continue
                is_os_warm = (tstate == "warm_os")
                is_prefix_warm = (tstate == "warm_prefix")
                is_cold = (tstate == "cold")
                # warm_os 保持 --no-mmap 零 VMA，仅放开 F_NOCACHE 让 preadv 走热态页缓存，消除 macOS Metal mmap 页表软缺页开销
                io_flag_cli = ["--no-mmap", "--no-direct-io"] if is_os_warm else ["--direct-io"]
                nocache_val = "0" if is_os_warm else "1"
                moe_seed_val = "0" if is_cold else "24"
                kv_seed_val = 0 if is_cold else 128
                repack_cli = ["--no-repack"] if args.ngl <= 0 else []

                policy_specs: List[Tuple[str, str, List[str], Dict[str, str]]] = []
                # 1. C1_FullRAM (全权重 + 全量 KV 驻留内存；无流式槽位，跳过 warm_slot)
                est_c1_gb = model_size_gb + (n_ctx_cw * 0.00013)
                if est_c1_gb <= args.ram_cap_gb and tstate != "warm_slot":
                    policy_specs.append((
                        "C1_FullRAM",
                        base_model_path,
                        [*yarn_cli, *io_flag_cli, *repack_cli],
                        {"LLAMA_KV_SSD": "0", "LLAMA_MOE_F_NOCACHE": nocache_val},
                    ))
                # 2. C3_MoESSD_FullKVRAM (单流旧方案：仅专家落盘 Commit-2，全量 KV 驻留内存)
                est_c3_gb = 2.0 + (n_ctx_cw * 0.00013)
                if est_c3_gb <= args.ram_cap_gb:
                    env_c3 = base_dual_env(kv_ssd=False, pin_hot=(0 if is_cold else args.moe_pin_hot))
                    env_c3["LLAMA_MOE_F_NOCACHE"] = nocache_val
                    env_c3["LLAMA_MOE_PREFILL_SEED"] = moe_seed_val
                    policy_specs.append((
                        "C3_MoESSD_FullKVRAM",
                        model_path,
                        [*yarn_cli, *io_flag_cli, "--moe-slot-bank", str(args.slot_bank), "--moe-predictor"],
                        env_c3,
                    ))
                # 3. C4_DualSSD_Passive (双流落盘被动基线：无跨层前瞻、无 EDF 切片)
                env_c4 = base_dual_env(
                    kv_ssd=True,
                    kv_span=0,
                    moe_win=args.moe_passive_window,
                    moe_la=0,
                    edf=False,
                    pin_hot=0,
                    prefill_seed=kv_seed_val,
                    force_cold_kv=is_cold,
                )
                env_c4["LLAMA_MOE_F_NOCACHE"] = nocache_val
                env_c4["LLAMA_MOE_PREFILL_SEED"] = moe_seed_val
                env_c4["LLAMA_KV_SSD_DIRECT_IO"] = nocache_val
                policy_specs.append((
                    "C4_DualSSD_Passive",
                    base_model_path,
                    [*yarn_cli, *io_flag_cli, "--moe-slot-bank", str(args.slot_bank)],
                    env_c4,
                ))
                # 4. C5_Ours_DualSSD (本文完整双流直通流水线：同源 Commit-2 + EDF 256K 切片 + 全局 LRU 池 + 热专家钉死)
                env_c5 = base_dual_env(
                    kv_ssd=True,
                    kv_span=2,
                    edf=True,
                    slice_kb=256,
                    pin_hot=args.moe_pin_hot,
                    prefill_seed=kv_seed_val,
                    force_cold_kv=is_cold,
                )
                env_c5["LLAMA_MOE_F_NOCACHE"] = nocache_val
                env_c5["LLAMA_MOE_PREFILL_SEED"] = moe_seed_val
                env_c5["LLAMA_KV_SSD_DIRECT_IO"] = nocache_val
                policy_specs.append((
                    "C5_Ours_DualSSD",
                    model_path,
                    [*yarn_cli, *io_flag_cli, "--moe-slot-bank", str(args.slot_bank), "--moe-predictor"],
                    env_c5,
                ))

                for pol_name, pol_model, pol_cli, pol_env in policy_specs:
                    cid = f"CW_{pol_name}_{ctag}_{tstate}"
                    run_cli = list(pol_cli)
                    run_env = dict(pol_env)
                    sess_file = ssd_dir / f"_sess_{cid}.bin"
                    arena_file = ssd_dir / f"_arena_{cid}.bin"

                    if is_os_warm:
                        # 先执行 1 次不计时同配置热身，使模型页与 OS 页面缓存进入真实热态
                        run_completion_case(
                            args.completion_bin,
                            pol_model,
                            cw_pfile,
                            out_dir,
                            f"_warmup_{cid}",
                            ctx_size=n_ctx_cw,
                            n_predict=16,
                            ngl=args.ngl,
                            ctk=args.ctk,
                            ctv=args.ctv,
                            extra_cli=run_cli,
                            extra_env=run_env,
                            ssd_dir=ssd_dir,
                            ubatch_size=args.ubatch,
                        )
                        for wf in (out_dir / f"_warmup_{cid}.log", out_dir / f"_warmup_{cid}_kv_prof.json"):
                            if wf.is_file():
                                wf.unlink()
                    elif is_prefix_warm:
                        # 先将长文档前缀落入持久化 SSD kv_arena.bin + O(1) 紧凑会话快照，随后用 --direct-io 实测新提问 TTFT
                        seed_env = dict(run_env)
                        if seed_env.get("LLAMA_KV_SSD", "0") == "1":
                            seed_env["LLAMA_KV_SSD_FILE"] = str(arena_file)
                            seed_env["LLAMA_KV_SSD_KEEP_ARENA"] = "1"
                            seed_env["LLAMA_KV_SSD_TRUNCATE_ARENA"] = "1"
                        run_completion_case(
                            args.completion_bin,
                            pol_model,
                            prefix_pfile,
                            out_dir,
                            f"_prefix_seed_{cid}",
                            ctx_size=n_ctx_cw,
                            n_predict=1,
                            ngl=args.ngl,
                            ctk=args.ctk,
                            ctv=args.ctv,
                            extra_cli=[*run_cli, "--prompt-cache", str(sess_file), "--prompt-cache-all"],
                            extra_env=seed_env,
                            ssd_dir=ssd_dir,
                            ubatch_size=args.ubatch,
                        )
                        for wf in (out_dir / f"_prefix_seed_{cid}.log", out_dir / f"_prefix_seed_{cid}_kv_prof.json"):
                            if wf.is_file():
                                wf.unlink()
                        run_cli = [*run_cli, "--prompt-cache", str(sess_file), "--prompt-cache-ro"]
                        if run_env.get("LLAMA_KV_SSD", "0") == "1":
                            run_env["LLAMA_KV_SSD_FILE"] = str(arena_file)
                            run_env["LLAMA_KV_SSD_KEEP_ARENA"] = "1"
                            run_env["LLAMA_KV_SSD_TRUNCATE_ARENA"] = "0"

                    try:
                        _, mcw = run_completion_case(
                            args.completion_bin,
                            pol_model,
                            cw_pfile,
                            out_dir,
                            cid,
                            ctx_size=n_ctx_cw,
                            n_predict=args.n_predict,
                            ngl=args.ngl,
                            ctk=args.ctk,
                            ctv=args.ctv,
                            extra_cli=run_cli,
                            extra_env=run_env,
                            ssd_dir=ssd_dir,
                            ubatch_size=args.ubatch,
                        )
                    finally:
                        for tf in (sess_file, arena_file):
                            if tf.is_file():
                                tf.unlink()
                    mcw["suite"] = "ColdWarm"
                    mcw["ctx_tag"] = ctag
                    mcw["thermal_state"] = tstate
                    mcw["policy"] = pol_name
                    all_rows.append(mcw)
                    print(
                        f"  [{ctag} | {tstate:9s}] {pol_name:19s}: "
                        f"TTFT={mcw['prompt_eval_ms']:8.1f}ms ({mcw['prompt_tps']:6.1f} tok/s) | "
                        f"Decode={mcw['decode_tps']:6.2f} tok/s (TPOT={mcw['tpot_ms']:5.1f}ms) | "
                        f"DevKV={mcw['resident_dev_kv_mib']:6.1f}MiB | RSS={mcw['peak_rss_mib']:6.1f}MiB | "
                        f"KV_wait={mcw['kv_wait_us_per_layer']:6.1f}us | MoE_waitA={mcw['moe_wait_a_us']:6.1f}us"
                    )

    # 共享机制消融 Prompt（确保足够多历史封口块落入 kv_arena.bin 并触发稀疏 Top-K 切换）
    ab_prompt_file = out_dir / f"prompt_ablation_{args.ablation_prompt_tokens}.txt"
    if suites & {"a1", "a2", "a4", "a5", "a6"}:
        ab_prompt_file.write_text(build_filler_prompt(args.ablation_prompt_tokens), encoding="utf-8")

    # -------------------------------------------------------------------------
    # A1: EDF 256 KiB 切片优先级仲裁 vs 无仲裁大块 FIFO（双流冷盘并发争用）
    # -------------------------------------------------------------------------
    if "a1" in suites:
        print("\n>>> [A1] 运行 EDF 256 KiB 切片抢占仲裁消融（双流冷盘并发争用）...")
        for label, edf_on, sl_kb in [
            ("A1_FIFO_Monolithic_NoEDF", False, 0),
            ("A1_EDF_Slice256K", True, 256),
            ("A1_EDF_Slice64K", True, 64),
        ]:
            _, m = run_completion_case(
                args.completion_bin,
                model_path,
                ab_prompt_file,
                out_dir,
                label,
                ctx_size=args.ablation_ctx,
                n_predict=args.n_predict,
                ngl=args.ngl,
                ctk=args.ctk,
                ctv=args.ctv,
                extra_cli=base_moe_ssd_cli(True),
                extra_env=base_dual_env(
                    kv_ssd=True,
                    kv_span=2,
                    moe_win=10,  # 收紧 MoE 窗口迫使 P1 持续发生专家 SSD 读取，制造真实 P0/P1 总线争用
                    edf=edf_on,
                    slice_kb=sl_kb,
                    topk_blk=16,
                    pool_mb=8,
                    prefill_seed=0,
                    force_cold_kv=True,
                ),
                ssd_dir=ssd_dir,
                ubatch_size=args.ubatch,
            )
            m["suite"] = "A1_EDF_Arbiter"
            all_rows.append(m)
            print(
                f"  {label:26s}: TPS={m['decode_tps']:.2f} | KV_wait={m['kv_wait_us_per_layer']:.1f}us "
                f"| MoE_waitA={m['moe_wait_a_us']:.1f}us | HoL_preempts={m['hol_preempts']} | P1_slices={m['p1_slices']}"
            )

    # -------------------------------------------------------------------------
    # A2: 同源跨层前瞻时序消融 (Span-0 Sync vs Span-1 vs Commit-2)
    # -------------------------------------------------------------------------
    if "a2" in suites:
        print("\n>>> [A2] 运行同源跨层前瞻步长消融 (Span-0 vs Span-1 vs Commit-2) ...")
        for label, kv_sp, moe_la, use_pred in [
            ("A2_Span0_SyncOnDemand", 0, 0, False),
            ("A2_Span1_Lookahead1", 1, args.moe_lookahead, False),
            ("A2_Commit2_DualPipeline", 2, args.moe_lookahead, True),
        ]:
            _, m = run_completion_case(
                args.completion_bin,
                model_path if use_pred else base_model_path,
                ab_prompt_file,
                out_dir,
                label,
                ctx_size=args.ablation_ctx,
                n_predict=args.n_predict,
                ngl=args.ngl,
                ctk=args.ctk,
                ctv=args.ctv,
                extra_cli=base_moe_ssd_cli(use_pred),
                extra_env=base_dual_env(
                    kv_ssd=True,
                    kv_span=kv_sp,
                    moe_win=12,
                    moe_la=moe_la,
                    topk_blk=16,
                    pool_mb=8,
                    prefill_seed=0,
                    force_cold_kv=True,
                ),
                ssd_dir=ssd_dir,
                ubatch_size=args.ubatch,
            )
            m["suite"] = "A2_Lookahead_Span"
            all_rows.append(m)
            print(
                f"  {label:26s}: TPS={m['decode_tps']:.2f} | KV_wait={m['kv_wait_us_per_layer']:.1f}us "
                f"(join={m['kv_inflight_joins']}, sync_miss={m['kv_sync_misses']}) | MoE_waitA={m['moe_wait_a_us']:.1f}us"
            )

    # -------------------------------------------------------------------------
    # A3: 4:1 Softmax-Pool vs Avg-Pool vs Recency-Only 多深度大海捞针 (Passkey NIAH)
    # -------------------------------------------------------------------------
    if "a3" in suites:
        depths = [float(x.strip()) for x in args.niah_depths.split(",") if x.strip()]
        print(
            f"\n>>> [A3] 运行多深度 Passkey 大海捞针检索消融 "
            f"(tokens~{args.niah_tokens}, topk_blocks={args.niah_topk_blocks} -> {args.niah_topk_blocks*16} active hist tok, depths={depths}) ..."
        )
        for mode_idx, idx_mode in enumerate(["recency_only", "avg_pool", "softmax_pool"]):
            hits = 0
            for d_i, depth in enumerate(depths):
                passkey = f"{739410 + d_i * 17}"
                p_niah = out_dir / f"prompt_niah_d{int(round(depth*100))}.txt"
                p_niah.write_text(build_niah_prompt(args.niah_tokens, depth, passkey), encoding="utf-8")
                case_name = f"A3_NIAH_{idx_mode}_d{int(round(depth*100))}"
                gen_txt, m = run_completion_case(
                    args.completion_bin,
                    model_path,
                    p_niah,
                    out_dir,
                    case_name,
                    ctx_size=args.niah_ctx,
                    n_predict=16,
                    ngl=args.ngl,
                    ctk=args.ctk,
                    ctv=args.ctv,
                    extra_cli=base_moe_ssd_cli(True),
                    extra_env=base_dual_env(
                        kv_ssd=True,
                        kv_span=2,
                        idx_mode=idx_mode,
                        topk_blk=args.niah_topk_blocks,
                        prefill_seed=0,
                    ),
                    ssd_dir=ssd_dir,
                    ubatch_size=min(args.ubatch, 128),
                )
                hit = passkey in gen_txt
                hits += int(hit)
                niah_rows.append(
                    {
                        "index_mode": idx_mode,
                        "depth": depth,
                        "passkey": passkey,
                        "generated": gen_txt[:80],
                        "hit": hit,
                        "topk_blocks": args.niah_topk_blocks,
                        "prompt_tokens": m["prompt_tokens"],
                    }
                )
            print(
                f"  A3 [{idx_mode:13s}]: 命中 {hits}/{len(depths)} ({100.0*hits/max(1,len(depths)):.1f}%) "
                f"| 明细: " + ", ".join(
                    f"{int(round(r['depth']*100))}%={'OK' if r['hit'] else 'MISS'}({r['generated'][:14].strip()})"
                    for r in niah_rows if r["index_mode"] == idx_mode
                )
            )

    # -------------------------------------------------------------------------
    # A4: 跨层单一全局精确 LRU 池 + Prefill 尾部热启动 vs 按层静态均分池
    # -------------------------------------------------------------------------
    if "a4" in suites:
        print(f"\n>>> [A4] 运行跨层全局精确 LRU 热页池与尾部预热消融 (pool={args.a4_pool_mb} MiB) ...")
        for label, pol, seed_w in [
            ("A4_PerLayerStatic_NoSeed", "per_layer", 0),
            ("A4_GlobalLRU_NoSeed", "global", 0),
            ("A4_GlobalLRU_TailSeed128", "global", 128),
        ]:
            _, m = run_completion_case(
                args.completion_bin,
                model_path,
                ab_prompt_file,
                out_dir,
                label,
                ctx_size=args.ablation_ctx,
                n_predict=args.n_predict,
                ngl=args.ngl,
                ctk=args.ctk,
                ctv=args.ctv,
                extra_cli=base_moe_ssd_cli(True),
                extra_env=base_dual_env(
                    kv_ssd=True,
                    kv_span=2,
                    pool_pol=pol,
                    pool_mb=args.a4_pool_mb,
                    topk_blk=16,
                    prefill_seed=seed_w,
                    force_cold_kv=True,
                ),
                ssd_dir=ssd_dir,
                ubatch_size=args.ubatch,
            )
            m["suite"] = "A4_Global_Pool"
            all_rows.append(m)
            print(
                f"  {label:26s}: TPS={m['decode_tps']:.2f} | pool_hits={m['kv_pool_hits']} "
                f"| p0_reads={m['kv_p0_reads']} ({m['kv_p0_read_mib']:.2f} MiB) | seeded={m['kv_seeded_blocks']}"
            )

    # -------------------------------------------------------------------------
    # A5: “小头常驻”高频热专家静态钉住数消融 (LLAMA_MOE_PIN_HOT = 0 / 4 / 8)
    # -------------------------------------------------------------------------
    if "a5" in suites:
        print("\n>>> [A5] 运行高频热专家静态常驻钉住消融 (PIN_HOT = 0 / 4 / 8) ...")
        for pin_n in (0, 4, 8):
            label = f"A5_PinHot_{pin_n}"
            _, m = run_completion_case(
                args.completion_bin,
                model_path,
                ab_prompt_file,
                out_dir,
                label,
                ctx_size=args.ablation_ctx,
                n_predict=64,
                ngl=args.ngl,
                ctk=args.ctk,
                ctv=args.ctv,
                extra_cli=base_moe_ssd_cli(True),
                extra_env=base_dual_env(
                    kv_ssd=True,
                    kv_span=2,
                    moe_win=args.moe_window,
                    pin_hot=pin_n,
                    topk_blk=16,
                ),
                ssd_dir=ssd_dir,
                ubatch_size=args.ubatch,
            )
            m["suite"] = "A5_Hot_Expert_Pin"
            all_rows.append(m)
            print(
                f"  {label:26s}: TPS={m['decode_tps']:.2f} | MoE_hits={m['moe_ready_hits']} "
                f"| MoE_joins={m['moe_inflight_joins']} | MoE_read={m['moe_read_mib']:.1f} MiB"
            )

    # -------------------------------------------------------------------------
    # A6: 满块封口 16x 聚合顺序写 (P2 Coalesced) vs 逐 Token 同步写盘
    # -------------------------------------------------------------------------
    if "a6" in suites:
        print("\n>>> [A6] 运行满块封口 16x 聚合顺序写 vs 逐 Token 同步写盘消融 ...")
        for label, wmode in [
            ("A6_PerToken_Uncoalesced", "per_token"),
            ("A6_P2_Block16_Coalesced", "coalesced"),
        ]:
            _, m = run_completion_case(
                args.completion_bin,
                model_path,
                ab_prompt_file,
                out_dir,
                label,
                ctx_size=args.ablation_ctx,
                n_predict=64,
                ngl=args.ngl,
                ctk=args.ctk,
                ctv=args.ctv,
                extra_cli=base_moe_ssd_cli(True),
                extra_env=base_dual_env(
                    kv_ssd=True,
                    kv_span=2,
                    write_mode=wmode,
                    topk_blk=16,
                ),
                ssd_dir=ssd_dir,
                ubatch_size=args.ubatch,
            )
            m["suite"] = "A6_Write_Coalescing"
            all_rows.append(m)
            print(
                f"  {label:26s}: TPS={m['decode_tps']:.2f} | p2_writes={m['kv_p2_writes']} "
                f"({m['kv_p2_write_mib']:.2f} MiB) | kv_pwrite={m['kv_pwrite_ms_per_tok']:.3f} ms/tok"
            )

    write_summary_files(out_dir, all_rows, equiv_res, niah_rows)
    print(f"\n=== 全部实验完成！汇总报告已写入: {out_dir / 'summary.md'} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
