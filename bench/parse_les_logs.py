#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
解析 ssd_llm (llama-cli / llama-bench) 输出的 [les] 诊断日志、推理吞吐指标与路由轨迹 (LLAMA_MOE_SWEEP)，
自动汇总生成 Markdown 对比表与 CSV 数据文件，用于 Baseline 与后续双层提交式前瞻消融实验对比。

用法示例：
  python3 bench/parse_les_logs.py bench/results/colab_L4/*.log \
      --sweep bench/results/colab_L4/sweep_win24_la8.txt \
      --csv bench/results/colab_L4/summary.csv \
      --md  bench/results/colab_L4/summary.md
"""

from __future__ import annotations

import argparse
import csv
import glob
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class RunMetrics:
    name: str
    device: str = "-"
    direct_io: str = "off"
    transfer: str = "-"
    stage: str = "-"
    bank: int = 0
    window: int = 0
    prefetch_k: int = 0
    window_bind_failed: bool = False
    prefill_tps: Optional[float] = None
    decode_tps: Optional[float] = None
    tpot_ms: Optional[float] = None
    n_decode_tokens: Optional[int] = None
    miss: int = 0
    dec_hits: int = 0
    dec_misses: int = 0
    bytes_mib: float = 0.0
    pread_ms: float = 0.0
    h2d_ms: float = 0.0
    pfread: int = 0
    pfskip: int = 0
    pfhit: int = 0
    pfpub: int = 0
    peak_mem_mib: Optional[float] = None


RE_INIT = re.compile(
    r"\[les\]\s+init\b.*?\bbank=(\d+)\b"
    r"(?:.*?\btransfer=([A-Za-z0-9_-]+))?"
    r"(?:.*?\bstage=([A-Za-z0-9_-]+))?"
)
RE_DECODE_CACHE = re.compile(
    r"\[les\]\s+decode-cache:\s+on\s+cache=(\d+)\s*\+\s*prefetch=(\d+)"
)
RE_DECODE_BIND_FAIL = re.compile(r"\[les\]\s+decode-cache:\s+绑定失败")
RE_DECODE_STEP = re.compile(r"\[les\]\s+decode\s+#\d+\b.*?\bmiss=(\d+)\s+hit=(\d+)")
RE_ODIRECT_ON = re.compile(r"\[les\]\s+O_DIRECT\s+已启用")
RE_NOCACHE_ON = re.compile(r"\[les\]\s+experts\s+读绕过\s+page\s+cache")
RE_ODIRECT_FALLBACK = re.compile(r"\[les\]\s+O_DIRECT.*回退")

RE_TOTAL = re.compile(
    r"\[les\]\s+total\[(?P<tag>[^\]]+)\]:\s+"
    r"miss=(?P<miss>\d+)\s+"
    r"bytes=(?P<bytes>[0-9.]+)\s*MiB\s+"
    r"pread=(?P<pread>[0-9.]+)ms"
    r"(?:\s+h2d=(?P<h2d>[0-9.]+)ms)?"
)

RE_PROMPT_EVAL = re.compile(
    r"prompt eval time\s*=\s*(?P<ms>[0-9.]+)\s*ms\s*/\s*(?P<toks>\d+)\s*tokens"
    r"\s*\(\s*(?P<ms_per_tok>[0-9.]+)\s*ms per token,\s*(?P<tps>[0-9.]+)\s*tokens per second\)"
)
RE_EVAL = re.compile(
    r"(?<!prompt )eval time\s*=\s*(?P<ms>[0-9.]+)\s*ms\s*/\s*(?P<toks>\d+)\s*runs"
    r"\s*\(\s*(?P<ms_per_tok>[0-9.]+)\s*ms per token,\s*(?P<tps>[0-9.]+)\s*tokens per second\)"
)

RE_KV_INT = {
    "pfread": re.compile(r"\bpfread=(\d+)"),
    "pfskip": re.compile(r"\bpfskip=(\d+)"),
    "pfhit": re.compile(r"\bpfhit=(\d+)"),
    "pfpub": re.compile(r"\bpfpub=(\d+)"),
}

RE_GPU_NAME = re.compile(
    r"(?:Device\s+0:\s*|GPU=\s*|GPU:\s*|ggml_metal_device_init:\s+GPU name:\s*)"
    r"(?P<gpu>[^\r\n,]+?)(?=\s+PEAK_VRAM_MIB=|\s*\(|$)"
)
RE_PEAK_VRAM = re.compile(r"PEAK_VRAM_MIB=(?P<mib>[0-9.]+)")
RE_MAC_FOOTPRINT = re.compile(r"(?P<bytes>\d+)\s+peak memory footprint")


def parse_log_file(path: Path) -> RunMetrics:
    m = RunMetrics(name=path.stem)
    text = path.read_text(encoding="utf-8", errors="replace")

    for line in text.splitlines():
        gpu_m = RE_GPU_NAME.search(line)
        if gpu_m and m.device == "-":
            m.device = gpu_m.group("gpu").strip()

        init_m = RE_INIT.search(line)
        if init_m:
            m.bank = int(init_m.group(1))
            if init_m.group(2):
                m.transfer = init_m.group(2)
            elif "preadv=on" in line:
                m.transfer = "preadv-zerocopy"
            if init_m.group(3):
                m.stage = init_m.group(3)

        dc_m = RE_DECODE_CACHE.search(line)
        if dc_m:
            m.window = int(dc_m.group(1))
            m.prefetch_k = int(dc_m.group(2))

        if RE_DECODE_BIND_FAIL.search(line):
            m.window_bind_failed = True

        ds_m = RE_DECODE_STEP.search(line)
        if ds_m:
            m.dec_misses += int(ds_m.group(1))
            m.dec_hits += int(ds_m.group(2))

        if RE_ODIRECT_ON.search(line):
            m.direct_io = "O_DIRECT"
        elif RE_NOCACHE_ON.search(line) and m.direct_io == "off":
            m.direct_io = "F_NOCACHE"
        elif RE_ODIRECT_FALLBACK.search(line):
            m.direct_io = "fallback-pagecache"

        tot_m = RE_TOTAL.search(line)
        if tot_m and tot_m.group("tag") == "final":
            m.miss = int(tot_m.group("miss"))
            m.bytes_mib = float(tot_m.group("bytes"))
            m.pread_ms = float(tot_m.group("pread"))
            if tot_m.group("h2d") is not None:
                m.h2d_ms = float(tot_m.group("h2d"))

        for key, pat in RE_KV_INT.items():
            for hit in pat.finditer(line):
                setattr(m, key, getattr(m, key) + int(hit.group(1)))

        pe_m = RE_PROMPT_EVAL.search(line)
        if pe_m:
            m.prefill_tps = float(pe_m.group("tps"))

        ev_m = RE_EVAL.search(line)
        if ev_m:
            m.decode_tps = float(ev_m.group("tps"))
            m.tpot_ms = float(ev_m.group("ms_per_tok"))
            m.n_decode_tokens = int(ev_m.group("toks"))

        pv_m = RE_PEAK_VRAM.search(line)
        if pv_m:
            m.peak_mem_mib = float(pv_m.group("mib"))

        mf_m = RE_MAC_FOOTPRINT.search(line)
        if mf_m:
            m.peak_mem_mib = int(mf_m.group("bytes")) / (1024.0 * 1024.0)

    if "--direct-io" in text or "LLAMA_MOE_F_NOCACHE=1" in text:
        if m.direct_io == "off":
            m.direct_io = "requested"

    return m


@dataclass
class SweepStats:
    total_records: int = 0
    top_k: int = 0
    per_layer_recall: Dict[int, List[float]] = field(default_factory=dict)
    per_layer_temporal_overlap: Dict[int, List[float]] = field(default_factory=dict)


RE_SWEEP_LINE = re.compile(r"^L(?P<layer>\d+)\s+E:(?P<real>[0-9,]*)\s+P:(?P<pred>[0-9,]*)")


def parse_sweep_file(path: Path) -> SweepStats:
    stats = SweepStats()
    prev_real_by_layer: Dict[int, set] = {}

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            m = RE_SWEEP_LINE.match(line)
            if not m:
                continue
            layer = int(m.group("layer"))
            real_list = [int(x) for x in m.group("real").split(",") if x]
            pred_list = [int(x) for x in m.group("pred").split(",") if x]
            if not real_list:
                continue

            k = len(real_list)
            stats.top_k = max(stats.top_k, k)
            real_set = set(real_list)
            stats.total_records += 1

            if pred_list:
                pred_topk = set(pred_list[:k])
                recall = len(real_set & pred_topk) / float(len(real_set))
                stats.per_layer_recall.setdefault(layer, []).append(recall)

            if layer in prev_real_by_layer:
                overlap = len(real_set & prev_real_by_layer[layer]) / float(len(real_set))
                stats.per_layer_temporal_overlap.setdefault(layer, []).append(overlap)
            prev_real_by_layer[layer] = real_set

    return stats


def fmt_opt(val: Optional[float], digits: int = 2) -> str:
    return f"{val:.{digits}f}" if val is not None else "-"


def build_markdown_report(runs: List[RunMetrics], sweep: Optional[SweepStats]) -> str:
    lines: List[str] = []
    lines.append("## SSD-LLM Baseline 推理与 I/O 拆解对比表\n")
    headers = [
        "配置名",
        "设备",
        "Direct I/O",
        "窗口 (c+K)",
        "Decode 命中率",
        "Prefill (tok/s)",
        "Decode (tok/s)",
        "TPOT (ms)",
        "总 Miss",
        "读盘 (MiB)",
        "pread (ms)",
        "h2d (ms)",
        "pfread/pfskip",
        "峰值显存/内存 (MiB)",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for r in runs:
        if r.bank == 0:
            win_str = "全驻留 (G0)"
        elif r.window_bind_failed:
            win_str = f"FALLBACK-SHARED(原{r.window}+{r.prefetch_k})"
        elif r.window > 0:
            win_str = f"{r.window}+{r.prefetch_k} (bank={r.bank})"
        else:
            win_str = f"shared(bank={r.bank})"

        dec_tot = r.dec_hits + r.dec_misses
        hit_str = f"{r.dec_hits / dec_tot * 100.0:.1f}%" if dec_tot > 0 else "-"
        row = [
            r.name,
            r.device,
            r.direct_io,
            win_str,
            hit_str,
            fmt_opt(r.prefill_tps, 1),
            fmt_opt(r.decode_tps, 2),
            fmt_opt(r.tpot_ms, 2),
            str(r.miss),
            f"{r.bytes_mib:.1f}",
            f"{r.pread_ms:.0f}",
            f"{r.h2d_ms:.0f}",
            f"{r.pfread}/{r.pfskip}",
            fmt_opt(r.peak_mem_mib, 0),
        ]
        lines.append("| " + " | ".join(row) + " |")

    if sweep and sweep.total_records > 0:
        lines.append("\n## 路由轨迹分析（`LLAMA_MOE_SWEEP`）\n")
        all_recalls = [v for vals in sweep.per_layer_recall.values() for v in vals]
        all_temporal = [v for vals in sweep.per_layer_temporal_overlap.values() for v in vals]
        mean_recall = (sum(all_recalls) / len(all_recalls) * 100.0) if all_recalls else 0.0
        mean_temp = (sum(all_temporal) / len(all_temporal) * 100.0) if all_temporal else 0.0
        lines.append(
            f"- 采样记录总数：`{sweep.total_records}`（Top-`{sweep.top_k}`）\n"
            f"- **未重训前瞻预测 Top-{sweep.top_k} 平均命中率（Recall@{sweep.top_k}）**：`{mean_recall:.2f}%`\n"
            f"- **相邻 Token 同层专家自然复用率**：`{mean_temp:.2f}%`\n"
        )
        if sweep.per_layer_recall:
            sorted_layers = sorted(
                sweep.per_layer_recall.items(),
                key=lambda kv: sum(kv[1]) / max(1, len(kv[1]))
            )
            worst = ", ".join(
                f"L{l}={sum(vs)/len(vs)*100:.1f}%" for l, vs in sorted_layers[:5]
            )
            best = ", ".join(
                f"L{l}={sum(vs)/len(vs)*100:.1f}%" for l, vs in sorted_layers[-5:]
            )
            lines.append(f"- 预测最难的 5 层：{worst}")
            lines.append(f"- 预测最准的 5 层：{best}")

    return "\n".join(lines) + "\n"


def write_csv(runs: List[RunMetrics], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "name", "device", "direct_io", "transfer", "stage",
        "bank", "window", "prefetch_k", "window_bind_failed",
        "dec_hits", "dec_misses", "prefill_tps", "decode_tps",
        "tpot_ms", "n_decode_tokens", "miss", "bytes_mib",
        "pread_ms", "h2d_ms", "pfread", "pfskip", "pfhit", "pfpub", "peak_mem_mib",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in runs:
            writer.writerow({k: getattr(r, k) for k in fieldnames})


def expand_log_inputs(inputs: List[str]) -> List[Path]:
    paths: List[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.log")))
        elif any(ch in item for ch in "*?[]"):
            paths.extend(Path(x) for x in sorted(glob.glob(item)))
        elif p.exists():
            paths.append(p)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="解析 ssd_llm [les] 日志与路由轨迹生成对比报表")
    parser.add_argument("logs", nargs="+", help="日志文件、通配符或包含 .log 的结果目录")
    parser.add_argument("--sweep", type=str, default="", help="可选：LLAMA_MOE_SWEEP 导出的路由轨迹文件")
    parser.add_argument("--csv", type=str, default="", help="可选：输出 CSV 汇总路径")
    parser.add_argument("--md", type=str, default="", help="可选：输出 Markdown 报表路径")
    args = parser.parse_args()

    log_paths = expand_log_inputs(args.logs)
    if not log_paths:
        print("错误：未找到匹配的 .log 日志文件。", file=sys.stderr)
        return 1

    runs = [parse_log_file(p) for p in log_paths]
    sweep_stats = None
    if args.sweep and Path(args.sweep).is_file():
        sweep_stats = parse_sweep_file(Path(args.sweep))

    report_md = build_markdown_report(runs, sweep_stats)
    print(report_md)

    if args.csv:
        csv_out = Path(args.csv)
        write_csv(runs, csv_out)
        print(f"[已导出 CSV] {csv_out}", file=sys.stderr)

    if args.md:
        md_out = Path(args.md)
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(report_md, encoding="utf-8")
        print(f"[已导出 Markdown] {md_out}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
