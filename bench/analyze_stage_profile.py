#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP4 / T3 & T4 微秒级流水线时序探针分析与偏斜层窗口配额自动校准器 (`bench/analyze_stage_profile.py`)。

输入：`LLAMA_MOE_PROFILE_CSV` 导出的逐层微秒明细 CSV（支持同时传入多组实验对比），自动产出：
1. T3.1 Decode 前 30 步命中率爬坡曲线（Step 1 冷启动、Steps 1-5、Steps 1-20、Steps 21+ 稳态命中率与暴露停顿对比）；
2. T4.1 单步四段堆叠时间拆解（Model Compute / Selection & Sync Plan / Exposed Wave-A+B Read Stall / Stall %）；
3. T4.2 逐层暴露等待 P50/P90/P99 分布与最差 5 个木桶瓶颈层定位；
4. T3.3 固定总槽位预算（`--budget-per-layer C`）下的偏斜感知非均匀层配额生成器，直接输出
   `LLAMA_MOE_LAYER_WINDOWS="0:32,1:32,..."` 供下一轮实验一键注入。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def analyze_single_csv(csv_path: Path, base_c: int = 24, min_c: int = 12, max_c: int = 48) -> Dict[str, object]:
    by_step: Dict[int, List[dict]] = defaultdict(list)
    by_layer: Dict[int, List[dict]] = defaultdict(list)

    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            rec = {
                "step": int(row["step"]),
                "layer": int(row["layer"]),
                "compute_pre_us": float(row["compute_pre_us"]),
                "plan_us": float(row["plan_us"]),
                "wait_a_us": float(row["wait_a_us"]),
                "wave_a_us": float(row["wave_a_us"]),
                "wait_b_us": float(row["wait_b_us"]),
                "ready_hits": int(row["ready_hits"]),
                "inflight_joins": int(row["inflight_joins"]),
                "sync_misses": int(row["sync_misses"]),
                "q_depth": int(row["q_depth"]),
                "majflt_decode": int(row["majflt_decode"]),
            }
            by_step[rec["step"]].append(rec)
            by_layer[rec["layer"]].append(rec)

    if not by_step:
        raise RuntimeError(f"CSV 文件为空: {csv_path}")

    steps_sorted = sorted(by_step.keys())

    # 1. T3.1 Decode 命中率爬坡分段统计
    def _window_stats(step_ids: List[int]) -> Dict[str, float]:
        if not step_ids:
            return {"hit_pct": 0.0, "eff_hit_pct": 0.0, "stall_ms_per_tok": 0.0, "step_ms_per_tok": 0.0}
        hits = joins = misses = 0
        stall_us = total_us = 0.0
        for s in step_ids:
            for r in by_step[s]:
                hits += r["ready_hits"]
                joins += r["inflight_joins"]
                misses += r["sync_misses"]
                st = r["wait_a_us"] + r["wait_b_us"]
                stall_us += st
                total_us += r["compute_pre_us"] + r["plan_us"] + st + r["wave_a_us"]
        tot_req = max(1, hits + joins + misses)
        n_s = float(len(step_ids))
        return {
            "hit_pct": round(hits / tot_req * 100.0, 2),
            "eff_hit_pct": round((hits + joins) / tot_req * 100.0, 2),
            "stall_ms_per_tok": round((stall_us / 1e3) / n_s, 3),
            "step_ms_per_tok": round((total_us / 1e3) / n_s, 3),
        }

    ramp = {
        "step_1": _window_stats(steps_sorted[:1]),
        "steps_1_5": _window_stats([s for s in steps_sorted if s <= 5]),
        "steps_1_20": _window_stats([s for s in steps_sorted if s <= 20]),
        "steady_21_plus": _window_stats([s for s in steps_sorted if s > 20] or steps_sorted[-max(1, len(steps_sorted)//2):]),
    }

    # 2. T4.1 单步四段堆叠时间分解（稳态或全局均摊）
    n_steps = float(len(steps_sorted))
    sum_compute = sum_plan = sum_stall = 0.0
    max_majflt = 0
    for s in steps_sorted:
        for r in by_step[s]:
            sum_compute += r["compute_pre_us"] + r["wave_a_us"]
            sum_plan += r["plan_us"]
            sum_stall += r["wait_a_us"] + r["wait_b_us"]
            max_majflt = max(max_majflt, r["majflt_decode"])

    compute_ms = (sum_compute / 1e3) / n_steps
    plan_ms = (sum_plan / 1e3) / n_steps
    stall_ms = (sum_stall / 1e3) / n_steps
    measured_total_ms = max(1e-6, compute_ms + plan_ms + stall_ms)

    breakdown = {
        "n_steps": int(n_steps),
        "model_compute_ms": round(compute_ms, 3),
        "selection_plan_ms": round(plan_ms, 3),
        "exposed_read_stall_ms": round(stall_ms, 3),
        "read_stall_pct": round(stall_ms / measured_total_ms * 100.0, 2),
        "plan_bubble_pct": round(plan_ms / measured_total_ms * 100.0, 2),
        "majflt_decode_max": max_majflt,
    }

    # 3. T4.2 逐层暴露等待 P50/P90/P99 与未命中分布
    layer_summary: Dict[int, Dict[str, float]] = {}
    layer_miss_weights: Dict[int, float] = {}
    for il in sorted(by_layer.keys()):
        recs = by_layer[il]
        stalls = sorted(r["wait_a_us"] + r["wait_b_us"] for r in recs)
        computes = sorted(r["compute_pre_us"] + r["wave_a_us"] for r in recs)
        avg_miss = sum(r["sync_misses"] for r in recs) / float(len(recs))
        avg_join = sum(r["inflight_joins"] for r in recs) / float(len(recs))
        avg_stall = sum(stalls) / float(len(stalls))
        layer_summary[il] = {
            "avg_sync_miss": round(avg_miss, 3),
            "avg_inflight_join": round(avg_join, 3),
            "avg_stall_us": round(avg_stall, 2),
            "p50_stall_us": round(percentile(stalls, 0.50), 2),
            "p90_stall_us": round(percentile(stalls, 0.90), 2),
            "p99_stall_us": round(percentile(stalls, 0.99), 2),
            "p50_compute_us": round(percentile(computes, 0.50), 2),
        }
        # 配额权重同时兼顾同步未命中数与暴露停顿时长（无前瞻前驱的首两层天然获得更高倾斜权重）
        layer_miss_weights[il] = max(0.05, avg_miss + 0.5 * avg_join + (avg_stall / 500.0))

    worst_stall_layers = sorted(
        layer_summary.items(), key=lambda kv: kv[1]["avg_stall_us"], reverse=True
    )[:5]

    # 4. T3.3 固定总槽位预算 sum(W_l) = L * base_c 下的整数配额优化分配（最大余数法）
    layers_sorted = sorted(by_layer.keys())
    n_moe_layers = len(layers_sorted)
    total_budget = n_moe_layers * base_c
    w_sum = sum(layer_miss_weights.values())
    quotas: Dict[int, int] = {}
    remainders: List[Tuple[float, int]] = []
    used_budget = 0
    for il in layers_sorted:
        ideal = min_c + (total_budget - n_moe_layers * min_c) * (layer_miss_weights[il] / max(w_sum, 1e-9))
        clipped = max(min_c, min(max_c, int(math.floor(ideal))))
        quotas[il] = clipped
        used_budget += clipped
        remainders.append((ideal - clipped, il))

    remainders.sort(reverse=True)
    diff = total_budget - used_budget
    cursor = 0
    while diff > 0 and cursor < len(remainders) * 4:
        _, il = remainders[cursor % len(remainders)]
        if quotas[il] < max_c:
            quotas[il] += 1
            diff -= 1
        cursor += 1
    while diff < 0 and cursor < len(remainders) * 8:
        _, il = remainders[-(1 + (cursor % len(remainders)))]
        if quotas[il] > min_c:
            quotas[il] -= 1
            diff += 1
        cursor += 1

    # 生成与 C++ `LLAMA_MOE_LAYER_WINDOWS` 兼容的 moe_index:slots 字符串（仅输出偏离 base_c 的层）
    window_spec_parts = []
    for moe_idx, il in enumerate(layers_sorted):
        if quotas[il] != base_c:
            window_spec_parts.append(f"{moe_idx}:{quotas[il]}")

    return {
        "name": csv_path.stem.replace("_stages", ""),
        "breakdown": breakdown,
        "ramp": ramp,
        "worst5_stall_layers": [(il, info["avg_stall_us"], info["avg_sync_miss"]) for il, info in worst_stall_layers],
        "recommended_layer_windows": ",".join(window_spec_parts),
        "recommended_budget_total": sum(quotas.values()),
        "per_layer": {str(k): v for k, v in layer_summary.items()},
    }


def render_markdown(reports: List[Dict[str, object]]) -> str:
    lines: List[str] = []
    lines.append("## WP4 微秒级流水线四段时序拆解与命中率爬坡报告\n")
    headers = [
        "配置名",
        "步数",
        "Model Compute (ms)",
        "Plan Bubble (ms)",
        "Exposed Read Stall (ms)",
        "Read Stall %",
        "Step-1 命中率",
        "Steps 1-20 命中率",
        "稳态(21+)有效命中率",
        "majflt",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for rep in reports:
        b = rep["breakdown"]  # type: ignore[assignment]
        rmp = rep["ramp"]     # type: ignore[assignment]
        lines.append(
            f"| {rep['name']} | {b['n_steps']} | {b['model_compute_ms']:.3f} | "
            f"{b['selection_plan_ms']:.3f} | {b['exposed_read_stall_ms']:.3f} | "
            f"{b['read_stall_pct']:.2f}% | {rmp['step_1']['eff_hit_pct']:.1f}% | "
            f"{rmp['steps_1_20']['eff_hit_pct']:.1f}% | {rmp['steady_21_plus']['eff_hit_pct']:.1f}% | "
            f"{b['majflt_decode_max']} |"
        )

    lines.append("\n## 最差停顿木桶层与非均匀窗口配额建议\n")
    for rep in reports:
        w5 = ", ".join(f"L{il}({us:.1f}us, miss={ms:.2f})" for il, us, ms in rep["worst5_stall_layers"])  # type: ignore[union-attr]
        lines.append(f"- **{rep['name']}**：最差 5 层 `{w5}`")
        if rep["recommended_layer_windows"]:
            lines.append(f"  - 等预算非均匀配额 (`sum={rep['recommended_budget_total']}`)：`LLAMA_MOE_LAYER_WINDOWS=\"{rep['recommended_layer_windows']}\"`")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="分析 LLAMA_MOE_PROFILE_CSV 输出 T3/T4 报表与非均匀层配额")
    ap.add_argument("csv_files", nargs="+", help="一个或多个 *_stages.csv 文件或所在目录")
    ap.add_argument("--base-c", type=int, default=24, help="平均每层基础缓存槽位数")
    ap.add_argument("--min-c", type=int, default=12, help="单层最小槽位下界")
    ap.add_argument("--max-c", type=int, default=48, help="单层最大槽位上界")
    ap.add_argument("--md", default="", help="可选：保存 Markdown 报告路径")
    ap.add_argument("--json", default="", help="可选：保存详细 JSON 结果路径")
    args = ap.parse_args()

    paths: List[Path] = []
    for item in args.csv_files:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(p.glob("*_stages.csv")))
        elif p.exists():
            paths.append(p)
    if not paths:
        raise SystemExit("未找到任何 *_stages.csv 文件")

    reports = [
        analyze_single_csv(p, base_c=args.base_c, min_c=args.min_c, max_c=args.max_c)
        for p in paths
    ]
    md = render_markdown(reports)
    print(md)
    if args.md:
        Path(args.md).write_text(md, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
