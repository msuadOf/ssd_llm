#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP3 离线 Teacher Top-128 稀疏输出分布缓存器 (`train/cache_teacher_topk.py`)。

原理（对应 DESIGN.md 7.2）：
- Stage B 需要在全套前瞻头实际承诺接管路由（`Commit-S`）下做端到端输出分布自蒸馏；
- 若在 Stage B 同时驻留「原路由教师模型 + 承诺路由学生模型」，35B MoE 需双倍显存；
- 本脚本预先用冻结原模型跑一遍校准 Token 块，仅落盘每个位置的 Top-K（默认 K=128）词表索引
  (`int32`) 与归一化对数概率 `log_softmax` (`float16`)，使 Stage B 单张 24GB~40GB GPU 即可运行，
  同时顺带记录冻结原模型在验证集上的精确基准 Perplexity (Teacher PPL)。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "train"))

from la_heads import freeze_backbone_parameters  # noqa: E402


@torch.no_grad()
def compute_teacher_ppl(model: nn.Module, val_ids: torch.Tensor, batch_size: int, device: torch.device) -> float:
    nll_sum = 0.0
    n_tok = 0
    for i in range(0, val_ids.size(0), batch_size):
        batch = val_ids[i : i + batch_size].long().to(device)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
        targets = batch[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
        nll_sum += float(loss.item())
        n_tok += int(targets.numel())
    return math.exp(min(50.0, nll_sum / max(1, n_tok)))


@torch.no_grad()
def build_teacher_topk_cache(
    model: nn.Module,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    out_dir: Path,
    top_k: int = 128,
    batch_size: int = 2,
    shard_seqs: int = 64,
) -> Dict[str, object]:
    freeze_backbone_parameters(model)
    device = next(model.parameters()).device
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    teacher_val_ppl = compute_teacher_ppl(model, val_ids, batch_size=batch_size, device=device)
    print(f"[Teacher Cache] 冻结原模型基准验证集 PPL = {teacher_val_ppl:.4f}")

    n_seqs, seq_len = int(train_ids.size(0)), int(train_ids.size(1))
    shard_files = []
    shard_idx = 0

    for s_lo in range(0, n_seqs, shard_seqs):
        s_hi = min(n_seqs, s_lo + shard_seqs)
        sub_ids = train_ids[s_lo:s_hi]
        ids_list = []
        lp_list = []

        for bi in range(0, sub_ids.size(0), batch_size):
            batch = sub_ids[bi : bi + batch_size].long().to(device)
            logits = model(input_ids=batch, use_cache=False).logits.float()  # [B, T, V]
            k_eff = min(top_k, logits.size(-1))
            log_probs = F.log_softmax(logits, dim=-1)
            topk_lp, topk_idx = torch.topk(log_probs, k=k_eff, dim=-1)
            ids_list.append(topk_idx.to(torch.int32).cpu())
            lp_list.append(topk_lp.to(torch.float16).cpu())

        shard_path = out_dir / f"teacher_topk_shard_{shard_idx:04d}.pt"
        torch.save(
            {
                "input_ids": sub_ids.to(torch.int32).cpu(),
                "topk_ids": torch.cat(ids_list, dim=0),
                "topk_logprobs": torch.cat(lp_list, dim=0),
            },
            shard_path,
        )
        shard_files.append(shard_path.name)
        shard_idx += 1
        print(f"  已缓存分片 #{shard_idx} ({s_hi}/{n_seqs} seqs) -> {shard_path.name}")

    manifest: Dict[str, object] = {
        "top_k": top_k,
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "teacher_val_ppl": teacher_val_ppl,
        "shards": shard_files,
        "val_ids": val_ids.to(torch.int32).cpu(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    torch.save(manifest, out_dir / "manifest.pt")
    print(f"[Teacher Cache 完成] {len(shard_files)} 个分片已写入 {out_dir}/manifest.pt")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="离线缓存冻结教师模型的 Top-128 稀疏输出分布")
    ap.add_argument("--model", required=True, help="冻结教师 HuggingFace 模型名或目录")
    ap.add_argument("--calib", required=True, help="extract_calib.py 生成的校准 .pt")
    ap.add_argument("--out-dir", required=True, help="稀疏 Teacher Top-K 缓存输出目录")
    ap.add_argument("--top-k", type=int, default=128, help="每位置保留的词表 Top-K 数（默认 128）")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--shard-seqs", type=int, default=64, help="每个分片文件包含的序列条数")
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        device_map=args.device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    calib = torch.load(args.calib, map_location="cpu", weights_only=False)
    build_teacher_topk_cache(
        model=model,
        train_ids=calib["train_ids"],
        val_ids=calib["val_ids"],
        out_dir=Path(args.out_dir).expanduser().resolve(),
        top_k=args.top_k,
        batch_size=args.batch_size,
        shard_seqs=args.shard_seqs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
