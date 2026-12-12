#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP3 校准语料抽取与定长序列打包工具 (`train/extract_calib.py`)。

功能：
- 从 HuggingFace Datasets（如 `Salesforce/wikitext`、`allenai/c4`）或本地 `.txt` / `.jsonl` 文件读取文本；
- 使用目标 MoE 模型原生 Tokenizer 编码并拼接为无填充的定长 `[N, seq_len]` `int32` 校准序列张量；
- 自动划分 `train` 与 `val`（用于评估 Stage A/B 的 Recall@k 与端到端 WikiText-2 ΔPPL）。

用法示例：
  # 从本地文本或 JSONL 打包 1024 条 1024-token 校准序列：
  python3 train/extract_calib.py \
      --model Qwen/Qwen3.5-35B-A3B \
      --local-file data/calib_mix.jsonl \
      --seq-len 1024 --max-seqs 1024 \
      --out checkpoints/calib_qwen35_1024.pt

  # 或直接拉取 WikiText-2 训练/验证集：
  python3 train/extract_calib.py \
      --model allenai/OLMoE-1B-7B-0924 \
      --dataset Salesforce/wikitext --dataset-config wikitext-2-raw-v1 \
      --seq-len 1024 --max-seqs 512 \
      --out checkpoints/calib_olmoe_wt2.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List

import torch


def iter_texts_from_local(path: Path, text_key: str = "text") -> Iterable[str]:
    if path.suffix.lower() in (".jsonl", ".json"):
        with path.open("r", encoding="utf-8", errors="replace") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    val = obj.get(text_key) or obj.get("content") or ""
                    if val:
                        yield str(val)
                elif isinstance(obj, str) and obj:
                    yield obj
    else:
        txt = path.read_text(encoding="utf-8", errors="replace")
        for chunk in txt.split("\n\n"):
            chunk = chunk.strip()
            if chunk:
                yield chunk


def pack_token_stream(
    texts: Iterable[str],
    encode_fn,
    eos_id: int,
    seq_len: int,
    max_seqs: int,
) -> torch.Tensor:
    buf: List[int] = []
    blocks: List[torch.Tensor] = []
    for doc in texts:
        ids = encode_fn(doc)
        if not ids:
            continue
        buf.extend(ids)
        if eos_id >= 0:
            buf.append(eos_id)
        while len(buf) >= seq_len and len(blocks) < max_seqs:
            blocks.append(torch.tensor(buf[:seq_len], dtype=torch.int32))
            buf = buf[seq_len:]
        if len(blocks) >= max_seqs:
            break
    if not blocks:
        raise RuntimeError("有效校准文本不足，未能拼出至少 1 条完整定长序列")
    return torch.stack(blocks, dim=0)


def main() -> int:
    ap = argparse.ArgumentParser(description="抽取并打包 MoE 前瞻路由自蒸馏校准 Token 块")
    ap.add_argument("--model", required=True, help="HuggingFace 模型名或本地 Tokenizer 目录")
    ap.add_argument("--local-file", default="", help="本地 .txt 或 .jsonl 语料路径（优先于 --dataset）")
    ap.add_argument("--val-local-file", default="", help="可选：独立本地验证集路径")
    ap.add_argument("--dataset", default="Salesforce/wikitext", help="HuggingFace 数据集名称")
    ap.add_argument("--dataset-config", default="wikitext-2-raw-v1", help="数据集子配置名")
    ap.add_argument("--text-key", default="text", help="文本字段名")
    ap.add_argument("--seq-len", type=int, default=1024, help="每条校准序列长度")
    ap.add_argument("--max-seqs", type=int, default=512, help="最大训练校准序列条数")
    ap.add_argument("--val-seqs", type=int, default=64, help="最大验证序列条数")
    ap.add_argument("--trust-remote-code", action="store_true", help="加载自定义 Tokenizer 代码")
    ap.add_argument("--out", required=True, help="输出 .pt 路径（含 train_ids 与 val_ids）")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else -1

    def _enc(s: str) -> List[int]:
        return tok.encode(s, add_special_tokens=False)

    if args.local_file:
        src_path = Path(args.local_file).expanduser().resolve()
        all_blocks = pack_token_stream(
            iter_texts_from_local(src_path, args.text_key),
            _enc, eos_id, args.seq_len, args.max_seqs + (0 if args.val_local_file else args.val_seqs),
        )
        if args.val_local_file:
            train_ids = all_blocks[: args.max_seqs]
            val_ids = pack_token_stream(
                iter_texts_from_local(Path(args.val_local_file).expanduser().resolve(), args.text_key),
                _enc, eos_id, args.seq_len, args.val_seqs,
            )
        else:
            n_val = min(args.val_seqs, max(1, all_blocks.size(0) // 10))
            val_ids = all_blocks[-n_val:]
            train_ids = all_blocks[:-n_val] if all_blocks.size(0) > n_val else all_blocks
    else:
        from datasets import load_dataset

        ds_train = load_dataset(args.dataset, args.dataset_config, split="train", streaming=True)
        train_ids = pack_token_stream(
            (str(row.get(args.text_key, "")) for row in ds_train if row.get(args.text_key)),
            _enc, eos_id, args.seq_len, args.max_seqs,
        )
        try:
            ds_val = load_dataset(args.dataset, args.dataset_config, split="validation", streaming=True)
        except Exception:
            ds_val = load_dataset(args.dataset, args.dataset_config, split="test", streaming=True)
        val_ids = pack_token_stream(
            (str(row.get(args.text_key, "")) for row in ds_val if row.get(args.text_key)),
            _enc, eos_id, args.seq_len, args.val_seqs,
        )

    out_p = Path(args.out).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": args.model,
            "seq_len": args.seq_len,
            "train_ids": train_ids,
            "val_ids": val_ids,
        },
        out_p,
    )
    print(
        f"[extract_calib] 已保存校准包: train={tuple(train_ids.shape)} "
        f"val={tuple(val_ids.shape)} ({train_ids.numel() / 1e6:.2f}M train tokens) -> {out_p}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
