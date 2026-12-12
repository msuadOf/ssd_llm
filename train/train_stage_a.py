#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP3 Stage A：单次前向全层并行路由分布蒸馏 (`train/train_stage_a.py`)。

原理（严格对应 DESIGN.md 7.1）：
1. 100% 冻结原模型全部词嵌入、注意力/SSM、归一化、共享专家、原生路由器与路由专家权重；
2. 每次以 `torch.no_grad()` 前向运行冻结教师网络一次，通过 `StageAParallelCapture` 同时采集
   全模型各层的早期特征 `sg(x_{l-S}^{pre-MoE})` 与目标层原生路由器 logits `z_l^{orig}`；
3. 单卡一次并行更新所有 `l >= S` 的前瞻头（可选 2 层 SiLU 瓶颈 MLP 或 1 层 Linear），联合最小化
   `KL(p_orig || p_LA) + lambda_topk * L_TopK(p_orig, p_LA)`；
4. 训练结束自动输出全层平均 `Recall@k`、最差 5 个谷底层 `Recall@k`、PyTorch 检查点 (`stage_a.pt`)
   以及可直接附加至 `.les.gguf` 的 `la_stage_a.gguf`。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "train"))

from export_la_gguf import export_bank_to_gguf  # noqa: E402
from la_heads import (  # noqa: E402
    LookaheadHeadBank,
    MoELayerHandles,
    StageAParallelCapture,
    detect_hf_moe_layers,
    extract_native_router_weights,
    freeze_backbone_parameters,
    stage_a_layer_loss,
)


@torch.no_grad()
def evaluate_stage_a(
    teacher: nn.Module,
    handles: List[MoELayerHandles],
    bank: LookaheadHeadBank,
    val_ids: torch.Tensor,
    batch_size: int,
    lambda_topk: float,
    temperature: float,
    device: torch.device,
) -> Dict[str, object]:
    bank.eval()
    span = bank.cfg.commit_span
    top_k = bank.cfg.n_expert_used
    targets = bank.cfg.target_layers()

    per_layer_recalls: Dict[int, List[float]] = {il: [] for il in targets}
    per_layer_losses: Dict[int, List[float]] = {il: [] for il in targets}

    with StageAParallelCapture(handles) as cap:
        for i in range(0, val_ids.size(0), batch_size):
            batch = val_ids[i : i + batch_size].long().to(device)
            cap.clear()
            teacher(input_ids=batch, use_cache=False)
            for il in targets:
                src_x = cap.pre_moe_hidden.get(il - span)
                tgt_z = cap.native_router_logits.get(il)
                if src_x is None or tgt_z is None:
                    continue
                pred_z = bank.forward_layer(il, src_x.to(device))
                loss, metrics = stage_a_layer_loss(
                    pred_z, tgt_z.to(device), top_k=top_k,
                    lambda_topk=lambda_topk, temperature=temperature,
                )
                per_layer_recalls[il].append(metrics["recall_at_k"])
                per_layer_losses[il].append(float(loss.item()))

    layer_mean_recall = {
        il: (sum(vs) / len(vs)) for il, vs in per_layer_recalls.items() if vs
    }
    all_vals = list(layer_mean_recall.values())
    mean_recall = sum(all_vals) / max(1, len(all_vals))
    mean_loss = sum(sum(vs) / len(vs) for vs in per_layer_losses.values() if vs) / max(1, len(all_vals))
    worst_5 = sorted(layer_mean_recall.items(), key=lambda kv: kv[1])[:5]

    return {
        "val_loss_per_layer": mean_loss,
        "val_mean_recall_at_k": mean_recall,
        "val_worst5_layers": [(il, round(r, 4)) for il, r in worst_5],
        "per_layer_recall": {str(il): round(r, 4) for il, r in sorted(layer_mean_recall.items())},
    }


def run_stage_a_training(
    teacher: nn.Module,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    out_dir: Path,
    commit_span: int = 2,
    head_type: str = "mlp",
    la_rank: int = 256,
    bias: bool = True,
    warm_init: bool = True,
    epochs: int = 3,
    batch_size: int = 2,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    lambda_topk: float = 0.5,
    temperature: float = 1.0,
    log_every: int = 10,
    seed: int = 42,
) -> Tuple[LookaheadHeadBank, Dict[str, object]]:
    torch.manual_seed(seed)
    device = next(teacher.parameters()).device
    frozen_params = freeze_backbone_parameters(teacher)

    handles, cfg = detect_hf_moe_layers(teacher)
    cfg.commit_span = commit_span
    cfg.head_type = head_type
    cfg.la_rank = la_rank
    cfg.bias = bias

    bank = LookaheadHeadBank(cfg).to(device=device, dtype=torch.float32)
    if warm_init:
        bank.warm_init_from_native_routers(extract_native_router_weights(handles))

    trainable_params = sum(p.numel() for p in bank.parameters() if p.requires_grad)
    print(
        f"[Stage A] arch={cfg.arch} layers={cfg.n_layer} targets={len(cfg.target_layers())} "
        f"(span={commit_span}, head={head_type}, rank={la_rank}) | "
        f"frozen={frozen_params/1e6:.2f}M trainable={trainable_params/1e6:.3f}M"
    )

    init_eval = evaluate_stage_a(
        teacher, handles, bank, val_ids, batch_size=batch_size,
        lambda_topk=lambda_topk, temperature=temperature, device=device,
    )
    print(
        f"[Stage A Init] Recall@{cfg.n_expert_used}={init_eval['val_mean_recall_at_k']*100:.2f}% "
        f"loss={init_eval['val_loss_per_layer']:.4f} worst5={init_eval['val_worst5_layers']}"
    )

    optimizer = torch.optim.AdamW(bank.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(train_ids.size(0) / batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    targets = cfg.target_layers()
    global_step = 0
    best_recall = -1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "stage_a.pt"

    with StageAParallelCapture(handles) as cap:
        for ep in range(1, epochs + 1):
            perm = torch.randperm(train_ids.size(0))
            bank.train()
            t_ep = time.time()

            for bi in range(0, train_ids.size(0), batch_size):
                idx = perm[bi : bi + batch_size]
                batch = train_ids[idx].long().to(device)

                cap.clear()
                with torch.no_grad():
                    teacher(input_ids=batch, use_cache=False)

                optimizer.zero_grad(set_to_none=True)
                total_loss = torch.zeros((), device=device, dtype=torch.float32)
                rec_acc = 0.0
                n_active = 0

                for il in targets:
                    src_x = cap.pre_moe_hidden.get(il - commit_span)
                    tgt_z = cap.native_router_logits.get(il)
                    if src_x is None or tgt_z is None:
                        continue
                    pred_z = bank.forward_layer(il, src_x.to(device))
                    l_val, m = stage_a_layer_loss(
                        pred_z, tgt_z.to(device), top_k=cfg.n_expert_used,
                        lambda_topk=lambda_topk, temperature=temperature,
                    )
                    total_loss = total_loss + l_val
                    rec_acc += m["recall_at_k"]
                    n_active += 1

                if n_active == 0:
                    raise RuntimeError("Stage A 未捕获到任何有效 MoE 层激活，请检查模型层结构钩子")

                mean_layer_loss = total_loss / float(n_active)
                mean_layer_loss.backward()
                torch.nn.utils.clip_grad_norm_(bank.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                global_step += 1

                if global_step % log_every == 0 or global_step == total_steps:
                    print(
                        f"  [ep {ep}/{epochs} step {global_step}/{total_steps}] "
                        f"loss/layer={mean_layer_loss.item():.4f} "
                        f"train_Recall@{cfg.n_expert_used}={(rec_acc/n_active)*100:.2f}% "
                        f"lr={scheduler.get_last_lr()[0]:.2e}"
                    )

            val_metrics = evaluate_stage_a(
                teacher, handles, bank, val_ids, batch_size=batch_size,
                lambda_topk=lambda_topk, temperature=temperature, device=device,
            )
            cur_rec = float(val_metrics["val_mean_recall_at_k"])  # type: ignore[arg-type]
            print(
                f"[Stage A Epoch {ep}] ({time.time()-t_ep:.1f}s) "
                f"val_Recall@{cfg.n_expert_used}={cur_rec*100:.2f}% "
                f"val_loss={val_metrics['val_loss_per_layer']:.4f} "
                f"worst5={val_metrics['val_worst5_layers']}"
            )
            if cur_rec >= best_recall:
                best_recall = cur_rec
                bank.save_checkpoint(
                    str(best_ckpt),
                    extra_meta={"stage": "A", "epoch": ep, **val_metrics, "init_recall": init_eval["val_mean_recall_at_k"]},
                )

    best_bank, final_meta = LookaheadHeadBank.load_checkpoint(str(best_ckpt), map_location=device)
    gguf_out = out_dir / "la_stage_a.gguf"
    export_bank_to_gguf(best_bank, gguf_out, dtype="f32")
    (out_dir / "stage_a_metrics.json").write_text(
        json.dumps(final_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Stage A 完成] 最优检查点={best_ckpt} | GGUF={gguf_out}")
    return best_bank, final_meta


def main() -> int:
    ap = argparse.ArgumentParser(description="WP3 Stage A 单次前向全层并行路由分布蒸馏")
    ap.add_argument("--model", required=True, help="冻结教师 HuggingFace 模型名或本地目录")
    ap.add_argument("--calib", required=True, help="extract_calib.py 产出的校准 .pt 路径")
    ap.add_argument("--out-dir", required=True, help="输出检查点与 la_stage_a.gguf 目录")
    ap.add_argument("--span", type=int, default=2, help="前瞻承诺跨度 S (默认 2)")
    ap.add_argument("--head-type", choices=("mlp", "linear"), default="mlp", help="前瞻头结构")
    ap.add_argument("--rank", type=int, default=256, help="2 层 MLP 瓶颈秩")
    ap.add_argument("--no-bias", action="store_true", help="禁用前瞻头 bias")
    ap.add_argument("--no-warm-init", action="store_true", help="禁用原生路由器热启动初始化")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--lambda-topk", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16", help="冻结主干加载精度")
    ap.add_argument("--device-map", default="auto", help="HuggingFace device_map (单卡可设 cuda:0 / cpu)")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    teacher = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        device_map=args.device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    calib_pack = torch.load(args.calib, map_location="cpu", weights_only=False)
    run_stage_a_training(
        teacher=teacher,
        train_ids=calib_pack["train_ids"],
        val_ids=calib_pack["val_ids"],
        out_dir=Path(args.out_dir).expanduser().resolve(),
        commit_span=args.span,
        head_type=args.head_type,
        la_rank=args.rank,
        bias=not args.no_bias,
        warm_init=not args.no_warm_init,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_topk=args.lambda_topk,
        temperature=args.temperature,
        log_every=args.log_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
