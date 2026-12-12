#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP3 Stage B：基于离线稀疏缓存的端到端输出自蒸馏功能补偿训练 (`train/train_stage_b.py`)。

原理（严格对应 DESIGN.md 7.2）：
1. 保持原模型 100% 权重冻结（`requires_grad=False`），加载 Stage A 收敛的 `LookaheadHeadBank`；
2. 通过 `committed_routing_context` 将全套跨 S 层前瞻头接入主干前向图：各层真实按 `Commit-S`
   承诺路由选出 Top-k 专家并乘以可微前瞻门控权重 `w_hat_{l, e}`；
3. 读取 `cache_teacher_topk.py` 生成的离线 Teacher Top-128 稀疏分布，最小化联合目标：
   `L_StageB = alpha * KL(P_orig^{Top128} || P_commitS) + (1 - alpha) * L_CE(y) + beta(t) * L_StageA`
   使前瞻头学会微调门控权重配比以在功能上补偿残余边界专家替换，将 WikiText-2 ΔPPL 压至 <= 1.5%；
4. 导出最终 `stage_b.pt` 与跨全后端通用的 `la.gguf`（并可一键 `attach` 至 `.les.gguf`）。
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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "train"))

from export_la_gguf import export_bank_to_gguf  # noqa: E402
from la_heads import (  # noqa: E402
    LookaheadHeadBank,
    MoELayerHandles,
    committed_routing_context,
    detect_hf_moe_layers,
    freeze_backbone_parameters,
    sparse_teacher_kl_loss,
    stage_a_layer_loss,
)


@torch.no_grad()
def evaluate_committed_ppl(
    model: nn.Module,
    handles: List[MoELayerHandles],
    bank: LookaheadHeadBank,
    val_ids: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> Tuple[float, float]:
    bank.eval()
    nll_sum = 0.0
    n_tok = 0
    recalls: List[float] = []

    for i in range(0, val_ids.size(0), batch_size):
        batch = val_ids[i : i + batch_size].long().to(device)
        with committed_routing_context(handles, bank, capture_stage_a_reg=True) as (c_logits, nat_logits):
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            targets = batch[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            nll_sum += float(loss.item())
            n_tok += int(targets.numel())
            for il, z_s in c_logits.items():
                z_t = nat_logits.get(il)
                if z_t is not None:
                    _, m = stage_a_layer_loss(z_s, z_t, top_k=bank.cfg.n_expert_used, lambda_topk=0.0)
                    recalls.append(m["recall_at_k"])

    ppl = math.exp(min(50.0, nll_sum / max(1, n_tok)))
    mean_rec = sum(recalls) / max(1, len(recalls))
    return ppl, mean_rec


def run_stage_b_training(
    model: nn.Module,
    stage_a_ckpt: Path,
    teacher_cache_dir: Path,
    out_dir: Path,
    epochs: int = 2,
    batch_size: int = 1,
    grad_accum: int = 4,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    alpha_kl: float = 0.85,
    beta_reg_start: float = 0.20,
    beta_reg_end: float = 0.02,
    temperature: float = 1.0,
    gradient_checkpointing: bool = True,
    log_every: int = 10,
    seed: int = 42,
) -> Tuple[LookaheadHeadBank, Dict[str, object]]:
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    freeze_backbone_parameters(model)
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    handles, _ = detect_hf_moe_layers(model)
    bank, stage_a_meta = LookaheadHeadBank.load_checkpoint(str(stage_a_ckpt), map_location=device)
    bank = bank.to(device=device, dtype=torch.float32)

    manifest = torch.load(teacher_cache_dir / "manifest.pt", map_location="cpu", weights_only=False)
    val_ids: torch.Tensor = manifest["val_ids"]
    teacher_ppl = float(manifest["teacher_val_ppl"])
    shard_names: List[str] = list(manifest["shards"])

    ppl_before, rec_before = evaluate_committed_ppl(
        model, handles, bank, val_ids, batch_size=batch_size, device=device
    )
    delta_before = (ppl_before - teacher_ppl) / max(teacher_ppl, 1e-6) * 100.0
    print(
        f"[Stage B Init] Teacher PPL={teacher_ppl:.4f} | Stage-A Commit-{bank.cfg.commit_span} "
        f"PPL={ppl_before:.4f} (ΔPPL={delta_before:+.2f}%, Recall@{bank.cfg.n_expert_used}={rec_before*100:.2f}%)"
    )

    n_seqs = int(manifest["n_seqs"])
    steps_per_epoch = math.ceil(n_seqs / (batch_size * grad_accum))
    total_steps = max(1, epochs * steps_per_epoch)
    optimizer = torch.optim.AdamW(bank.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.1)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "stage_b.pt"
    best_ppl = ppl_before
    # 先把 Stage A 作为保底检查点存入，确保导出的永远是最优 PPL 版本
    bank.save_checkpoint(
        str(best_ckpt),
        extra_meta={
            "stage": "B_init",
            "teacher_val_ppl": teacher_ppl,
            "committed_val_ppl": ppl_before,
            "delta_ppl_pct": round(delta_before, 4),
            "val_mean_recall_at_k": round(rec_before, 4),
        },
    )

    global_step = 0
    micro_step = 0
    optimizer.zero_grad(set_to_none=True)

    for ep in range(1, epochs + 1):
        bank.train()
        t_ep = time.time()

        for s_name in shard_names:
            shard = torch.load(teacher_cache_dir / s_name, map_location="cpu", weights_only=False)
            s_inp: torch.Tensor = shard["input_ids"]
            s_tids: torch.Tensor = shard["topk_ids"]
            s_tlp: torch.Tensor = shard["topk_logprobs"]

            perm = torch.randperm(s_inp.size(0))
            for bi in range(0, s_inp.size(0), batch_size):
                idx = perm[bi : bi + batch_size]
                inp = s_inp[idx].long().to(device)
                t_ids = s_tids[idx].to(device)
                t_lp = s_tlp[idx].to(device)

                prog = min(1.0, global_step / max(1, total_steps))
                beta_t = beta_reg_start + (beta_reg_end - beta_reg_start) * prog

                with committed_routing_context(handles, bank, capture_stage_a_reg=(beta_t > 0.0)) as (c_logits, nat_logits):
                    student_logits = model(input_ids=inp, use_cache=False).logits  # [B, T, V]

                    # 1. 端到端稀疏 Teacher Top-128 KL 散度
                    loss_kl = sparse_teacher_kl_loss(
                        student_logits=student_logits,
                        teacher_topk_ids=t_ids,
                        teacher_topk_logprobs=t_lp,
                        temperature=temperature,
                    )

                    # 2. 真实下一词交叉熵损失
                    if alpha_kl < 1.0:
                        shift_logits = student_logits[:, :-1, :].float()
                        shift_labels = inp[:, 1:]
                        loss_ce = F.cross_entropy(
                            shift_logits.reshape(-1, shift_logits.size(-1)),
                            shift_labels.reshape(-1),
                        )
                    else:
                        loss_ce = loss_kl.new_zeros(())

                    # 3. 退火路由锚定正则 beta(t) * L_StageA，防止路由分布漂移破坏缓存局部性
                    reg_loss = loss_kl.new_zeros(())
                    n_reg = 0
                    if beta_t > 0.0:
                        for il, z_s in c_logits.items():
                            z_t = nat_logits.get(il)
                            if z_t is not None:
                                lr_i, _ = stage_a_layer_loss(
                                    z_s, z_t, top_k=bank.cfg.n_expert_used, lambda_topk=0.25
                                )
                                reg_loss = reg_loss + lr_i
                                n_reg += 1
                        if n_reg > 0:
                            reg_loss = reg_loss / float(n_reg)

                    total_loss = alpha_kl * loss_kl + (1.0 - alpha_kl) * loss_ce + beta_t * reg_loss

                (total_loss / float(grad_accum)).backward()
                micro_step += 1

                if micro_step % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(bank.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    if global_step % log_every == 0 or global_step == total_steps:
                        print(
                            f"  [ep {ep}/{epochs} step {global_step}/{total_steps}] "
                            f"total={total_loss.item():.4f} kl={loss_kl.item():.4f} "
                            f"ce={loss_ce.item():.4f} reg={reg_loss.item():.4f} (beta={beta_t:.3f})"
                        )

        if micro_step % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(bank.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        cur_ppl, cur_rec = evaluate_committed_ppl(
            model, handles, bank, val_ids, batch_size=batch_size, device=device
        )
        delta_pct = (cur_ppl - teacher_ppl) / max(teacher_ppl, 1e-6) * 100.0
        print(
            f"[Stage B Epoch {ep}] ({time.time()-t_ep:.1f}s) "
            f"Commit-{bank.cfg.commit_span} PPL={cur_ppl:.4f} vs Teacher={teacher_ppl:.4f} "
            f"(ΔPPL={delta_pct:+.2f}%, Recall@{bank.cfg.n_expert_used}={cur_rec*100:.2f}%)"
        )
        if cur_ppl <= best_ppl:
            best_ppl = cur_ppl
            bank.save_checkpoint(
                str(best_ckpt),
                extra_meta={
                    "stage": "B",
                    "epoch": ep,
                    "teacher_val_ppl": round(teacher_ppl, 4),
                    "stage_a_val_ppl": round(ppl_before, 4),
                    "committed_val_ppl": round(cur_ppl, 4),
                    "delta_ppl_pct": round(delta_pct, 4),
                    "val_mean_recall_at_k": round(cur_rec, 4),
                    "stage_a_meta": stage_a_meta,
                },
            )

    best_bank, final_meta = LookaheadHeadBank.load_checkpoint(str(best_ckpt), map_location=device)
    gguf_out = out_dir / "la.gguf"
    export_bank_to_gguf(best_bank, gguf_out, dtype="f32")
    (out_dir / "stage_b_metrics.json").write_text(
        json.dumps(final_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Stage B 完成] 最优检查点={best_ckpt} | 通用预测头包={gguf_out}")
    return best_bank, final_meta


def main() -> int:
    ap = argparse.ArgumentParser(description="WP3 Stage B 端到端输出分布自蒸馏功能补偿训练")
    ap.add_argument("--model", required=True, help="冻结主干 HuggingFace 模型名或本地目录")
    ap.add_argument("--stage-a-ckpt", required=True, help="Stage A 产出的 stage_a.pt 路径")
    ap.add_argument("--teacher-cache", required=True, help="cache_teacher_topk.py 产出的缓存目录")
    ap.add_argument("--out-dir", required=True, help="Stage B 输出目录（产出 stage_b.pt 与 la.gguf）")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--alpha-kl", type=float, default=0.85, help="Teacher Top-128 KL 损失权重")
    ap.add_argument("--beta-start", type=float, default=0.20, help="路由锚定正则起始系数")
    ap.add_argument("--beta-end", type=float, default=0.02, help="路由锚定正则末尾系数")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--no-grad-ckpt", action="store_true", help="关闭主干梯度检查点")
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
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
    run_stage_b_training(
        model=model,
        stage_a_ckpt=Path(args.stage_a_ckpt).expanduser().resolve(),
        teacher_cache_dir=Path(args.teacher_cache).expanduser().resolve(),
        out_dir=Path(args.out_dir).expanduser().resolve(),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        alpha_kl=args.alpha_kl,
        beta_reg_start=args.beta_start,
        beta_reg_end=args.beta_end,
        temperature=args.temperature,
        gradient_checkpointing=not args.no_grad_ckpt,
        log_every=args.log_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
