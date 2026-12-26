#!/usr/bin/env python3
"""Stage 2 Offline Latent World Model Training Script (8GB VRAM Optimized).

Trains WorldModelBrain (5M ~ 30M parameters) on pre-extracted visual feature caches
with multi-step autoregressive rollout consistency (EMA target + stop_gradient),
language-conditioned reward & ensemble TD value heads, and policy prior head:

    L = L_consistency + alpha * L_reward + beta * L_value + gamma_prior * L_prior

Example:
    python train.py --config configs/world_model_mamba2.yaml \
      --cache /home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1/g1_feature_cache/g1_multitask_v1_dinov2_small.pt
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from data.datasets import build_feature_dataloaders
from models.world_model import WorldModelBrain


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_epoch(
    model: WorldModelBrain,
    val_loader,
    device: torch.device,
    use_bf16: bool,
    tcfg: dict[str, Any],
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n_batches = 0
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, metrics = model.compute_loss(
                batch,
                horizon=int(tcfg["horizon"]),
                rho=float(tcfg["rho"]),
                alpha_reward=float(tcfg["alpha_reward"]),
                beta_value=float(tcfg["beta_value"]),
                gamma_prior=float(tcfg["gamma_prior"]),
                consistency_type=str(tcfg.get("consistency_loss", "hybrid")),
            )
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
        n_batches += 1
    return {k: v / max(1, n_batches) for k, v in sums.items()}


def plot_training_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=140)

    axes[0].plot(epochs, [h["train"]["loss_total"] for h in history], label="Train Total", lw=2)
    axes[0].plot(epochs, [h["val"]["loss_total"] for h in history], label="Val Total", lw=2, ls="--")
    axes[0].set_title("Joint World Model Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["train"]["rollout_cos_sim"] for h in history], label="Train CosSim", lw=2)
    axes[1].plot(epochs, [h["val"]["rollout_cos_sim"] for h in history], label="Val CosSim", lw=2, ls="--")
    axes[1].set_title("Multi-Step Latent Cosine Similarity")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cosine Similarity")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, [h["train"]["reward_mae"] for h in history], label="Train Rew MAE", lw=2)
    axes[2].plot(epochs, [h["val"]["reward_mae"] for h in history], label="Val Rew MAE", lw=2, ls="--")
    axes[2].set_title("Reward Prediction MAE")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("MAE")
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True, help="Pre-extracted feature cache (.pt)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dynamics", choices=["mamba2", "gru", "mlp"], default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = int(args.batch_size)
    if args.dynamics is not None:
        cfg["model"]["dynamics_type"] = args.dynamics

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device_str = args.device or cfg.get("device", "cuda")
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)
    use_bf16 = device.type == "cuda" and cfg.get("precision", "bf16") == "bf16" and torch.cuda.is_bf16_supported()

    tcfg = cfg["training"]
    train_loader, val_loader, stats, meta = build_feature_dataloaders(
        args.cache,
        chunk_length=int(tcfg["chunk_length"]),
        batch_size=int(tcfg["batch_size"]),
        num_workers=int(tcfg.get("num_workers", 2)),
        seed=seed,
    )

    # Auto-align model dimensions to dataset metadata (supports both G1 and PushT seamlessly)
    mcfg = cfg["model"]
    mcfg["vision_backbone"] = str(meta.get("vision_backbone", mcfg["vision_backbone"]))
    mcfg["vision_feat_dim"] = int(meta["vision_feat_dim"])
    mcfg["proprio_dim"] = int(meta["proprio_dim"])
    mcfg["action_dim"] = int(meta["action_dim"])
    mcfg["goal_raw_dim"] = int(meta["goal_dim"])

    out_dir = args.output_dir or Path(tcfg.get("checkpoint_dir", "checkpoints/world_model"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = WorldModelBrain(mcfg, attach_vision_backbone=False).to(device)
    param_info = model.parameter_summary()
    print(f"[model] {json.dumps(param_info, indent=2)}", flush=True)
    print(
        f"[data] cache={args.cache.name} train_chunks={len(train_loader.dataset)} "
        f"val_chunks={len(val_loader.dataset)} dims=(v={mcfg['vision_feat_dim']}, "
        f"s={mcfg['proprio_dim']}, a={mcfg['action_dim']}, g={mcfg['goal_raw_dim']})",
        flush=True,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
    )
    epochs = int(tcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)
    accum_steps = max(1, int(tcfg.get("grad_accum_steps", 1)))
    grad_clip = float(tcfg.get("grad_clip_norm", 10.0))

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        train_sums: dict[str, float] = {}
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, batch in enumerate(train_loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, metrics = model.compute_loss(
                    batch,
                    horizon=int(tcfg["horizon"]),
                    rho=float(tcfg["rho"]),
                    alpha_reward=float(tcfg["alpha_reward"]),
                    beta_value=float(tcfg["beta_value"]),
                    gamma_prior=float(tcfg["gamma_prior"]),
                    consistency_type=str(tcfg.get("consistency_loss", "hybrid")),
                )
                scaled_loss = loss / accum_steps

            scaled_loss.backward()
            if (step_i + 1) % accum_steps == 0 or (step_i + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                model.update_ema()

            for k, v in metrics.items():
                train_sums[k] = train_sums.get(k, 0.0) + v
            n_steps += 1

        scheduler.step()
        train_avg = {k: v / max(1, n_steps) for k, v in train_sums.items()}
        val_avg = evaluate_epoch(model, val_loader, device, use_bf16, tcfg)
        ep_dt = time.perf_counter() - ep_t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0

        row = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "epoch_s": round(ep_dt, 2),
            "peak_vram_mb": round(peak_mb, 1),
            "train": {k: round(v, 5) for k, v in train_avg.items()},
            "val": {k: round(v, 5) for k, v in val_avg.items()},
        }
        history.append(row)

        # Select best checkpoint by validation reward_mae after warmup (epoch >= min(10, epochs))
        # so early-epoch collapsed SimNorm consistency does not shadow fully converged models.
        warmup_done = epoch >= min(10, epochs)
        val_select_score = val_avg["reward_mae"] + 0.5 * val_avg["loss_consistency"]
        if (warmup_done and val_select_score < best_val_loss) or (epoch == epochs and not (out_dir / "best.pt").is_file()):
            best_val_loss = val_select_score
            ckpt = {
                "model_state": model.state_dict(),
                "config": cfg,
                "stats": stats.to_dict(),
                "metadata": meta,
                "param_summary": param_info,
                "epoch": epoch,
                "val_metrics": val_avg,
            }
            torch.save(ckpt, out_dir / "best.pt")

        if epoch == 1 or epoch % max(1, int(tcfg.get("eval_every", 5))) == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:3d}/{epochs} ({ep_dt:.1f}s, VRAM={peak_mb:.0f}MB) | "
                f"train: tot={train_avg['loss_total']:.4f} cos={train_avg['rollout_cos_sim']:.4f} rMAE={train_avg['reward_mae']:.4f} | "
                f"val: tot={val_avg['loss_total']:.4f} cos={val_avg['rollout_cos_sim']:.4f} rMAE={val_avg['reward_mae']:.4f}",
                flush=True,
            )

    # Save last checkpoint, summary JSON, and training curves PNG
    last_ckpt = {
        "model_state": model.state_dict(),
        "config": cfg,
        "stats": stats.to_dict(),
        "metadata": meta,
        "param_summary": param_info,
        "epoch": epochs,
        "val_metrics": history[-1]["val"],
    }
    torch.save(last_ckpt, out_dir / "last.pt")

    peak_mb_final = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    summary = {
        "config_path": str(args.config),
        "cache_path": str(args.cache),
        "output_dir": str(out_dir),
        "device": str(device),
        "bf16": use_bf16,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "peak_vram_mb": round(peak_mb_final, 1),
        "best_val_loss": round(best_val_loss, 5),
        "final_val_metrics": history[-1]["val"],
        "param_summary": param_info,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    plot_training_curves(history, out_dir / "training_curves.png")
    print(
        f"[done] Best val loss={best_val_loss:.4f} | Peak VRAM={peak_mb_final:.1f} MB (<2048 MB target) | "
        f"Saved -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
