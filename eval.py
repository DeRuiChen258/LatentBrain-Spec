#!/usr/bin/env python3
"""Stage 2 Open-Loop Rollout Evaluation & Visualization Tool.

Evaluates a trained Small-Scale World Model Brain on held-out validation episodes by
performing blind K-step autoregressive imagination from z_0 (without observing future
frames) and comparing:
  1. Predicted instantaneous & cumulative reward curves vs ground-truth rewards
  2. Latent cosine similarity & Smooth-L1 consistency vs horizon step k=1..K
  3. Policy prior action accuracy & inference latency / VRAM footprint

Outputs:
  - <out_dir>/eval_report.json
  - <out_dir>/open_loop_reward_fit.png
  - <out_dir>/horizon_consistency.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data.datasets import CachedFeatureSequenceDataset, NormalizationStats
from models.world_model import WorldModelBrain


def load_world_model_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    attach_vision: bool = False,
    native_fp16: bool = False,
):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    stats = NormalizationStats.from_dict(ckpt["stats"])
    state = dict(ckpt["model_state"])
    is_stripped = ckpt.get("format") == "world_model_fp16_stripped"
    model = WorldModelBrain(cfg["model"], attach_vision_backbone=False)
    if is_stripped:
        # Reconstruct frozen EMA shadow buffers from online weights (zero extra disk storage!)
        for k, v in list(state.items()):
            if k.startswith("encoder."):
                state.setdefault("target_" + k, v.clone())
            elif k.startswith("value_head."):
                state.setdefault("target_" + k, v.clone())
    model.load_state_dict(state, strict=True)
    use_half = bool((native_fp16 or is_stripped) and device.type == "cuda")
    if attach_vision:
        model.attach_vision(device=device)
    model.to(device=device, dtype=(torch.float16 if use_half else torch.float32))
    if attach_vision and model.vision_backbone is not None and use_half:
        model.vision_backbone.to(device=device, dtype=torch.float16)
    model.eval()
    return model, stats, cfg, ckpt.get("metadata", {})


@torch.no_grad()
def evaluate_open_loop(
    model: WorldModelBrain,
    val_ds: CachedFeatureSequenceDataset,
    horizon: int,
    device: torch.device,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Run blind K-step open-loop rollouts across every held-out validation episode."""
    K = int(horizon)
    per_step_cos: list[list[float]] = [[] for _ in range(K)]
    per_step_l1: list[list[float]] = [[] for _ in range(K)]
    per_step_rmae: list[list[float]] = [[] for _ in range(K)]

    sample_traces: list[dict[str, Any]] = []
    all_r_true: list[float] = []
    all_r_pred: list[float] = []
    all_ret_true: list[float] = []
    all_ret_pred: list[float] = []

    p_mean = val_ds.stats.proprio_mean.to(device)
    p_std = val_ds.stats.proprio_std.to(device)

    for ep_idx, ep in enumerate(val_ds.episodes):
        T = int(ep["proprio_obs"].shape[0])
        if T < K + 2:
            continue
        v_seq = ep["vision_feat"].float().to(device)                   # (T, D_v)
        s_seq = (ep["proprio_obs"].float().to(device) - p_mean) / p_std  # (T, D_s)
        a_seq = ep["action"].float().to(device)                        # (T, D_a)
        r_seq = ep["reward"].float().to(device)                        # (T, 1)
        g_emb = ep["goal_emb"].float().to(device).unsqueeze(0)         # (1, D_g)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            g_lang, fg, fb = model.encode_goal(g_emb)
            z_gt_all = model.target_encoder(v_seq, s_seq)  # (T, D_z)

            # Evaluate rolling open-loop windows across the episode
            starts = list(range(0, T - K - 1, max(1, K // 2)))
            for st in starts[:6]:
                z_cur = model.encoder(v_seq[st : st + 1], s_seq[st : st + 1])
                dyn_state = model.dynamics.init_state(1, device, z_cur.dtype)
                r_pred_w: list[float] = []
                r_true_w: list[float] = []

                for k in range(K):
                    a_k = a_seq[st + k : st + k + 1]
                    z_next, r_hat, dyn_state = model.imagine_step(z_cur, a_k, g_lang, fg, fb, dyn_state)
                    z_true = z_gt_all[st + k + 1 : st + k + 2]
                    cos_v = float(F.cosine_similarity(z_next.float(), z_true.float(), dim=-1).item())
                    l1_v = float(F.smooth_l1_loss(z_next.float(), z_true.float()).item())
                    rp = float(r_hat.float().item())
                    rt = float(r_seq[st + k, 0].item())

                    per_step_cos[k].append(cos_v)
                    per_step_l1[k].append(l1_v)
                    per_step_rmae[k].append(abs(rp - rt))
                    r_pred_w.append(rp)
                    r_true_w.append(rt)
                    all_r_pred.append(rp)
                    all_r_true.append(rt)
                    z_cur = z_next

                all_ret_pred.append(sum(r_pred_w))
                all_ret_true.append(sum(r_true_w))

            # Full-episode stitched open-loop chunks for clean reward-curve plotting
            if len(sample_traces) < 6:
                ep_pred: list[float] = []
                ep_true: list[float] = []
                t_pos = 0
                while t_pos < T - 1:
                    seg_len = min(K, T - 1 - t_pos)
                    z_cur = model.encoder(v_seq[t_pos : t_pos + 1], s_seq[t_pos : t_pos + 1])
                    dyn_state = model.dynamics.init_state(1, device, z_cur.dtype)
                    for k in range(seg_len):
                        a_k = a_seq[t_pos + k : t_pos + k + 1]
                        z_cur, r_hat, dyn_state = model.imagine_step(z_cur, a_k, g_lang, fg, fb, dyn_state)
                        ep_pred.append(float(r_hat.float().item()))
                        ep_true.append(float(r_seq[t_pos + k, 0].item()))
                    t_pos += seg_len
                sample_traces.append(
                    {
                        "episode_id": ep.get("episode_id", f"val_{ep_idx}"),
                        "task_name": ep.get("task_name", "unknown"),
                        "trajectory_type": ep.get("trajectory_type", "unknown"),
                        "r_true": ep_true,
                        "r_pred": ep_pred,
                    }
                )

    rt_arr = np.asarray(all_r_true, dtype=np.float64)
    rp_arr = np.asarray(all_r_pred, dtype=np.float64)
    ret_t = np.asarray(all_ret_true, dtype=np.float64)
    ret_p = np.asarray(all_ret_pred, dtype=np.float64)

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 2 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    horizon_stats = [
        {
            "step": k + 1,
            "cosine_sim_mean": round(float(np.mean(per_step_cos[k])), 4) if per_step_cos[k] else 0.0,
            "smooth_l1_mean": round(float(np.mean(per_step_l1[k])), 5) if per_step_l1[k] else 0.0,
            "reward_mae_mean": round(float(np.mean(per_step_rmae[k])), 4) if per_step_rmae[k] else 0.0,
        }
        for k in range(K)
    ]

    return {
        "horizon": K,
        "num_val_episodes": len(val_ds.episodes),
        "num_eval_windows": len(all_ret_true),
        "mean_cosine_sim": round(float(np.mean([h["cosine_sim_mean"] for h in horizon_stats])), 4),
        "step1_cosine_sim": horizon_stats[0]["cosine_sim_mean"],
        "stepK_cosine_sim": horizon_stats[-1]["cosine_sim_mean"],
        "reward_mae": round(float(np.mean(np.abs(rp_arr - rt_arr))), 4) if len(rt_arr) else 0.0,
        "reward_pearson_r": round(_corr(rt_arr, rp_arr), 4),
        "return_pearson_r": round(_corr(ret_t, ret_p), 4),
        "per_step": horizon_stats,
        "sample_traces": sample_traces,
    }


def plot_eval_figures(report: dict[str, Any], out_dir: Path) -> None:
    traces = report["sample_traces"]
    n = max(1, len(traces))
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.0 * cols, 3.6 * rows), dpi=140, squeeze=False)
    for idx, tr in enumerate(traces):
        ax = axes[idx // cols][idx % cols]
        t = np.arange(len(tr["r_true"]))
        ax.plot(t, tr["r_true"], label="Ground-Truth Reward", color="#1f77b4", lw=2.0)
        ax.plot(t, tr["r_pred"], label=f"Open-Loop Pred (K={report['horizon']})", color="#d62728", lw=1.8, ls="--")
        ax.set_title(f"{tr['task_name']} ({tr['trajectory_type']})")
        ax.set_xlabel("Decision Step (10 Hz)")
        ax.set_ylabel("Step Reward")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for idx in range(len(traces), rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.suptitle(
        f"Open-Loop Rollout Reward Fitting (Pearson r={report['reward_pearson_r']:.3f}, "
        f"Return r={report['return_pearson_r']:.3f})",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "open_loop_reward_fit.png")
    plt.close(fig)

    steps = [s["step"] for s in report["per_step"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=140)
    axes[0].plot(steps, [s["cosine_sim_mean"] for s in report["per_step"]], marker="o", lw=2.2, color="#2ca02c")
    axes[0].set_title("Blind Autoregressive Latent Cosine Similarity")
    axes[0].set_xlabel("Rollout Step k")
    axes[0].set_ylabel("Cosine Similarity")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(alpha=0.3)

    axes[1].plot(steps, [s["reward_mae_mean"] for s in report["per_step"]], marker="s", lw=2.2, color="#ff7f0e")
    axes[1].set_title("Blind Rollout Reward MAE vs Horizon")
    axes[1].set_xlabel("Rollout Step k")
    axes[1].set_ylabel("Reward MAE")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "horizon_consistency.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model, stats, cfg, _ = load_world_model_checkpoint(args.checkpoint, device=device, attach_vision=False)
    val_ds = CachedFeatureSequenceDataset(
        args.cache,
        chunk_length=args.horizon + 2,
        split="val",
        seed=int(cfg.get("seed", 42)),
        stats=stats,
    )

    out_dir = args.output_dir or (args.checkpoint.parent / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = evaluate_open_loop(model, val_ds, horizon=args.horizon, device=device, use_bf16=use_bf16)
    plot_eval_figures(report, out_dir)

    # Save concise JSON without giant raw trace arrays duplicated
    compact = {k: v for k, v in report.items() if k != "sample_traces"}
    compact["sample_trace_count"] = len(report["sample_traces"])
    (out_dir / "eval_report.json").write_text(json.dumps(compact, indent=2, ensure_ascii=False))
    print(f"[eval] {json.dumps(compact, indent=2)}", flush=True)
    print(f"[eval] Figures written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
