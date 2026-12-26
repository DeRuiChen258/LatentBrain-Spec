#!/usr/bin/env python3
"""Stage 3 GPU-Parallel Latent CEM & MPPI Latency + VRAM Benchmark.

Measures steady-state P50 / P95 / P99 latency (ms), achievable planning frequency (Hz),
and peak VRAM (MB) across N=256..512 candidates and H=5..15 horizons in fp32 vs bf16.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from eval import load_world_model_checkpoint
from planners.latent_planner import LatentMPCPlanner, benchmark_planner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/g1_mamba2/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/planner_benchmark.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, _, _, _ = load_world_model_checkpoint(args.checkpoint, device=device, attach_vision=False)

    configs = [
        ("cem", 256, 8, 4, True),
        ("cem", 384, 10, 5, True),
        ("cem", 512, 12, 5, True),
        ("mppi", 384, 10, 4, True),
        ("mppi", 512, 15, 4, True),
        ("cem", 384, 10, 5, False),  # fp32 comparison baseline
    ]
    rows = []
    for method, N, H, iters, bf16 in configs:
        planner = LatentMPCPlanner(
            model,
            method=method,
            horizon=H,
            num_samples=N,
            num_elites=max(32, N // 8),
            num_iterations=iters,
            num_prior_samples=min(48, N // 4),
            use_bf16=bf16,
        )
        res = benchmark_planner(planner, device=device, warmup=8, iters=30)
        rows.append(res)
        print(
            f"  [{method.upper():4s} N={N:3d} H={H:2d} it={iters} {'bf16' if bf16 else 'fp32'}] "
            f"p50={res['p50_ms']:5.2f}ms p95={res['p95_ms']:5.2f}ms hz={res['mean_hz']:5.1f} "
            f"VRAM={res['peak_vram_mb']:5.1f}MB",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "checkpoint": str(args.checkpoint),
                "param_summary": model.parameter_summary(),
                "benchmarks": rows,
            },
            indent=2,
        )
    )
    print(f"[done] Saved planner benchmark -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
