#!/usr/bin/env python3
"""Stage 1 Offline Visual Feature Pre-Extraction (8GB VRAM Feature Caching).

Passes every RGB frame through the frozen lightweight visual backbone (DINOv2-small,
ResNet-18, or MobileNetV3-Small) under bf16 AMP and saves compact float16 latent
features alongside proprioception, actions, rewards, done flags, and BGE language
embeddings into a single `.pt` cache file under:
  /home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1/g1_feature_cache/

Result: Stage 2 World Model training loads features directly with < 1.5 GB VRAM!
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from data.datasets import load_lerobot_pusht_episodes
from language.encoder import LanguageEncoder
from models.vision_backbone import FrozenVisionBackbone

DATA_ROOT = Path(os.environ.get("UNITREE_DATA_ROOT", "/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1"))


@torch.no_grad()
def encode_rgb_sequence(
    backbone: FrozenVisionBackbone,
    rgb_np: np.ndarray,
    batch_size: int = 128,
    device: str = "cuda",
) -> torch.Tensor:
    """Encode (T, 3, H, W) uint8 numpy array -> (T, D_v) float16 CPU tensor."""
    T = int(rgb_np.shape[0])
    feats: list[torch.Tensor] = []
    use_bf16 = device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    for start in range(0, T, batch_size):
        chunk = torch.from_numpy(rgb_np[start : start + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = backbone(chunk)
        feats.append(out.half().cpu())
    return torch.cat(feats, dim=0)


def extract_from_hdf5(
    hdf5_path: Path,
    backbone: FrozenVisionBackbone,
    batch_size: int,
    device: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    total_frames = 0
    with h5py.File(hdf5_path, "r") as f:
        ep_keys = sorted(k for k in f.keys() if k.startswith("ep_"))
        for idx, k in enumerate(ep_keys):
            g = f[k]
            rgb = g["rgb_obs"][:]  # (T, 3, 128, 128) uint8
            vfeat = encode_rgb_sequence(backbone, rgb, batch_size=batch_size, device=device)
            total_frames += int(rgb.shape[0])
            episodes.append(
                {
                    "episode_id": k,
                    "vision_feat": vfeat,  # (T, D_v) float16
                    "proprio_obs": torch.from_numpy(g["proprio_obs"][:].astype(np.float32)),
                    "action": torch.from_numpy(g["action"][:].astype(np.float32)),
                    "reward": torch.from_numpy(g["reward"][:].astype(np.float32)),
                    "done": torch.from_numpy(g["done"][:].astype(np.bool_)),
                    "goal_emb": torch.from_numpy(np.asarray(g.attrs["goal_emb"], dtype=np.float32)),
                    "task_id": int(g.attrs["task_id"]),
                    "task_name": str(g.attrs["task_name"]),
                    "instruction": str(g.attrs["instruction"]),
                    "trajectory_type": str(g.attrs["trajectory_type"]),
                    "success": bool(g.attrs.get("success", False)),
                }
            )
            if (idx + 1) % 20 == 0 or (idx + 1) == len(ep_keys):
                print(f"  [hdf5 cache] {idx+1}/{len(ep_keys)} episodes ({total_frames} frames)", flush=True)

    meta = {
        "source": str(hdf5_path),
        "source_type": "g1_hdf5",
        "vision_backbone": backbone.backbone_name,
        "vision_backbone_params": backbone.parameter_count(),
        "vision_feat_dim": backbone.feat_dim,
        "image_size": backbone.image_size,
        "proprio_dim": int(episodes[0]["proprio_obs"].shape[1]),
        "action_dim": int(episodes[0]["action"].shape[1]),
        "goal_dim": int(episodes[0]["goal_emb"].shape[0]),
        "num_episodes": len(episodes),
        "total_frames": total_frames,
    }
    return episodes, meta


def extract_from_pusht(
    pusht_dir: Path,
    backbone: FrozenVisionBackbone,
    batch_size: int,
    device: str,
    max_episodes: int = 80,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_eps = load_lerobot_pusht_episodes(pusht_dir, max_episodes=max_episodes, image_size=backbone.image_size)
    lang_enc = LanguageEncoder(device="cpu")
    goal_emb = torch.from_numpy(lang_enc.encode(raw_eps[0]["instruction"]))

    episodes: list[dict[str, Any]] = []
    total_frames = 0
    for idx, ep in enumerate(raw_eps):
        vfeat = encode_rgb_sequence(backbone, ep["rgb_obs"], batch_size=batch_size, device=device)
        total_frames += int(ep["rgb_obs"].shape[0])
        episodes.append(
            {
                "episode_id": f"pusht_{ep['episode_id']:04d}",
                "vision_feat": vfeat,
                "proprio_obs": torch.from_numpy(ep["proprio_obs"]),
                "action": torch.from_numpy(ep["action"]),
                "reward": torch.from_numpy(ep["reward"]),
                "done": torch.from_numpy(ep["done"]),
                "goal_emb": goal_emb.clone(),
                "task_id": 0,
                "task_name": "pusht",
                "instruction": ep["instruction"],
                "trajectory_type": "open_source_benchmark",
                "success": True,
            }
        )
        if (idx + 1) % 20 == 0 or (idx + 1) == len(raw_eps):
            print(f"  [pusht cache] {idx+1}/{len(raw_eps)} episodes ({total_frames} frames)", flush=True)

    meta = {
        "source": str(pusht_dir),
        "source_type": "lerobot_pusht",
        "vision_backbone": backbone.backbone_name,
        "vision_backbone_params": backbone.parameter_count(),
        "vision_feat_dim": backbone.feat_dim,
        "image_size": backbone.image_size,
        "proprio_dim": int(episodes[0]["proprio_obs"].shape[1]),
        "action_dim": int(episodes[0]["action"].shape[1]),
        "goal_dim": int(goal_emb.shape[0]),
        "num_episodes": len(episodes),
        "total_frames": total_frames,
    }
    return episodes, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-type", choices=["g1_hdf5", "lerobot_pusht"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone", choices=["dinov2_small", "resnet18", "mobilenet_v3_small"], default="dinov2_small")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-episodes", type=int, default=80)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    backbone = FrozenVisionBackbone(args.backbone, image_size=args.image_size).to(args.device)
    print(
        f"[cache] Loaded frozen {args.backbone} ({backbone.parameter_count()/1e6:.2f}M params, "
        f"feat_dim={backbone.feat_dim}) on {args.device}",
        flush=True,
    )

    if args.source_type == "g1_hdf5":
        episodes, meta = extract_from_hdf5(args.input, backbone, args.batch_size, args.device)
    else:
        episodes, meta = extract_from_pusht(args.input, backbone, args.batch_size, args.device, args.max_episodes)

    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024)
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    meta["extract_seconds"] = round(elapsed, 2)
    meta["extract_fps"] = round(meta["total_frames"] / max(1e-6, elapsed), 1)
    meta["peak_vram_mb"] = round(peak_vram_mb, 1)

    torch.save({"episodes": episodes, "metadata": meta}, args.output)
    size_mb = args.output.stat().st_size / (1024 * 1024)
    meta["cache_size_mb"] = round(size_mb, 2)
    args.output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(
        f"[done] Cached {meta['total_frames']} frames ({meta['extract_fps']} FPS, peak VRAM {peak_vram_mb:.1f} MB, "
        f"file {size_mb:.2f} MB) -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
