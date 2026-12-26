#!/usr/bin/env python3
"""Download open-source benchmark dataset & pretrained lightweight vision/language models
into /home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1/.

Downloads:
  1. facebook/dinov2-small           -> <data_root>/pretrained_models/dinov2-small
  2. BAAI/bge-small-zh-v1.5          -> <data_root>/pretrained_models/bge-small-zh-v1.5
  3. torchvision resnet18 & mobilenet_v3_small -> <data_root>/pretrained_models/torch_cache
  4. lerobot/pusht (open-source visual control benchmark) -> <data_root>/external_benchmarks/lerobot_pusht
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DATA_ROOT = Path(os.environ.get("UNITREE_DATA_ROOT", "/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1"))


def download_hf_repo(repo_id: str, local_dir: Path, repo_type: str = "model", allow_patterns=None) -> dict:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {repo_type}:{repo_id} -> {local_dir}", flush=True)
    path = snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
    )
    files = [p for p in Path(path).rglob("*") if p.is_file() and ".cache" not in p.parts]
    total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    print(f"[done] {repo_id}: {len(files)} files, {total_mb:.1f} MB", flush=True)
    return {"repo_id": repo_id, "local_dir": str(local_dir), "num_files": len(files), "size_mb": round(total_mb, 2)}


def download_torchvision_backbones(torch_cache: Path) -> list[dict]:
    import torch
    import torchvision.models as tv

    torch_cache.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(torch_cache)
    torch.hub.set_dir(str(torch_cache))
    records = []
    for name, fn, weights in [
        ("resnet18", tv.resnet18, tv.ResNet18_Weights.DEFAULT),
        ("mobilenet_v3_small", tv.mobilenet_v3_small, tv.MobileNet_V3_Small_Weights.DEFAULT),
    ]:
        print(f"[download] torchvision:{name} -> {torch_cache}", flush=True)
        m = fn(weights=weights)
        n_params = sum(p.numel() for p in m.parameters())
        print(f"[done] torchvision:{name}: {n_params/1e6:.2f}M params", flush=True)
        records.append({"name": name, "params": n_params, "cache_dir": str(torch_cache)})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--skip-pusht", action="store_true")
    parser.add_argument("--skip-torchvision", action="store_true")
    args = parser.parse_args()

    pretrained_dir = args.data_root / "pretrained_models"
    benchmark_dir = args.data_root / "external_benchmarks"
    manifest = {"data_root": str(args.data_root), "downloads": []}

    # 1. DINOv2-small (Prompt recommended frozen visual backbone, 22.06M)
    manifest["downloads"].append(
        download_hf_repo(
            "facebook/dinov2-small",
            pretrained_dir / "dinov2-small",
            repo_type="model",
            allow_patterns=["*.json", "*.safetensors", "*.bin", "README.md"],
        )
    )

    # 2. BAAI/bge-small-zh-v1.5 (lightweight bilingual Chinese/English semantic encoder, 24M)
    manifest["downloads"].append(
        download_hf_repo(
            "BAAI/bge-small-zh-v1.5",
            pretrained_dir / "bge-small-zh-v1.5",
            repo_type="model",
            allow_patterns=["*.json", "*.safetensors", "vocab.txt", "*.txt", "README.md"],
        )
    )

    # 3. Torchvision lightweight backbones (ResNet-18, MobileNetV3-Small)
    if not args.skip_torchvision:
        manifest["torchvision"] = download_torchvision_backbones(pretrained_dir / "torch_cache")

    # 4. Open-source visual control benchmark dataset (LeRobot PushT: RGB + proprio + action + reward + done)
    if not args.skip_pusht:
        manifest["downloads"].append(
            download_hf_repo(
                "lerobot/pusht",
                benchmark_dir / "lerobot_pusht",
                repo_type="dataset",
            )
        )

    manifest_path = args.data_root / "decision_making_assets_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[manifest] wrote {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
