#!/usr/bin/env python3
"""Closed-Loop Replay / DAgger Refinement Collector (Disjoint Training Seeds Only).

Rolls out the current World Model Brain in closed loop on training seeds (600..659,
strictly disjoint from held-out eval seeds >= 2000) to visit real off-center closed-loop
states (near doorframes, pillars, hurdles, and tables), records corrective recovery
transitions and frozen 5-region Spatial Pyramid DINOv2 features, and appends them to
the base feature cache for fast <2GB VRAM fine-tuning.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from control.action_bridge import ActionResearchBridge
from data.extract_features import encode_rgb_sequence
from envs.g1_world_env import ACTION_DIM, G1WorldEnv
from eval import load_world_model_checkpoint
from language.encoder import LanguageEncoder
from models.vision_backbone import FrozenVisionBackbone

DATA_ROOT = Path(os.environ.get("UNITREE_DATA_ROOT", "/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1"))
TASKS_YAML = Path(__file__).resolve().parents[1] / "configs" / "tasks.yaml"


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--episodes-per-task", type=int, default=18)
    parser.add_argument("--base-seed", type=int, default=600)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, stats, _, _ = load_world_model_checkpoint(args.checkpoint, device=device, attach_vision=True)
    p_mean = stats.proprio_mean.to(device)
    p_std = stats.proprio_std.to(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    backbone = model.vision_backbone
    assert isinstance(backbone, FrozenVisionBackbone)
    lang_enc = LanguageEncoder(device="cpu")
    bridge = ActionResearchBridge()
    tasks_cfg = yaml.safe_load(TASKS_YAML.read_text(encoding="utf-8"))["tasks"]

    target_tasks = ["enter_room", "jump_obstacle", "avoid_obstacle", "pick_cup"]
    new_episodes: list[dict[str, Any]] = []
    seed_cur = args.base_seed
    t0 = time.perf_counter()

    for task_name in target_tasks:
        cfg = tasks_cfg[task_name]
        task_id = int(cfg["id"])
        protos = [cfg["default_instruction"], *cfg.get("prototypes", [])]
        max_steps = {"enter_room": 85, "jump_obstacle": 75, "avoid_obstacle": 145, "pick_cup": 95}[task_name]

        for i in range(args.episodes_per_task):
            inst = protos[i % len(protos)]
            goal_emb = lang_enc.encode(inst)
            g_t = torch.from_numpy(goal_emb).unsqueeze(0).to(device)
            env = G1WorldEnv(task_name=task_name, seed=seed_cur, bridge=bridge)
            obs, info = env.reset()

            # DAgger beta schedule: mix learned World Model actions with corrective teacher
            # so visited states cover true closed-loop drift while actions teach recovery!
            beta = 0.55 if (i % 2 == 0) else 0.25
            rng = np.random.default_rng(seed_cur + 99)

            rgbs = [obs["rgb_obs"]]
            props = [obs["proprio_obs"]]
            acts: list[np.ndarray] = []
            rews: list[float] = []
            dones: list[bool] = []

            for step in range(max_steps):
                a_teacher = env.compute_teacher_action()
                rgb_t = torch.from_numpy(obs["rgb_obs"]).unsqueeze(0).to(device)
                prop_t = ((torch.from_numpy(obs["proprio_obs"]).to(device) - p_mean) / p_std).unsqueeze(0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z = model.encode_raw(rgb_t, prop_t)
                    gl, fg, fb = model.encode_goal(g_t)
                    a_prior, _ = model.prior_head(model.modulate_latent(z, fg, fb), gl)
                a_model = a_prior[0].float().cpu().numpy()

                # Execute mixed action in environment (real dynamics transition!)
                if rng.random() < beta:
                    a_exec = a_teacher
                else:
                    # Slight recovery blend so trajectory explores realistic drift & correction
                    a_exec = np.clip(0.55 * a_model + 0.45 * a_teacher, -1.0, 1.0).astype(np.float32)

                next_obs, reward, done, info = env.step(a_exec)
                # Store the executed action + real transition reward for exact dynamics consistency!
                acts.append(a_exec)
                rews.append(float(reward))
                dones.append(bool(done))
                rgbs.append(next_obs["rgb_obs"])
                props.append(next_obs["proprio_obs"])
                obs = next_obs
                if done:
                    break
            env.close()

            T = len(rgbs)
            rgb_arr = np.stack(rgbs, axis=0).astype(np.uint8)
            vfeat = encode_rgb_sequence(backbone, rgb_arr, batch_size=128, device=str(device))
            act_arr = np.zeros((T, ACTION_DIM), dtype=np.float32)
            rew_arr = np.zeros((T, 1), dtype=np.float32)
            done_arr = np.zeros((T, 1), dtype=bool)
            if acts:
                act_arr[: len(acts)] = np.stack(acts, axis=0)
                rew_arr[: len(rews), 0] = np.asarray(rews, dtype=np.float32)
                done_arr[: len(dones), 0] = np.asarray(dones, dtype=bool)

            new_episodes.append(
                {
                    "episode_id": f"dagger_{task_name}_{seed_cur}",
                    "vision_feat": vfeat,
                    "proprio_obs": torch.from_numpy(np.stack(props, axis=0).astype(np.float32)),
                    "action": torch.from_numpy(act_arr),
                    "reward": torch.from_numpy(rew_arr),
                    "done": torch.from_numpy(done_arr),
                    "goal_emb": torch.from_numpy(goal_emb.astype(np.float32)),
                    "task_id": task_id,
                    "task_name": task_name,
                    "instruction": inst,
                    "trajectory_type": "dagger_online",
                    "success": bool(info.get("success", False)),
                }
            )
            seed_cur += 1
        print(f"  [dagger] collected {args.episodes_per_task} closed-loop episodes for {task_name} ({time.perf_counter()-t0:.1f}s)", flush=True)

    payload = torch.load(args.base_cache, map_location="cpu", weights_only=False)
    merged_eps = list(payload["episodes"]) + new_episodes
    meta = dict(payload["metadata"])
    meta["num_episodes"] = len(merged_eps)
    meta["total_frames"] = sum(int(e["proprio_obs"].shape[0]) for e in merged_eps)
    meta["dagger_episodes_added"] = len(new_episodes)
    args.output_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"episodes": merged_eps, "metadata": meta}, args.output_cache)
    print(f"[done] Merged {len(merged_eps)} episodes ({meta['total_frames']} frames) -> {args.output_cache}", flush=True)


if __name__ == "__main__":
    main()
