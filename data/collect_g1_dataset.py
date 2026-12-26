#!/usr/bin/env python3
"""Stage 1 Self-Collected Unitree G1 Multi-Task Interaction Dataset Collector (HDF5).

Strictly enforces Prompt Section II.2 specifications:
  - HDF5 trajectory fields:
      * rgb_obs     : (T, 3, 128, 128) uint8
      * proprio_obs : (T, 72)          float32
      * action      : (T, 8)           float32
      * reward      : (T, 1)           float32
      * done        : (T, 1)           bool
  - Data Diversity Ratio (STRICTLY enforced):
      * 70% policy trajectories (clean + slight corrective jitter from visual-action policies)
      * 30% exploration & failure trajectories (Gaussian noise, random exploration, explicit
        collision/fall/wrong-skill trajectories with genuine negative physical rewards)
  - Stored under /home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1/g1_world_model_hdf5/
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
import yaml

from control.action_bridge import ActionResearchBridge
from envs.g1_stairs_bridge import G1StairsWorldEnv
from envs.g1_world_env import ACTION_DIM, G1WorldEnv
from language.encoder import LanguageEncoder

DATA_ROOT = Path(os.environ.get("UNITREE_DATA_ROOT", "/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1"))
TASKS_YAML = Path(__file__).resolve().parents[1] / "configs" / "tasks.yaml"


def collect_episode(
    task_name: str,
    task_id: int,
    instruction: str,
    goal_emb: np.ndarray,
    seed: int,
    traj_type: str,
    bridge: ActionResearchBridge,
) -> dict[str, Any]:
    """Run one real-physics MuJoCo episode and record (rgb, proprio, action, reward, done)."""
    rng = np.random.default_rng(seed + 777)

    if task_name == "stairs":
        env: Any = G1StairsWorldEnv(seed=seed, stair_levels=(1, 2, 3, 4, 4, 3, 2, 1))
        max_steps = 220 if traj_type == "policy" else 85
    else:
        env = G1WorldEnv(task_name=task_name, seed=seed, bridge=bridge)
        max_steps = {
            "enter_room": 90,
            "jump_obstacle": 80,
            "pick_cup": 100,
            "avoid_obstacle": 140,
            "wave_stand": 45,
        }.get(task_name, 90)

    obs, info = env.reset()
    rgbs = [obs["rgb_obs"]]
    props = [obs["proprio_obs"]]
    acts: list[np.ndarray] = []
    rews: list[float] = []
    dones: list[bool] = []

    success = False
    for step in range(max_steps):
        base_a = env.compute_teacher_action()
        if traj_type == "policy":
            # Small smooth corrective jitter on locomotion channels (never breaking triggers)
            noise = np.zeros(ACTION_DIM, dtype=np.float32)
            noise[:3] = rng.normal(0.0, 0.04, size=3).astype(np.float32)
            a = np.clip(base_a + noise, -1.0, 1.0).astype(np.float32)
        elif traj_type == "explore_noise":
            # High Gaussian exploration noise + occasional random turn/drift to expose recovery & boundaries
            noise = rng.normal(0.0, 0.42, size=ACTION_DIM).astype(np.float32)
            if task_name == "stairs" and step > 15:
                a = base_a.copy()
                a[5] = -1.0  # trigger perturbation noise in stairs env
                a[1:3] = rng.uniform(-0.8, 0.8, size=2).astype(np.float32)
            else:
                a = np.clip(base_a + noise, -1.0, 1.0).astype(np.float32)
        else:  # collision_fail: deliberate aggressive/wrong-heading exploration to learn physical danger
            if task_name == "stairs":
                a = np.array([0.5, 0.8, 0.8, 0.0, 0.0, -1.0, 0.0, 0.0], dtype=np.float32)
            else:
                # Deliberately drive aggressively toward walls/obstacles or random actions
                a = rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
                a[0] = float(rng.uniform(0.55, 1.0))
                a[4:8] = rng.uniform(-1.0, 0.2, size=4).astype(np.float32)

        next_obs, reward, done, info = env.step(a)
        acts.append(a)
        rews.append(float(reward))
        dones.append(bool(done))
        rgbs.append(next_obs["rgb_obs"])
        props.append(next_obs["proprio_obs"])
        success = bool(info.get("success", False))
        if done:
            break

    env.close()

    # Align arrays to length T = len(acts) + 1 (terminal action/reward padded with 0 for exact (T, ...) HDF5 spec)
    T = len(rgbs)
    act_arr = np.zeros((T, ACTION_DIM), dtype=np.float32)
    rew_arr = np.zeros((T, 1), dtype=np.float32)
    done_arr = np.zeros((T, 1), dtype=bool)
    if acts:
        act_arr[: len(acts)] = np.stack(acts, axis=0)
        rew_arr[: len(rews), 0] = np.asarray(rews, dtype=np.float32)
        done_arr[: len(dones), 0] = np.asarray(dones, dtype=bool)

    return {
        "rgb_obs": np.stack(rgbs, axis=0).astype(np.uint8),       # (T, 3, 128, 128)
        "proprio_obs": np.stack(props, axis=0).astype(np.float32),  # (T, 72)
        "action": act_arr,                                         # (T, 8)
        "reward": rew_arr,                                         # (T, 1)
        "done": done_arr,                                          # (T, 1)
        "task_name": task_name,
        "task_id": task_id,
        "instruction": instruction,
        "goal_emb": goal_emb.astype(np.float32),
        "trajectory_type": traj_type,
        "seed": int(seed),
        "success": success,
        "fallen": bool(info.get("fallen", False)),
        "collision_count": int(info.get("collision_count", 0)),
        "total_reward": float(sum(rews)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_ROOT / "g1_world_model_hdf5" / "g1_multitask_v1.h5",
    )
    parser.add_argument("--episodes-per-task", type=int, default=20, help="Must be >= 10 for exact 70/30 split")
    parser.add_argument("--stairs-episodes", type=int, default=10, help="Stairs episodes (70/30 split)")
    parser.add_argument("--base-seed", type=int, default=100)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tasks_cfg = yaml.safe_load(TASKS_YAML.read_text(encoding="utf-8"))["tasks"]
    lang_enc = LanguageEncoder(device="cpu")
    bridge = ActionResearchBridge()

    # Build exact 70% policy / 30% exploration+failure schedule across all 6 tasks
    schedule: list[tuple[str, int, str, int, str]] = []
    seed_cursor = args.base_seed
    for task_name, cfg in tasks_cfg.items():
        n_eps = args.stairs_episodes if task_name == "stairs" else args.episodes_per_task
        n_policy = int(round(0.70 * n_eps))
        n_explore = (n_eps - n_policy + 1) // 2
        n_fail = n_eps - n_policy - n_explore
        types = ["policy"] * n_policy + ["explore_noise"] * n_explore + ["collision_fail"] * n_fail
        protos = [cfg["default_instruction"], *cfg.get("prototypes", [])]
        for i, ttype in enumerate(types):
            inst = protos[i % len(protos)]
            schedule.append((task_name, int(cfg["id"]), inst, seed_cursor, ttype))
            seed_cursor += 1

    print(
        f"[collect] Collecting {len(schedule)} real-physics MuJoCo G1 episodes -> {args.output}",
        flush=True,
    )
    t0 = time.perf_counter()
    stats: dict[str, Any] = {
        "hdf5_path": str(args.output),
        "total_episodes": len(schedule),
        "total_frames": 0,
        "by_type": {"policy": 0, "explore_noise": 0, "collision_fail": 0},
        "by_task": {},
        "episodes": [],
    }

    with h5py.File(args.output, "w") as f:
        f.attrs["schema_version"] = "g1_wm_hdf5_v1"
        f.attrs["image_size"] = 128
        f.attrs["proprio_dim"] = 72
        f.attrs["action_dim"] = ACTION_DIM
        f.attrs["goal_dim"] = lang_enc.dim
        f.attrs["control_hz"] = 50.0
        f.attrs["decision_hz"] = 10.0

        for ep_idx, (task_name, task_id, inst, seed, ttype) in enumerate(schedule):
            goal_emb = lang_enc.encode(inst)
            ep = collect_episode(task_name, task_id, inst, goal_emb, seed, ttype, bridge)
            grp = f.create_group(f"ep_{ep_idx:06d}")
            grp.create_dataset("rgb_obs", data=ep["rgb_obs"], compression="gzip", compression_opts=1)
            grp.create_dataset("proprio_obs", data=ep["proprio_obs"])
            grp.create_dataset("action", data=ep["action"])
            grp.create_dataset("reward", data=ep["reward"])
            grp.create_dataset("done", data=ep["done"])
            grp.attrs["task_name"] = task_name
            grp.attrs["task_id"] = task_id
            grp.attrs["instruction"] = inst
            grp.attrs["goal_emb"] = ep["goal_emb"]
            grp.attrs["trajectory_type"] = ttype
            grp.attrs["seed"] = seed
            grp.attrs["success"] = ep["success"]
            grp.attrs["fallen"] = ep["fallen"]
            grp.attrs["collision_count"] = ep["collision_count"]
            grp.attrs["total_reward"] = ep["total_reward"]

            T = int(ep["rgb_obs"].shape[0])
            stats["total_frames"] += T
            stats["by_type"][ttype] += 1
            tstat = stats["by_task"].setdefault(
                task_name, {"episodes": 0, "policy_success": 0, "policy_total": 0, "frames": 0}
            )
            tstat["episodes"] += 1
            tstat["frames"] += T
            if ttype == "policy":
                tstat["policy_total"] += 1
                if ep["success"]:
                    tstat["policy_success"] += 1

            stats["episodes"].append(
                {
                    "id": f"ep_{ep_idx:06d}",
                    "task": task_name,
                    "type": ttype,
                    "frames": T,
                    "success": ep["success"],
                    "fallen": ep["fallen"],
                    "collisions": ep["collision_count"],
                    "reward": round(ep["total_reward"], 3),
                }
            )
            if (ep_idx + 1) % 10 == 0 or (ep_idx + 1) == len(schedule):
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{ep_idx+1:3d}/{len(schedule)}] {task_name:14s} ({ttype:14s}) T={T:3d} "
                    f"ok={ep['success']} fall={ep['fallen']} R={ep['total_reward']:6.2f} elapsed={elapsed:.1f}s",
                    flush=True,
                )

    stats["wall_seconds"] = round(time.perf_counter() - t0, 2)
    stats["policy_ratio"] = round(stats["by_type"]["policy"] / max(1, stats["total_episodes"]), 4)
    stats["explore_fail_ratio"] = round(
        (stats["by_type"]["explore_noise"] + stats["by_type"]["collision_fail"]) / max(1, stats["total_episodes"]), 4
    )
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(
        f"[done] Saved {stats['total_episodes']} episodes ({stats['total_frames']} frames) "
        f"policy={stats['policy_ratio']*100:.1f}% explore/fail={stats['explore_fail_ratio']*100:.1f}% "
        f"in {stats['wall_seconds']:.1f}s -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
