#!/usr/bin/env python3
"""10,000-step PPO Residual Whole-Body Balance & Task-Composition RL Trainer.

Trains a compact 87-D -> [256, 128] -> 15-D residual balance & transition controller
directly on top of `Action_research` locomotion teachers (`g1_flat_1.onnx` / `g1_run.onnx`)
using the exact 53-DoF Inspire FTP G1 inertia model (`g1_ftp_frames.xml`, 34.7577 kg).

Curriculum covers every composition challenge reported by the user:
  - Adult-speed straight walking (`0.85..1.30 m/s`)
  - Slalom pillar-avoidance sharp turns (`vx=0.45..0.90, vyaw=+-0.85`)
  - Crisp stop-and-align braking right before stairs / hurdle / cup pickup
  - Parallel arm-wave overlays while walking (`G1_Waving` momentum disturbances)
  - Brisk running (`1.10..1.50 m/s` on `g1_run.onnx`)
  - Random external lateral/fore-aft pushes (`25..75 N`) & friction randomization (`0.68..1.05`)

Outputs:
  - `checkpoints/rl_balance_composer_10k/policy.pt` (actor-critic + metadata)
  - `checkpoints/rl_balance_composer_10k/policy.onnx` (fast inference graph)
  - `checkpoints/rl_balance_composer_10k/training_metrics.json`
  - `results/runs/rl_balance_composer_10k/training_curves.png`
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.action_bridge import (
    DEFAULT_ACTION_ROOT,
    OnnxVelocityPolicy,
    compute_projected_gravity_wxyz,
    extract_yaw_wxyz,
    quat_apply_wxyz,
    quat_inv_wxyz,
)

SKILL_NAMES = ("stand", "walk", "run", "turn", "wave_walk")


def _build_ground_ftp_model(xml_path: str) -> mujoco.MjModel:
    """Load exact `g1_ftp_frames.xml` and attach an infinite flat ground plane via MjSpec (read-only XML)."""
    spec = mujoco.MjSpec.from_file(xml_path)
    # Remove any conflicting floor geom if already present, then add clean world floor plane
    has_plane = any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms)
    if not has_plane:
        g = spec.worldbody.add_geom()
        g.name = "rl_ground_plane"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [25.0, 25.0, 0.1]
        g.friction = [0.95, 0.005, 0.0001]
        g.contype = 1
        g.conaffinity = 1
    model = spec.compile()
    # Set exact elliptic-like high friction defaults consistent with Isaac Lab Newton config
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.impratio = 10.0
    model.opt.timestep = 0.004
    return model


class ResidualBalanceEnv:
    """Single MuJoCo Inspire FTP environment for residual balance & task-composition RL."""

    def __init__(self, cfg: dict[str, Any], seed: int = 0) -> None:
        self.cfg = cfg
        ecfg = cfg["env"]
        self.control_dt = float(ecfg["control_dt"])
        self.sim_dt = float(ecfg["sim_dt"])
        self.substeps = max(1, int(round(self.control_dt / self.sim_dt)))
        self.ep_steps = int(ecfg["episode_steps"])
        self.res_scale = float(ecfg["residual_scale"])
        self.adult_lo, self.adult_hi = map(float, ecfg["adult_speed_range"])
        self.push_prob = float(ecfg["push_prob_per_step"])
        self.push_lo, self.push_hi = map(float, ecfg["push_force_range_n"])
        self.mu_lo, self.mu_hi = map(float, ecfg["friction_range"])

        self.rng = np.random.default_rng(seed)
        self.model = _build_ground_ftp_model(str(cfg["model_xml"]))
        self.model.opt.timestep = self.sim_dt
        self.data = mujoco.MjData(self.model)

        action_root = Path(cfg.get("action_root", str(DEFAULT_ACTION_ROOT)))
        walk_deploy = action_root / "Action" / "legged_rl_lab" / "deploy" / "g1_deploy"
        run_deploy = action_root / "Action" / "G1_run" / "deploy" / "g1_deploy"
        self.flat_pol = OnnxVelocityPolicy(walk_deploy, config_name="g1_walk.yaml", model_name="g1_flat_1.onnx")
        self.run_pol = OnnxVelocityPolicy(run_deploy, config_name="g1_amp.yaml", model_name="g1_run.onnx")

        self.act_joints = self.model.actuator_trnid[:, 0].astype(np.int32)
        self.qi = self.model.jnt_qposadr[self.act_joints].astype(np.int32)
        self.vi = self.model.jnt_dofadr[self.act_joints].astype(np.int32)
        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "rl_ground_plane")

        self.default_q = np.asarray(self.flat_pol.default_qpos_mj, dtype=np.float64).copy()
        self.kp = np.asarray(self.flat_pol.kp_mj, dtype=np.float64).copy()
        self.kd = np.asarray(self.flat_pol.kd_mj, dtype=np.float64).copy()
        self.jlo = self.model.jnt_range[self.act_joints, 0].copy()
        self.jhi = self.model.jnt_range[self.act_joints, 1].copy()
        self.tlim = self.model.actuator_ctrlrange.copy()

        self.step_idx = 0
        self.seg_rem = 0
        self.skill_idx = 1
        self.cmd = np.zeros(3, dtype=np.float64)
        self.cmd_smooth = np.zeros(3, dtype=np.float64)
        self.prev_res = np.zeros(15, dtype=np.float64)
        self.push_rem = 0
        self.push_vec = np.zeros(3, dtype=np.float64)
        self.wave_phase = 0.0
        self.wave_side = 1.0

    def _sample_skill_segment(self) -> None:
        # Biased mixture covering ALL real composition scenarios (heavy on adult walk, turns, stops & arm overlays!)
        p = float(self.rng.random())
        if p < 0.30:
            # Adult straight walking
            self.skill_idx = 1
            self.cmd = np.array([
                self.rng.uniform(self.adult_lo, self.adult_hi),
                self.rng.uniform(-0.12, 0.12),
                self.rng.uniform(-0.22, 0.22),
            ], dtype=np.float64)
            self.seg_rem = int(self.rng.integers(45, 95))
        elif p < 0.52:
            # Slalom pillar avoidance turn
            self.skill_idx = 3
            self.cmd = np.array([
                self.rng.uniform(0.45, 0.90),
                self.rng.uniform(-0.22, 0.22),
                self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.35, 0.85),
            ], dtype=np.float64)
            self.seg_rem = int(self.rng.integers(30, 70))
        elif p < 0.72:
            # Crisp stop & settle (right before stairs / hurdle / cup grasp!)
            self.skill_idx = 0
            self.cmd = np.zeros(3, dtype=np.float64)
            self.seg_rem = int(self.rng.integers(30, 60))
        elif p < 0.88:
            # Walk + parallel arm wave overlay
            self.skill_idx = 4
            self.cmd = np.array([
                self.rng.uniform(0.45, 1.05),
                self.rng.uniform(-0.10, 0.10),
                self.rng.uniform(-0.20, 0.20),
            ], dtype=np.float64)
            self.wave_side = float(self.rng.choice([-1.0, 1.0]))
            self.seg_rem = int(self.rng.integers(45, 90))
        else:
            # Brisk run (g1_run.onnx)
            self.skill_idx = 2
            self.cmd = np.array([
                self.rng.uniform(1.05, 1.45),
                self.rng.uniform(-0.10, 0.10),
                self.rng.uniform(-0.20, 0.20),
            ], dtype=np.float64)
            self.seg_rem = int(self.rng.integers(35, 70))

    def _obs(self) -> np.ndarray:
        qw = np.asarray(self.data.qpos[3:7], dtype=np.float32)
        proj_g = compute_projected_gravity_wxyz(qw)
        ang_b = np.asarray(self.data.qvel[3:6], dtype=np.float32) * 0.25
        q_rel = (self.data.qpos[self.qi] - self.default_q).astype(np.float32)
        dq_s = (self.data.qvel[self.vi] * 0.05).astype(np.float32)
        oh = np.zeros(5, dtype=np.float32)
        oh[self.skill_idx] = 1.0
        obs = np.concatenate([
            proj_g,
            ang_b,
            self.cmd_smooth.astype(np.float32),
            oh,
            q_rel,
            dq_s,
            self.prev_res.astype(np.float32),
        ])
        return np.clip(obs, -10.0, 10.0)

    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, 0.785]
        yaw = float(self.rng.uniform(-0.2, 0.2))
        self.data.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
        self.data.qpos[self.qi] = self.default_q + self.rng.uniform(-0.02, 0.02, size=29)
        self.data.qvel[:] = 0.0
        if self.floor_gid >= 0:
            self.model.geom_friction[self.floor_gid, 0] = float(self.rng.uniform(self.mu_lo, self.mu_hi))
        self.flat_pol.reset()
        self.run_pol.reset()
        self.step_idx = 0
        self.prev_res[:] = 0.0
        self.push_rem = 0
        self.push_vec[:] = 0.0
        self.wave_phase = 0.0
        self._sample_skill_segment()
        self.cmd_smooth = self.cmd.copy()
        mujoco.mj_forward(self.model, self.data)
        return self._obs()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        res = act * self.res_scale

        if self.seg_rem <= 0:
            self._sample_skill_segment()
        self.seg_rem -= 1
        self.cmd_smooth = 0.78 * self.cmd_smooth + 0.22 * self.cmd

        qw = np.asarray(self.data.qpos[3:7], dtype=np.float32)
        ang_b = np.asarray(self.data.qvel[3:6], dtype=np.float32)
        qj = np.asarray(self.data.qpos[self.qi], dtype=np.float32)
        dqj = np.asarray(self.data.qvel[self.vi], dtype=np.float32)

        if self.skill_idx == 2:
            tgt = self.run_pol.compute_target_qpos_mj(qw, ang_b, qj, dqj, self.cmd_smooth.astype(np.float32)).astype(np.float64)
            kp = self.run_pol.kp_mj.astype(np.float64)
            kd = self.run_pol.kd_mj.astype(np.float64)
        else:
            # Mask arm obs during wave_walk so base locomotion teacher stays unperturbed
            pol_q = qj.copy()
            pol_dq = dqj.copy()
            if self.skill_idx == 4:
                pol_q[15:29] = self.default_q[15:29].astype(np.float32)
                pol_dq[15:29] = 0.0
            tgt = self.flat_pol.compute_target_qpos_mj(qw, ang_b, pol_q, pol_dq, self.cmd_smooth.astype(np.float32)).astype(np.float64)
            kp = self.kp
            kd = self.kd

        # Apply RL residual strictly on lower-body (0..11) + waist (12..14)
        tgt[0:15] += res

        # Parallel arm wave overlay during `wave_walk`
        if self.skill_idx == 4:
            self.wave_phase += self.control_dt * 6.0
            base_idx = 22 if self.wave_side > 0 else 15
            tgt[base_idx + 0] = -0.45
            tgt[base_idx + 1] = -0.35 * self.wave_side + 0.25 * self.wave_side * math.sin(self.wave_phase)
            tgt[base_idx + 3] = 0.65

        tgt = np.clip(tgt, self.jlo + 0.02, self.jhi - 0.02)

        # Random external disturbance pushes (simulating rough bumps & abrupt transitions)
        if self.push_rem <= 0 and float(self.rng.random()) < self.push_prob:
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            mag = float(self.rng.uniform(self.push_lo, self.push_hi))
            self.push_vec = np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0], dtype=np.float64)
            self.push_rem = int(self.rng.integers(5, 10))
        self.data.xfrc_applied[:] = 0.0
        if self.push_rem > 0:
            self.data.xfrc_applied[self.torso_id, 0:3] = self.push_vec
            self.push_rem -= 1

        for _ in range(self.substeps):
            q_cur = self.data.qpos[self.qi]
            dq_cur = self.data.qvel[self.vi]
            tau = kp * (tgt - q_cur) - kd * dq_cur
            self.data.ctrl[:] = np.clip(tau, self.tlim[:, 0], self.tlim[:, 1])
            mujoco.mj_step(self.model, self.data)

        self.step_idx += 1
        qw2 = np.asarray(self.data.qpos[3:7], dtype=np.float32)
        proj_g2 = compute_projected_gravity_wxyz(qw2)
        tilt = float(math.acos(float(np.clip(-proj_g2[2], -1.0, 1.0))))
        z_h = float(self.data.qpos[2])
        lin_b = quat_apply_wxyz(quat_inv_wxyz(qw2), np.asarray(self.data.qvel[0:3], dtype=np.float32))
        ang_b2 = np.asarray(self.data.qvel[3:6], dtype=np.float32)

        # Reward design: actively improve upright balance + adult velocity tracking with smooth residual!
        r_upright = math.exp(-(tilt * tilt) / 0.03)
        v_err = (float(lin_b[0]) - float(self.cmd_smooth[0])) ** 2 + (float(lin_b[1]) - float(self.cmd_smooth[1])) ** 2
        w_err = (float(ang_b2[2]) - float(self.cmd_smooth[2])) ** 2
        r_track = math.exp(-v_err / 0.20)
        r_yaw = math.exp(-w_err / 0.30)
        r_h = math.exp(-((z_h - 0.75) ** 2) / 0.015)
        r_ang = -0.05 * float(ang_b2[0] ** 2 + ang_b2[1] ** 2)
        r_res = -0.015 * float(np.sum(act * act))
        r_rate = -0.030 * float(np.sum((act - self.prev_res / max(1e-6, self.res_scale)) ** 2))
        r_stop = 0.0
        if self.skill_idx == 0:
            r_stop = 0.5 * math.exp(-float(lin_b[0] ** 2 + lin_b[1] ** 2) / 0.018)

        fallen = bool(z_h < 0.44 or tilt > 0.78 or not np.isfinite(z_h))
        timeout = bool(self.step_idx >= self.ep_steps)
        done = fallen or timeout
        reward = 1.6 * r_upright + 1.4 * r_track + 0.6 * r_yaw + 0.4 * r_h + r_ang + r_res + r_rate + r_stop + 0.2
        if fallen:
            reward -= 15.0

        info = {
            "tilt": tilt,
            "fallen": fallen,
            "timeout": timeout,
            "vel_err": math.sqrt(v_err),
            "vx": float(lin_b[0]),
            "cmd_vx": float(self.cmd_smooth[0]),
            "skill": SKILL_NAMES[self.skill_idx],
            "height": z_h,
        }
        self.prev_res = res.copy()
        obs = self.reset() if done else self._obs()
        return obs, float(reward), done, info


def evaluate_policy(cfg: dict[str, Any], ac: ResidualActorCritic | None, device: torch.device, num_episodes: int = 16, seed: int = 9999) -> dict[str, float]:
    """Deterministic zero-shot evaluation on held-out multi-transition push episodes."""
    env = ResidualBalanceEnv(cfg, seed=seed)
    tilts, verrs, rews = [], [], []
    falls = 0
    for ep in range(num_episodes):
        obs = env.reset()
        ep_r = 0.0
        for _ in range(int(cfg["env"]["episode_steps"])):
            if ac is None:
                a = np.zeros(int(cfg["network"]["act_dim"]), dtype=np.float32)
            else:
                with torch.no_grad():
                    a = ac.forward_mean(torch.as_tensor(obs[None], dtype=torch.float32, device=device))[0].cpu().numpy()
            obs, r, done, inf = env.step(a)
            ep_r += r
            tilts.append(inf["tilt"])
            verrs.append(inf["vel_err"])
            if done:
                if inf["fallen"]:
                    falls += 1
                break
        rews.append(ep_r)
    return {
        "episodes": num_episodes,
        "mean_ep_reward": round(float(np.mean(rews)), 2),
        "mean_tilt_deg": round(float(np.degrees(np.mean(tilts))), 3),
        "mean_vel_err": round(float(np.mean(verrs)), 4),
        "fall_rate": round(float(falls / num_episodes), 4),
    }


def _worker_fn(conn: Any, cfg: dict[str, Any], seed: int) -> None:
    env = ResidualBalanceEnv(cfg, seed=seed)
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            conn.send(env.reset())
        elif cmd == "step":
            conn.send(env.step(data))
        elif cmd == "close":
            conn.close()
            break


class ParallelBalanceVecEnv:
    def __init__(self, cfg: dict[str, Any], num_envs: int, base_seed: int) -> None:
        self.num_envs = int(num_envs)
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for i in range(self.num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker_fn, args=(child, cfg, base_seed + i * 101), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)

    def reset(self) -> np.ndarray:
        for c in self.conns:
            c.send(("reset", None))
        return np.stack([c.recv() for c in self.conns], axis=0)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        res = [c.recv() for c in self.conns]
        obs = np.stack([r[0] for r in res], axis=0)
        rew = np.array([r[1] for r in res], dtype=np.float32)
        done = np.array([r[2] for r in res], dtype=np.float32)
        infos = [r[3] for r in res]
        return obs, rew, done, infos

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)


class ResidualActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: list[int]) -> None:
        super().__init__()
        layers_a: list[nn.Module] = []
        layers_c: list[nn.Module] = []
        d_in = obs_dim
        for h in hidden:
            layers_a += [nn.Linear(d_in, h), nn.Tanh()]
            layers_c += [nn.Linear(d_in, h), nn.Tanh()]
            d_in = h
        layers_a.append(nn.Linear(d_in, act_dim))
        layers_c.append(nn.Linear(d_in, 1))
        self.actor = nn.Sequential(*layers_a)
        self.critic = nn.Sequential(*layers_c)
        # Initialize final actor layer near zero so initial RL policy starts smoothly at base ONNX teacher!
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), -2.2))

    def forward_mean(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs)
        std = torch.exp(self.log_std.clamp(-3.0, 0.2))
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        act = torch.tanh(raw)
        logp = (dist.log_prob(raw) - torch.log((1.0 - act.pow(2)).clamp_min(1e-6))).sum(dim=-1)
        val = self.critic(obs).squeeze(-1)
        return act, logp, val

    def evaluate(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        act_c = act.clamp(-0.999, 0.999)
        raw = torch.atanh(act_c)
        mean = self.actor(obs)
        std = torch.exp(self.log_std.clamp(-3.0, 0.2))
        dist = torch.distributions.Normal(mean, std)
        logp = (dist.log_prob(raw) - torch.log((1.0 - act_c.pow(2)).clamp_min(1e-6))).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = self.critic(obs).squeeze(-1)
        return logp, ent, val


class _OnnxExportWrapper(nn.Module):
    def __init__(self, ac: ResidualActorCritic) -> None:
        super().__init__()
        self.ac = ac

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.ac.forward_mean(obs)


def save_training_plot(history: list[dict[str, Any]], plot_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [h["vector_step"] for h in history]
    rew = [h["mean_reward"] for h in history]
    tilt = [h["mean_tilt_deg"] for h in history]
    vel_err = [h["mean_vel_err"] for h in history]
    fall_rate = [h["fall_rate"] * 100.0 for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=130)
    axes[0, 0].plot(steps, rew, color="#1f77b4", lw=2)
    axes[0, 0].set_title("Mean Step Reward (PPO Residual Balance)")
    axes[0, 0].set_xlabel("Vector Env Steps")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(steps, tilt, color="#d62728", lw=2)
    axes[0, 1].set_title("Mean Torso Tilt (deg)")
    axes[0, 1].set_xlabel("Vector Env Steps")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(steps, vel_err, color="#2ca02c", lw=2)
    axes[1, 0].set_title("Adult-Speed Velocity Tracking Error (m/s)")
    axes[1, 0].set_xlabel("Vector Env Steps")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(steps, fall_rate, color="#9467bd", lw=2)
    axes[1, 1].set_title("Fall Rate per Rollout (%)")
    axes[1, 1].set_xlabel("Vector Env Steps")
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle("G1 53-DoF Inspire FTP — 10,000-Step PPO Residual Balance & Composition RL", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "rl_balance_composer.yaml")
    parser.add_argument("--total-vector-steps", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.total_vector_steps is not None:
        cfg["ppo"]["total_vector_steps"] = int(args.total_vector_steps)
    if args.num_envs is not None:
        cfg["ppo"]["num_envs"] = int(args.num_envs)

    seed = int(cfg["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)

    pcfg = cfg["ppo"]
    ncfg = cfg["network"]
    num_envs = int(pcfg["num_envs"])
    rollout_steps = int(pcfg["rollout_steps"])
    total_vec_steps = int(pcfg["total_vector_steps"])
    num_updates = max(1, int(math.ceil(total_vec_steps / float(rollout_steps))))
    actual_vec_steps = num_updates * rollout_steps
    total_transitions = actual_vec_steps * num_envs

    device = torch.device(args.device)
    ac = ResidualActorCritic(int(ncfg["obs_dim"]), int(ncfg["act_dim"]), list(ncfg["hidden_sizes"])).to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=float(pcfg["lr"]))

    print(
        f"[PPO] Starting training: num_envs={num_envs}, rollout={rollout_steps}, "
        f"updates={num_updates}, vector_steps={actual_vec_steps}, total_transitions={total_transitions}, device={device}"
    )

    print(f"[PPO] Evaluating zero-residual baseline (pure Action_research ONNX on Inspire FTP)...")
    base_eval = evaluate_policy(cfg, None, device, num_episodes=16, seed=9999)
    print(f"[BASE EVAL] {base_eval}")

    vec = ParallelBalanceVecEnv(cfg, num_envs=num_envs, base_seed=seed)
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    try:
        obs_np = vec.reset()
        obs_buf = np.zeros((rollout_steps, num_envs, int(ncfg["obs_dim"])), dtype=np.float32)
        act_buf = np.zeros((rollout_steps, num_envs, int(ncfg["act_dim"])), dtype=np.float32)
        logp_buf = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        rew_buf = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        done_buf = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        val_buf = np.zeros((rollout_steps, num_envs), dtype=np.float32)

        for upd in range(1, num_updates + 1):
            tilts: list[float] = []
            verrs: list[float] = []
            falls = 0
            ep_done = 0

            for t in range(rollout_steps):
                obs_buf[t] = obs_np
                obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                with torch.no_grad():
                    a_t, lp_t, v_t = ac.sample(obs_t)
                a_np = a_t.cpu().numpy()
                act_buf[t] = a_np
                logp_buf[t] = lp_t.cpu().numpy()
                val_buf[t] = v_t.cpu().numpy()

                obs_np, rew_np, done_np, infos = vec.step(a_np)
                rew_buf[t] = rew_np
                done_buf[t] = done_np
                for inf in infos:
                    tilts.append(inf["tilt"])
                    verrs.append(inf["vel_err"])
                    if inf["fallen"]:
                        falls += 1
                    if inf["fallen"] or inf["timeout"]:
                        ep_done += 1

            # GAE(lambda)
            with torch.no_grad():
                last_val = ac.value(torch.as_tensor(obs_np, dtype=torch.float32, device=device)).cpu().numpy()
            gamma = float(pcfg["gamma"])
            lam = float(pcfg["gae_lambda"])
            adv = np.zeros_like(rew_buf)
            gae = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(rollout_steps)):
                nxt_v = last_val if t == rollout_steps - 1 else val_buf[t + 1]
                nonterm = 1.0 - done_buf[t]
                delta = rew_buf[t] + gamma * nxt_v * nonterm - val_buf[t]
                gae = delta + gamma * lam * nonterm * gae
                adv[t] = gae
            ret = adv + val_buf

            b_obs = torch.as_tensor(obs_buf.reshape(-1, int(ncfg["obs_dim"])), dtype=torch.float32, device=device)
            b_act = torch.as_tensor(act_buf.reshape(-1, int(ncfg["act_dim"])), dtype=torch.float32, device=device)
            b_lp = torch.as_tensor(logp_buf.reshape(-1), dtype=torch.float32, device=device)
            b_adv = torch.as_tensor(adv.reshape(-1), dtype=torch.float32, device=device)
            b_ret = torch.as_tensor(ret.reshape(-1), dtype=torch.float32, device=device)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            n_tot = b_obs.shape[0]
            mb = int(pcfg["minibatch_size"])
            clip_r = float(pcfg["clip_ratio"])
            v_coef = float(pcfg["value_coef"])
            e_coef = float(pcfg["entropy_coef"])
            max_gn = float(pcfg["max_grad_norm"])

            p_losses, v_losses, kls = [], [], []
            for _ in range(int(pcfg["epochs"])):
                idx = torch.randperm(n_tot, device=device)
                for s in range(0, n_tot, mb):
                    j = idx[s : s + mb]
                    lp, ent, v = ac.evaluate(b_obs[j], b_act[j])
                    ratio = torch.exp((lp - b_lp[j]).clamp(-10.0, 10.0))
                    pg1 = ratio * b_adv[j]
                    pg2 = torch.clamp(ratio, 1.0 - clip_r, 1.0 + clip_r) * b_adv[j]
                    p_loss = -torch.min(pg1, pg2).mean()
                    v_loss = 0.5 * (v - b_ret[j]).pow(2).mean()
                    loss = p_loss + v_coef * v_loss - e_coef * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(ac.parameters(), max_gn)
                    opt.step()
                    p_losses.append(float(p_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    kls.append(float((b_lp[j] - lp).mean().item()))

            vec_step_now = upd * rollout_steps
            rec = {
                "update": upd,
                "vector_step": vec_step_now,
                "total_transitions": vec_step_now * num_envs,
                "mean_reward": round(float(rew_buf.mean()), 4),
                "mean_tilt_deg": round(float(np.degrees(np.mean(tilts))), 3),
                "mean_vel_err": round(float(np.mean(verrs)), 4),
                "fall_rate": round(float(falls / max(1, ep_done)), 4),
                "falls": int(falls),
                "episodes_done": int(ep_done),
                "policy_loss": round(float(np.mean(p_losses)), 5),
                "value_loss": round(float(np.mean(v_losses)), 5),
                "approx_kl": round(float(np.mean(kls)), 5),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            history.append(rec)
            if upd == 1 or upd % 10 == 0 or upd == num_updates:
                print(
                    f"[PPO {upd:3d}/{num_updates}] vec={vec_step_now:5d} trans={rec['total_transitions']:6d} "
                    f"rew={rec['mean_reward']:.3f} tilt={rec['mean_tilt_deg']:.2f}deg "
                    f"verr={rec['mean_vel_err']:.3f} fall={rec['fall_rate']*100:4.1f}% "
                    f"kl={rec['approx_kl']:.4f} t={rec['elapsed_s']:.1f}s",
                    flush=True,
                )
    finally:
        vec.close()

    out_dir = ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_pt = out_dir / "policy.pt"
    torch.save(
        {
            "state_dict": ac.state_dict(),
            "obs_dim": int(ncfg["obs_dim"]),
            "act_dim": int(ncfg["act_dim"]),
            "hidden_sizes": list(ncfg["hidden_sizes"]),
            "residual_scale": float(cfg["env"]["residual_scale"]),
            "vector_steps": actual_vec_steps,
            "total_transitions": total_transitions,
            "num_envs": num_envs,
            "skill_names": list(SKILL_NAMES),
        },
        ckpt_pt,
    )

    # Export clean ONNX graph for zero-overhead inference
    ckpt_onnx = out_dir / "policy.onnx"
    ac_cpu = ResidualActorCritic(int(ncfg["obs_dim"]), int(ncfg["act_dim"]), list(ncfg["hidden_sizes"])).eval()
    ac_cpu.load_state_dict({k: v.cpu() for k, v in ac.state_dict().items()})
    wrap = _OnnxExportWrapper(ac_cpu).eval()
    dummy = torch.zeros(1, int(ncfg["obs_dim"]), dtype=torch.float32)
    try:
        torch.onnx.export(
            wrap,
            dummy,
            str(ckpt_onnx),
            input_names=["obs"],
            output_names=["residual_action"],
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            wrap,
            dummy,
            str(ckpt_onnx),
            input_names=["obs"],
            output_names=["residual_action"],
            opset_version=17,
        )

    ppo_eval = evaluate_policy(cfg, ac.eval(), device, num_episodes=16, seed=9999)
    print(f"[PPO  EVAL] {ppo_eval}")

    summary = {
        "vector_steps": actual_vec_steps,
        "total_transitions": total_transitions,
        "num_envs": num_envs,
        "num_updates": num_updates,
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "baseline_eval": base_eval,
        "ppo_eval": ppo_eval,
        "initial_mean_reward": history[0]["mean_reward"],
        "final_mean_reward": history[-1]["mean_reward"],
        "initial_tilt_deg": history[0]["mean_tilt_deg"],
        "final_tilt_deg": history[-1]["mean_tilt_deg"],
        "initial_vel_err": history[0]["mean_vel_err"],
        "final_vel_err": history[-1]["mean_vel_err"],
        "initial_fall_rate": history[0]["fall_rate"],
        "final_fall_rate": history[-1]["fall_rate"],
        "history": history,
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_training_plot(history, ROOT / cfg["output"]["plot_path"])
    print(f"[PPO DONE] Saved {ckpt_pt}, {ckpt_onnx}, and {cfg['output']['plot_path']} in {summary['wall_time_s']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
