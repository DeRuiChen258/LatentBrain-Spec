"""Real-physics Unitree G1 Stairs Ascent & Descent Environment wrapping
Action_research/WBC/Whole_body_control (`AlternatingStairs` + `InverseDynamics` QP).

Attaches the identical 128x128 egocentric head camera on `torso_link` and exposes the
exact same `(rgb_obs, proprio_obs, action, reward, done, info)` interface as `G1WorldEnv`
so the World Model Brain trains on and executes genuine physical stair climbing & descent!
"""
from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from control.action_bridge import compute_projected_gravity_wxyz, extract_yaw_wxyz, quat_apply_wxyz, quat_inv_wxyz
from control.visual_bridge import HEAD_CAMERA_OFFSET_TORSO_M

ACTION_DIM = 8
PROPRIO_DIM = 72
IMAGE_SIZE = 128

DEFAULT_WBC_ROOT = Path(
    os.environ.get(
        "ACTION_RESEARCH_ROOT",
        "/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Action_research",
    )
) / "WBC" / "Whole_body_control"


class G1StairsWorldEnv:
    """Wraps WBC Whole_body_control AlternatingStairs with ego RGB-D & World Model action gating."""

    def __init__(
        self,
        seed: int = 42,
        wbc_root: str | Path | None = None,
        stair_levels: tuple[int, ...] = (1, 2, 3, 4, 4, 3, 2, 1),
        stair_height: float = 0.15,
        decision_hz: float = 10.0,
        image_size: int = IMAGE_SIZE,
        render_track: bool = False,
        track_size: tuple[int, int] = (480, 640),
    ) -> None:
        self.task_name = "stairs"
        self.seed = int(seed)
        self.wbc_root = Path(wbc_root) if wbc_root is not None else DEFAULT_WBC_ROOT
        self.decision_hz = float(decision_hz)
        self.image_size = int(image_size)
        self.render_track = bool(render_track)
        self.track_size = track_size
        self.stair_levels = tuple(stair_levels)
        self.stair_height = float(stair_height)

        wbc_src = str(self.wbc_root / "src")
        if wbc_src not in sys.path:
            sys.path.insert(0, wbc_src)

        from g1_wbc.alternating_stairs import AlternatingStairs
        from g1_wbc.robot import Policy, Robot
        from g1_wbc.terrain import add_terrain

        cfg = yaml.safe_load((self.wbc_root / "configs" / "complex_terrain.yaml").read_text(encoding="utf-8"))
        cfg = copy.deepcopy(cfg)
        cfg["terrain"]["stair_levels"] = list(self.stair_levels)
        cfg["terrain"]["stair_height"] = self.stair_height
        cfg["terrain"]["bypass"] = False
        cfg["terrain"]["course_order"] = ["stairs"]
        cfg["alternating_stairs"]["collect_on_ground"] = True
        self.cfg = cfg

        # Build robot with ego head camera injected on torso_link before compile
        self.policy = Policy()
        self.robot = self._build_robot_with_ego_camera(cfg, seed)
        self.policy.bind(self.robot)
        self.stairs_ctrl = AlternatingStairs(self.robot, self.policy, 1.0, "terrain", cfg["terrain"]["friction"])

        self.model = self.robot.model
        self.data = self.robot.data
        self.sim_dt = float(self.robot.dt)  # 0.005 s (200 Hz)
        self.substeps_per_decision = max(1, int(round((1.0 / self.decision_hz) / self.sim_dt)))

        self.ego_renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        self.ego_depth_renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        self.ego_depth_renderer.enable_depth_rendering()
        self.track_renderer = (
            mujoco.Renderer(self.model, height=track_size[0], width=track_size[1])
            if self.render_track
            else None
        )

        self.stair_start_x = min(a for n, a, _ in self.robot.sections if n.startswith("stairs_"))
        self.stair_end_x = max(b for n, _, b in self.robot.sections if n.startswith("stairs_"))
        self.peak_stair_z = max(self.stair_levels) * self.stair_height

        self.sim_index = 0
        self.max_pelvis_z = 0.0
        self.reached_peak = False
        self.descended_after_peak = False
        self.stair_skill_engaged = False
        self._prev_x = 0.0
        self._start_pelvis_z = 0.0

    def _build_robot_with_ego_camera(self, cfg: dict[str, Any], seed: int):
        from g1_wbc.robot import DEPLOY, Robot
        from g1_wbc.terrain import Surface, add_terrain

        robot = object.__new__(Robot)
        robot.configuration = cfg
        spec = mujoco.MjSpec.from_file(str(DEPLOY / "assets/scene_29dof.xml"))
        robot.finish, robot.sections = add_terrain(spec, "stairs", cfg["terrain"], seed)

        # Attach ego_camera on torso_link matching G1WorldEnv
        torso = spec.body("torso_link")
        pitch = math.radians(22.0)
        cp, sp = math.cos(pitch), math.sin(pitch)
        torso.add_camera(
            name="ego_camera",
            pos=HEAD_CAMERA_OFFSET_TORSO_M.tolist(),
            xyaxes=[0.0, -1.0, 0.0, sp, 0.0, cp],
            fovy=65.0,
        )

        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
        model = robot.model = spec.compile()
        model.opt.timestep = cfg["physics_dt"]
        robot.dt = model.opt.timestep
        robot.data = mujoco.MjData(model)
        robot.surface = Surface(model, robot.data)
        robot.joints = model.actuator_trnid[:, 0]
        robot.qi = model.jnt_qposadr[robot.joints]
        robot.vi = model.jnt_dofadr[robot.joints]
        robot.names = [model.joint(int(i)).name for i in robot.joints]
        robot.feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        robot.root = model.body("pelvis").id
        robot.torso = model.body("torso_link").id
        robot.mass = model.body_mass.sum()
        robot.joint_limits = model.jnt_range[robot.joints]
        robot.motor_limits = model.actuator_ctrlrange.copy()
        robot.velocity_limits = np.array([20.0 if "knee" in n or "hip" in n else 25.0 for n in robot.names])
        return robot

    def reset(self, randomize_pose: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        from g1_wbc.alternating_stairs import AlternatingStairs

        self.robot.reset(self.stairs_ctrl.nominal, self.stairs_ctrl.initial_height)
        self.stairs_ctrl = AlternatingStairs(self.robot, self.policy, 1.0, "terrain", self.cfg["terrain"]["friction"])
        self.sim_index = 0
        self._start_pelvis_z = float(self.data.qpos[2])
        self.max_pelvis_z = self._start_pelvis_z
        self.reached_peak = False
        self.descended_after_peak = False
        self.stair_skill_engaged = False
        self._prev_x = float(self.data.qpos[0])
        return self.get_observation(), self.get_info()

    def close(self) -> None:
        for r in (self.ego_renderer, self.ego_depth_renderer, self.track_renderer):
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass

    def _scene_opt(self) -> mujoco.MjvOption:
        opt = mujoco.MjvOption()
        opt.geomgroup[3:5] = 1
        return opt

    def render_ego_rgb(self) -> np.ndarray:
        self.ego_renderer.update_scene(self.data, camera="ego_camera", scene_option=self._scene_opt())
        rgb_hwc = self.ego_renderer.render()
        return np.ascontiguousarray(np.transpose(rgb_hwc, (2, 0, 1)), dtype=np.uint8)

    def render_ego_depth(self) -> np.ndarray:
        self.ego_depth_renderer.update_scene(self.data, camera="ego_camera", scene_option=self._scene_opt())
        return np.ascontiguousarray(self.ego_depth_renderer.render(), dtype=np.float32)

    def render_track_rgb(self) -> np.ndarray | None:
        if self.track_renderer is None:
            return None
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [float(self.data.qpos[0]) + 0.3, float(self.data.qpos[1]), float(self.data.qpos[2])]
        cam.distance = 3.2
        cam.azimuth = 128.0
        cam.elevation = -16.0
        self.track_renderer.update_scene(self.data, camera=cam, scene_option=self._scene_opt())
        return np.ascontiguousarray(self.track_renderer.render(), dtype=np.uint8)

    def get_proprio(self) -> np.ndarray:
        qpos_j = self.data.qpos[self.robot.qi].astype(np.float32)
        qvel_j = self.data.qvel[self.robot.vi].astype(np.float32)
        quat_wxyz = self.data.qpos[3:7].astype(np.float32)
        proj_g = compute_projected_gravity_wxyz(quat_wxyz)
        ang_vel_b = self.data.qvel[3:6].astype(np.float32)
        lin_vel_b = quat_apply_wxyz(quat_inv_wxyz(quat_wxyz), self.data.qvel[0:3].astype(np.float32))
        base_z = np.array([float(self.data.qpos[2])], dtype=np.float32)
        state = self.robot.read()
        foot_c = state.touch.astype(np.float32)
        ee_stat = np.array([0.0, 1.0 if self.stair_skill_engaged else 0.0], dtype=np.float32)
        return np.concatenate([qpos_j, qvel_j, proj_g, ang_vel_b, lin_vel_b, base_z, foot_c, ee_stat]).astype(
            np.float32
        )

    def get_observation(self) -> dict[str, np.ndarray]:
        return {"rgb_obs": self.render_ego_rgb(), "proprio_obs": self.get_proprio()}

    def _tilt_rad(self) -> float:
        pg = compute_projected_gravity_wxyz(self.data.qpos[3:7])
        return float(math.acos(np.clip(-float(pg[2]), -1.0, 1.0)))

    def _has_fallen(self) -> bool:
        ground_z = float(self.robot.surface.sample(float(self.data.qpos[0]), float(self.data.qpos[1]))[0])
        rel_z = float(self.data.qpos[2]) - ground_z
        return bool(rel_z < 0.35 or self._tilt_rad() > 0.78)

    def step(
        self, action_8d: np.ndarray, record_frames: list[np.ndarray] | None = None
    ) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        a = np.clip(np.asarray(action_8d, dtype=np.float32).reshape(ACTION_DIM), -1.0, 1.0)
        # World Model engages AlternatingStairs when stair trigger > 0.35 or forward walk > 0.15
        engaged = bool(a[5] > 0.35 or a[0] > 0.15)
        if engaged:
            self.stair_skill_engaged = True

        # Optional perturbation injected during 30% noisy exploration data collection
        noise_scale = float(np.clip(abs(a[1]) + abs(a[2]), 0.0, 1.0)) if a[5] < -0.5 else 0.0

        for k in range(self.substeps_per_decision):
            state = self.robot.read()
            if self.stair_skill_engaged:
                # AlternatingStairs.step() computes & applies WBC QP torque directly to self.robot.
                self.stairs_ctrl.step(state, self.sim_index)
                if noise_scale > 0.0:
                    pert = np.random.default_rng(self.seed + self.sim_index).normal(
                        0.0, 12.0 * noise_scale, size=self.data.ctrl.shape
                    )
                    self.robot.apply(self.data.ctrl + pert)
            else:
                # Hold balanced standing posture on flat floor until Brain activates stair skill
                q = self.data.qpos[self.robot.qi]
                dq = self.data.qvel[self.robot.vi]
                torque = 120.0 * (self.stairs_ctrl.nominal - q) - 6.0 * dq
                self.robot.apply(torque)
            mujoco.mj_step(self.model, self.data)
            self.sim_index += 1

            pz = float(self.data.qpos[2])
            if pz > self.max_pelvis_z:
                self.max_pelvis_z = pz
            if pz >= self._start_pelvis_z + self.peak_stair_z - 0.16:
                self.reached_peak = True
            if self.reached_peak and float(self.data.qpos[0]) > self.stair_end_x + 0.10 and pz < self._start_pelvis_z + 0.15:
                self.descended_after_peak = True

            if record_frames is not None and self.track_renderer is not None and (k % 8 == 0):
                frame = self.render_track_rgb()
                if frame is not None:
                    record_frames.append(frame)
            if self._has_fallen():
                break

        cur_x = float(self.data.qpos[0])
        dx = cur_x - self._prev_x
        self._prev_x = cur_x
        fallen = self._has_fallen()
        reward = 4.0 * dx - 0.2 * self._tilt_rad() + (0.2 if self.stair_skill_engaged else -0.05)
        if fallen:
            reward -= 5.0

        success = bool(
            not fallen
            and self.reached_peak
            and self.descended_after_peak
            and float(self.data.time) >= self.stairs_ctrl.end_time - 1.2
        )
        if success:
            reward += 6.0
        done = bool(fallen or success)
        info = self.get_info()
        info["success"] = success
        info["reward"] = float(reward)
        return self.get_observation(), float(reward), done, info

    def get_info(self) -> dict[str, Any]:
        return {
            "task_name": "stairs",
            "seed": self.seed,
            "sim_time_s": round(float(self.data.time), 4),
            "pelvis_pos": self.data.qpos[:3].astype(np.float32).tolist(),
            "yaw_rad": round(extract_yaw_wxyz(self.data.qpos[3:7]), 4),
            "tilt_rad": round(self._tilt_rad(), 4),
            "fallen": self._has_fallen(),
            "collision_count": 0,
            "max_pelvis_z_m": round(self.max_pelvis_z, 4),
            "peak_stair_z_m": round(self.peak_stair_z, 4),
            "reached_peak": self.reached_peak,
            "descended_after_peak": self.descended_after_peak,
            "stair_end_x_m": round(self.stair_end_x, 4),
            "active_skill": "stairs" if self.stair_skill_engaged else "stand",
        }

    def compute_teacher_action(self) -> np.ndarray:
        a = np.zeros(ACTION_DIM, dtype=np.float32)
        a[0] = 0.45
        a[5] = 1.0  # Activate AlternatingStairs WBC
        return a
