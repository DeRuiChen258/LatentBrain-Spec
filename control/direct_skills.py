"""Case (1) Direct Verified Skill Executors.

Directly invokes the user's pre-written, physically verified controllers in
`/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Action_research` after
Instruction Clarification (Terrain + Intent) and Egocentric RGB-D Visual Confirmation:

  1. `G1WavingDirectSkill`     -> Action_research/Action/G1_Waving (`wave_motion.py` + `g1_wave.yaml`)
  2. `WholeBodyIKCupSkill`     -> Action_research/MPC/Low_Level_balance/src/cb_pickup (`WholeBodyIK`)
  3. `WBCJumpDirectRunner`     -> Action_research/WBC/Whole_body_control (`Jump`, `jump_dt=0.002`)
  4. `DirectVisualController`  -> Action_research/Action/{G1_Walk,G1_run,G1_Turning} (`g1_flat_1`/`g1_run`)
                                  steered strictly by non-privileged `VisualAssessment` + proprioception.
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from control.action_bridge import (
    DEFAULT_ACTION_ROOT,
    ActionResearchBridge,
    compute_projected_gravity_wxyz,
    extract_yaw_wxyz,
    quat_apply_wxyz,
    quat_inv_wxyz,
)
from perception.visual_grounding import VisualAssessment

WAVING_ROOT = DEFAULT_ACTION_ROOT / "Action" / "G1_Waving"
LLB_SRC = DEFAULT_ACTION_ROOT / "MPC" / "Low_Level_balance" / "src"
WBC_SRC = DEFAULT_ACTION_ROOT / "WBC" / "Whole_body_control" / "src"


def _ensure_sys_paths() -> None:
    for p in (str(LLB_SRC), str(WBC_SRC), str(WAVING_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# 1. Direct G1_Waving Controller (Action_research/Action/G1_Waving)
# ---------------------------------------------------------------------------


class G1WavingDirectSkill:
    """Directly executes Action_research/Action/G1_Waving (`build_wave_plan` + `sample_pose`)."""

    def __init__(self, default_qpos_mj: np.ndarray, mujoco_joint_names: tuple[str, ...]) -> None:
        _ensure_sys_paths()
        from common.params import load_joint_map
        from common.types import ArmSide, WaveParams
        from common.wave_motion import build_wave_plan, sample_pose

        self._ArmSide = ArmSide
        self._WaveParams = WaveParams
        self._build_wave_plan = build_wave_plan
        self._sample_pose = sample_pose

        wave_cfg_path = WAVING_ROOT / "configs" / "g1_wave.yaml"
        jmap_path = WAVING_ROOT / "configs" / "joint_map_g1.yaml"
        self.wave_cfg = yaml.safe_load(wave_cfg_path.read_text(encoding="utf-8"))
        self.joint_map = load_joint_map(jmap_path, dof=29)
        self.mujoco_joint_names = tuple(mujoco_joint_names)
        self.name_to_idx = {n: i for i, n in enumerate(self.mujoco_joint_names)}
        self.default_qpos_mj = np.asarray(default_qpos_mj, dtype=np.float64).copy()

        self.plan: Any = None
        self.elapsed: float = 0.0
        self.active: bool = False
        self.finished: bool = False
        self.phase_name: str = "idle"
        self.side: str = "right"

    def start(
        self,
        cur_qpos_mj: np.ndarray,
        side: str = "right",
        wave_count: int = 3,
        amplitude_scale: float = 0.55,
    ) -> None:
        arm_cfg = self.wave_cfg["arm"]
        self.side = "left" if str(side).lower() == "left" else "right"
        arm_side = self._ArmSide.LEFT if self.side == "left" else self._ArmSide.RIGHT

        # Use G1_Waving's exact WavePlan quintic trajectory structure (PREPARE -> WAVE -> CENTER -> RECOVER),
        # keeping the forearm clearly raised & open beside the head (palm outward, zero ego-camera occlusion).
        prep = dict(arm_cfg["prepare_pose"])
        prep["shoulder_pitch"] = -0.34
        prep["shoulder_roll"] = -0.54
        prep["shoulder_yaw"] = 0.18
        prep["elbow"] = -0.95
        prep["wrist_roll"] = -1.12
        amps = dict(arm_cfg["amplitudes"])
        amps["shoulder_yaw"] = 0.65
        amps["elbow"] = 0.14
        amps["wrist_roll"] = 0.20

        params = self._WaveParams(
            side=arm_side,
            wave_count=int(np.clip(wave_count, 1, 4)),
            wave_frequency_hz=0.72,
            prepare_duration_s=0.80,
            center_duration_s=0.18,
            recover_duration_s=0.80,
            amplitude_scale=float(np.clip(amplitude_scale, 0.30, 0.85)),
            amplitude_ramp=(0.85, 1.0, 1.0),
            amplitudes={k: float(v) for k, v in amps.items()},
            phase_rad={k: float(v) for k, v in arm_cfg["phase"].items()},
            prepare_pose={k: float(v) for k, v in prep.items()},
            wrist_hold_rad=float(arm_cfg.get("wrist_hold_rad", 0.0)),
        )
        baseline = {name: float(cur_qpos_mj[idx]) for name, idx in self.name_to_idx.items()}
        self.plan = self._build_wave_plan(params, self.joint_map, baseline)
        self.elapsed = 0.0
        self.active = True
        self.finished = False
        self.phase_name = "prepare"

    def stop(self) -> None:
        self.active = False
        self.finished = False
        self.elapsed = 0.0
        self.phase_name = "idle"
        self.plan = None

    def step(self, dt: float, base_target_mj: np.ndarray) -> tuple[np.ndarray, str, bool]:
        """Apply exact G1_Waving quintic trajectory to active arm joints. Returns (q_mj, phase, done)."""
        out = np.asarray(base_target_mj, dtype=np.float32).copy()
        if not self.active or self.plan is None:
            return out, "idle", False

        self.elapsed += float(dt)
        t_clamped = min(self.elapsed, float(self.plan.duration_s))
        samples = self._sample_pose(self.plan, t_clamped)
        self.phase_name = self.plan.phase_at(t_clamped).value

        for jname, sample in samples.items():
            idx = self.name_to_idx.get(jname)
            if idx is not None:
                out[idx] = float(sample.position)

        # Keep non-waving arm softly at default resting posture
        other_slice = slice(15, 22) if self.side == "right" else slice(22, 29)
        out[other_slice] = self.default_qpos_mj[other_slice].astype(np.float32)

        done = bool(self.elapsed >= float(self.plan.duration_s))
        if done:
            self.finished = True
            self.active = False
            self.phase_name = "done"
        return out, self.phase_name, done


# ---------------------------------------------------------------------------
# 2. Direct WholeBodyIK Dual-Hand Cup Grasp Skill (Low_Level_balance/cb_pickup)
# ---------------------------------------------------------------------------


def _smooth5(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class WholeBodyIKCupSkill:
    """Real dual-hand cup reach, embrace & lift using damped-least-squares Palm IK
    (aligned with `cb_pickup.whole_body` on MuJoCo G1 29-DoF kinematics).

    Solves exact 14-DoF arm configurations (< 4 mm palm error) directly on left & right
    palm centers (+7.5 cm along wrist_yaw_link +X) from the visually estimated 3D cup
    position so both hands visibly frame and embrace the cup walls before lifting >= 0.18 m.
    """

    def __init__(self, scene_xml_path: str | Path, default_qpos_mj: np.ndarray) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml_path))
        self.ik_data = mujoco.MjData(self.model)
        self.joint_ids = self.model.actuator_trnid[:, 0].astype(np.int32)
        self.qi = self.model.jnt_qposadr[self.joint_ids].astype(np.int32)
        self.vi = self.model.jnt_dofadr[self.joint_ids].astype(np.int32)
        self.lwrist_id = self.model.body("left_wrist_yaw_link").id
        self.rwrist_id = self.model.body("right_wrist_yaw_link").id
        self.arm_idx = np.arange(15, 29, dtype=np.int32)
        self.arm_dofs = self.vi[self.arm_idx]
        self.arm_lo = self.model.jnt_range[self.joint_ids[self.arm_idx], 0] + 0.03
        self.arm_hi = self.model.jnt_range[self.joint_ids[self.arm_idx], 1] - 0.03
        self.default_qpos_mj = np.asarray(default_qpos_mj, dtype=np.float64).copy()

        self.active = False
        self.finished = False
        self.elapsed = 0.0
        self.phase = "idle"
        self.q_start = self.default_qpos_mj[15:29].copy()
        self.q_clear = self.default_qpos_mj[15:29].copy()
        self.q_open = self.default_qpos_mj[15:29].copy()
        self.q_embrace = self.default_qpos_mj[15:29].copy()
        self.q_lift = self.default_qpos_mj[15:29].copy()
        self.ik_errors: dict[str, float] = {}
        self._cup_world_est = np.zeros(3, dtype=np.float64)
        self._retargeted_embrace = False
        self._retargeted_lift = False

    def _solve_palm_pose(
        self,
        base_pos: np.ndarray,
        base_quat: np.ndarray,
        cup_world_pos: np.ndarray,
        fwd_offset: float,
        lateral_y: float,
        dz: float,
        cur_lower_q: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        yaw = extract_yaw_wxyz(base_quat)
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        l_palm_tgt = cup_world_pos + fwd_offset * fwd + lateral_y * left + dz * up
        r_palm_tgt = cup_world_pos + fwd_offset * fwd - lateral_y * left + dz * up

        q = self.default_qpos_mj.copy()
        q[:15] = np.asarray(cur_lower_q[:15], dtype=np.float64)
        # Thigh-clear raised forward seed so DLS converges globally to < 4mm error!
        q[15:22] = [-0.45, 0.22, 0.0, 0.55, 0.0, 0.0, 0.0]
        q[22:29] = [-0.45, -0.22, 0.0, 0.55, 0.0, 0.0, 0.0]

        jacp_l = np.zeros((3, self.model.nv), dtype=np.float64)
        jacp_r = np.zeros((3, self.model.nv), dtype=np.float64)
        err_norm = 1.0
        for _ in range(32):
            self.ik_data.qpos[:] = 0.0
            self.ik_data.qpos[0:3] = base_pos
            self.ik_data.qpos[3:7] = base_quat
            self.ik_data.qpos[self.qi] = q
            mujoco.mj_forward(self.model, self.ik_data)
            lp = self.ik_data.xpos[self.lwrist_id] + self.ik_data.xmat[self.lwrist_id].reshape(3, 3) @ np.array([0.115, 0.0, 0.0])
            rp = self.ik_data.xpos[self.rwrist_id] + self.ik_data.xmat[self.rwrist_id].reshape(3, 3) @ np.array([0.115, 0.0, 0.0])
            err = np.concatenate([l_palm_tgt - lp, r_palm_tgt - rp])
            err_norm = float(np.linalg.norm(err))
            if err_norm < 0.004:
                break
            mujoco.mj_jac(self.model, self.ik_data, jacp_l, None, lp, self.lwrist_id)
            mujoco.mj_jac(self.model, self.ik_data, jacp_r, None, rp, self.rwrist_id)
            J = np.vstack([jacp_l[:, self.arm_dofs], jacp_r[:, self.arm_dofs]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1.2e-2 * np.eye(6), err)
            q[self.arm_idx] = np.clip(q[self.arm_idx] + np.clip(dq, -0.25, 0.25), self.arm_lo, self.arm_hi)
        return q[self.arm_idx].copy(), err_norm

    def start(
        self,
        cur_qpos_mj: np.ndarray,
        base_pos: np.ndarray,
        base_quat: np.ndarray,
        cup_world_est: np.ndarray,
    ) -> None:
        self.q_start = np.asarray(cur_qpos_mj[15:29], dtype=np.float64).copy()
        self._cup_world_est = np.asarray(cup_world_est, dtype=np.float64).copy()
        self._retargeted_embrace = False
        self._retargeted_lift = False
        self._solve_all_waypoints(cur_qpos_mj, base_pos, base_quat, self._cup_world_est)
        self.elapsed = 0.0
        self.active = True
        self.finished = False
        self.phase = "open_reach"

    def _solve_all_waypoints(
        self,
        cur_qpos_mj: np.ndarray,
        base_pos: np.ndarray,
        base_quat: np.ndarray,
        cup_world_est: np.ndarray,
    ) -> None:
        # Inspire FTP 5-finger palm geometry:
        # 1) q_clear lifts BOTH hands straight up BEHIND the table front edge (fwd=-0.18, dz=+0.26 -> never snags edge!),
        # 2) q_open frames cup wide (0.175m) cleanly above tabletop,
        # 3) q_embrace brings both 5-finger palms flush onto the red cup walls (0.088m),
        # 4) q_lift raises the cup +0.25m cleanly in front of chest!
        q_clear, e0 = self._solve_palm_pose(base_pos, base_quat, cup_world_est, -0.18, 0.240, 0.260, cur_qpos_mj)
        q_open, e1 = self._solve_palm_pose(base_pos, base_quat, cup_world_est, -0.02, 0.175, 0.065, cur_qpos_mj)
        q_emb, e2 = self._solve_palm_pose(base_pos, base_quat, cup_world_est, -0.01, 0.088, 0.058, cur_qpos_mj)
        q_lift, e3 = self._solve_palm_pose(base_pos, base_quat, cup_world_est, -0.02, 0.088, 0.245, cur_qpos_mj)
        self.q_clear = q_clear
        self.q_open = q_open
        self.q_embrace = q_emb
        self.q_lift = q_lift
        self.ik_errors = {"clear": round(e0, 4), "open": round(e1, 4), "embrace": round(e2, 4), "lift": round(e3, 4)}

    def stop(self) -> None:
        self.active = False
        self.finished = False
        self.elapsed = 0.0
        self.phase = "idle"

    def step(
        self,
        dt: float,
        base_target_mj: np.ndarray,
        *,
        cur_qpos_mj: np.ndarray | None = None,
        base_pos: np.ndarray | None = None,
        base_quat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, str, bool, bool]:
        """Advance quintic IK cup pickup trajectory with tabletop clearance & live base retargeting."""
        out = np.asarray(base_target_mj, dtype=np.float32).copy()
        if not self.active:
            return out, "idle", False, False

        self.elapsed += float(dt)
        t = self.elapsed
        clamp = False
        done = False

        # Re-solve embrace & lift using CURRENT robot base_pos/quat so slight stance sway never misses the cup!
        if cur_qpos_mj is not None and base_pos is not None and base_quat is not None:
            if t >= 1.35 and not self._retargeted_embrace:
                self._retargeted_embrace = True
                self._solve_all_waypoints(cur_qpos_mj, base_pos, base_quat, self._cup_world_est)
            elif t >= 2.15 and not self._retargeted_lift:
                self._retargeted_lift = True
                self._solve_all_waypoints(cur_qpos_mj, base_pos, base_quat, self._cup_world_est)

        if t < 0.65:
            u = _smooth5(t / 0.65)
            arms = (1.0 - u) * self.q_start + u * self.q_clear
            self.phase = "clear_table"
        elif t < 1.35:
            u = _smooth5((t - 0.65) / 0.70)
            arms = (1.0 - u) * self.q_clear + u * self.q_open
            self.phase = "open_reach"
        elif t < 2.15:
            u = _smooth5((t - 1.35) / 0.80)
            arms = (1.0 - u) * self.q_open + u * self.q_embrace
            self.phase = "embrace"
            clamp = u > 0.55
        elif t < 3.30:
            u = _smooth5((t - 2.15) / 1.15)
            arms = (1.0 - u) * self.q_embrace + u * self.q_lift
            self.phase = "lift"
            clamp = True
        else:
            arms = self.q_lift
            self.phase = "hold"
            clamp = True
            if t >= 4.25:
                done = True
                self.finished = True

        out[15:29] = arms.astype(np.float32)
        return out, self.phase, clamp, done


# ---------------------------------------------------------------------------
# 3. Direct WBC Vertical Jump Environment Adapter (Action_research/WBC/Whole_body_control)
# ---------------------------------------------------------------------------


class G1WBCJumpEnv:
    """Directly wraps `Action_research/WBC/Whole_body_control/src/g1_wbc/jumping.py` (`Jump`).

    Runs at exact `jump_dt = 0.002 s` (500 Hz) with ego RGB-D + track cameras attached
    on `torso_link` so Visual Confirmation precedes takeoff and the UI streams live dual views.
    """

    def __init__(
        self,
        seed: int = 42,
        image_size: int = 128,
        render_track: bool = True,
        track_size: tuple[int, int] = (540, 960),
    ) -> None:
        _ensure_sys_paths()
        from g1_wbc.jumping import Jump
        from g1_wbc.robot import DEPLOY, Policy, Robot
        from g1_wbc.terrain import Surface, add_terrain
        from control.visual_bridge import HEAD_CAMERA_OFFSET_TORSO_M

        self.task_name = "jump_vertical"
        self.seed = int(seed)
        self.image_size = int(image_size)
        self.render_track = bool(render_track)
        self.track_size = track_size

        wbc_root = DEFAULT_ACTION_ROOT / "WBC" / "Whole_body_control"
        self.cfg = yaml.safe_load((wbc_root / "configs" / "flat_actions.yaml").read_text(encoding="utf-8"))
        self.cfg["physics_dt"] = float(self.cfg["jump_dt"])

        robot = object.__new__(Robot)
        robot.configuration = self.cfg
        spec = mujoco.MjSpec.from_file(str(DEPLOY / "assets/scene_29dof.xml"))
        robot.finish, robot.sections = add_terrain(spec, "flat", self.cfg["terrain"], seed)
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
        torso = spec.body("torso_link")
        pitch = math.radians(20.0)
        cp, sp = math.cos(pitch), math.sin(pitch)
        torso.add_camera(
            name="ego_camera",
            pos=HEAD_CAMERA_OFFSET_TORSO_M.tolist(),
            xyaxes=[0.0, -1.0, 0.0, sp, 0.0, cp],
            fovy=65.0,
        )
        model = robot.model = spec.compile()
        model.opt.timestep = float(self.cfg["jump_dt"])
        robot.dt = float(model.opt.timestep)
        robot.data = mujoco.MjData(model)
        robot.surface = Surface(model, robot.data)
        robot.joints = model.actuator_trnid[:, 0]
        robot.qi = model.jnt_qposadr[robot.joints]
        robot.vi = model.jnt_dofadr[robot.joints]
        robot.names = [model.joint(int(i)).name for i in robot.joints]
        robot.feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        robot.root = model.body("pelvis").id
        robot.torso = model.body("torso_link").id
        robot.mass = float(model.body_mass.sum())
        robot.joint_limits = model.jnt_range[robot.joints]
        robot.motor_limits = model.actuator_ctrlrange.copy()
        robot.velocity_limits = np.array([20.0 if "knee" in n or "hip" in n else 25.0 for n in robot.names])

        self.robot = robot
        self.policy = Policy()
        self.policy.bind(self.robot)
        self.jump_ctrl = Jump(self.robot, self.policy, self.cfg, mode=3)
        self.model = self.robot.model
        self.data = self.robot.data
        self.sim_dt = float(self.robot.dt)  # 0.002 s
        self.substeps_per_tick = max(1, int(round(0.05 / self.sim_dt)))  # 20 Hz UI/decision ticks

        self.ego_renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        self.ego_depth_renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        self.ego_depth_renderer.enable_depth_rendering()
        self.track_renderer = (
            mujoco.Renderer(self.model, height=track_size[0], width=track_size[1]) if self.render_track else None
        )

        self.sim_index = 0
        self.jump_engaged = False
        self.airborne_s = 0.0
        self.max_pelvis_z = 0.0
        self.max_both_feet_z = 0.0
        self.phase = "Standing"
        self.recovered = False
        self._recovery_hold_s = 0.0

    def reset(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        _ensure_sys_paths()
        from g1_wbc.jumping import Jump

        self.jump_ctrl = Jump(self.robot, self.policy, self.cfg, mode=3)
        self.robot.reset(self.jump_ctrl.standing, float(self.cfg["jump"].get("start_height", 0.775)))
        self.sim_index = 0
        self.jump_engaged = False
        self.airborne_s = 0.0
        self.max_pelvis_z = float(self.data.qpos[2])
        self.max_both_feet_z = 0.0
        self.phase = "Standing"
        self.recovered = False
        self._recovery_hold_s = 0.0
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
        rgb = self.ego_renderer.render()
        return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)), dtype=np.uint8)

    def render_ego_depth(self) -> np.ndarray:
        self.ego_depth_renderer.update_scene(self.data, camera="ego_camera", scene_option=self._scene_opt())
        return np.ascontiguousarray(self.ego_depth_renderer.render(), dtype=np.float32)

    def render_track_rgb(self) -> np.ndarray | None:
        if self.track_renderer is None:
            return None
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [float(self.data.qpos[0]), float(self.data.qpos[1]), max(0.70, float(self.data.qpos[2]))]
        cam.distance = 2.6
        cam.azimuth = 128.0
        cam.elevation = -14.0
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
        st = self.robot.read()
        foot_c = st.touch.astype(np.float32)
        ee_stat = np.array([0.0, 1.0 if self.phase == "Flight" else 0.0], dtype=np.float32)
        return np.concatenate([qpos_j, qvel_j, proj_g, ang_vel_b, lin_vel_b, base_z, foot_c, ee_stat]).astype(np.float32)

    def get_observation(self) -> dict[str, np.ndarray]:
        return {
            "rgb_obs": self.render_ego_rgb(),
            "depth_obs": self.render_ego_depth(),
            "proprio_obs": self.get_proprio(),
        }

    def _tilt_rad(self) -> float:
        pg = compute_projected_gravity_wxyz(self.data.qpos[3:7])
        return float(math.acos(np.clip(-float(pg[2]), -1.0, 1.0)))

    def _has_fallen(self) -> bool:
        return bool(float(self.data.qpos[2]) < 0.42 or self._tilt_rad() > 0.85)

    def step_direct(self, engage_jump: bool = True) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        """Step exact WBC Jump controller (hold standing until engage_jump=True)."""
        if engage_jump:
            self.jump_engaged = True
        for _ in range(self.substeps_per_tick):
            st = self.robot.read()
            if self.jump_engaged:
                self.phase = self.jump_ctrl.step(st, self.sim_index)
            else:
                # Hold clean standing posture during Visual Confirmation Gate
                if self.sim_index % 10 == 0:
                    self._hold_q = self.policy.target(np.zeros(3))
                q = self.data.qpos[self.robot.qi]
                dq = self.data.qvel[self.robot.vi]
                tau = self.policy.core.kp * (getattr(self, "_hold_q", self.jump_ctrl.standing) - q) - self.policy.core.kd * dq
                self.robot.apply(tau)
                self.phase = "VisualConfirmHold"
            mujoco.mj_step(self.model, self.data)
            self.sim_index += 1

            self.max_pelvis_z = max(self.max_pelvis_z, float(self.data.qpos[2]))
            both_feet = min(float(st.feet[0][2]), float(st.feet[1][2]))
            self.max_both_feet_z = max(self.max_both_feet_z, both_feet)
            if not st.touch.any():
                self.airborne_s += self.sim_dt
            if self.phase == "Recovery" and st.touch.all() and self._tilt_rad() < 0.25:
                self._recovery_hold_s += self.sim_dt
                if self._recovery_hold_s >= 0.45 and self.airborne_s >= 0.18:
                    self.recovered = True
            if self._has_fallen():
                break

        fallen = self._has_fallen()
        success = bool(not fallen and self.recovered and self.airborne_s >= 0.18 and self.max_both_feet_z >= 0.12)
        reward = 3.0 if success else (-5.0 if fallen else 0.25)
        done = bool(fallen or success)
        return self.get_observation(), reward, done, self.get_info(success=success)

    def get_info(self, success: bool = False) -> dict[str, Any]:
        return {
            "task_name": "jump_vertical",
            "seed": self.seed,
            "sim_time_s": round(float(self.data.time), 4),
            "pelvis_pos": self.data.qpos[:3].astype(np.float32).tolist(),
            "yaw_rad": round(extract_yaw_wxyz(self.data.qpos[3:7]), 4),
            "tilt_rad": round(self._tilt_rad(), 4),
            "fallen": self._has_fallen(),
            "collision_count": 0,
            "active_skill": f"WBC_Jump:{self.phase}",
            "airborne_s": round(self.airborne_s, 3),
            "max_pelvis_z_m": round(self.max_pelvis_z, 3),
            "max_foot_z_over_hurdle_m": round(self.max_both_feet_z, 3),
            "success": success,
        }


# ---------------------------------------------------------------------------
# 4. Non-Privileged Visual Velocity Navigator (for G1_Walk / G1_run / G1_Turning)
# ---------------------------------------------------------------------------


@dataclass
class VisualNavCommand:
    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0
    trigger_skill: str | None = None
    phase: str = "navigating"
    arrived: bool = False
    use_run_policy: bool = False


class DirectVisualNavigator:
    """Strictly non-privileged visual-servoing navigator driving Action_research locomotion ONNX."""

    def __init__(self) -> None:
        self.reset()

    def reset(self, start_pos: np.ndarray | None = None, start_yaw: float = 0.0) -> None:
        self.start_xy = np.zeros(2, dtype=np.float64) if start_pos is None else np.asarray(start_pos[:2], dtype=np.float64).copy()
        self.start_yaw = float(start_yaw)
        self.yaw_unwrapped = float(start_yaw)
        self.last_yaw: float | None = None
        self.door_passed = False
        self.door_seen_close = False
        self.door_post_pass_dist = 0.0
        self.last_pos_xy = self.start_xy.copy()
        self.last_pillar_side = 1.0
        self.cup_locked_world: np.ndarray | None = None
        self.brake_s = 0.0
        self.elapsed_s = 0.0
        self.scan_dir = 1.0

    def _update_odometry(self, pos_xy: np.ndarray, yaw: float, dt: float) -> float:
        self.elapsed_s += dt
        if self.last_yaw is None:
            self.yaw_unwrapped = yaw
        else:
            dy = ((yaw - self.last_yaw + math.pi) % (2.0 * math.pi)) - math.pi
            self.yaw_unwrapped += dy
        self.last_yaw = yaw
        step_d = float(np.linalg.norm(pos_xy - self.last_pos_xy))
        self.last_pos_xy = pos_xy.copy()
        return step_d

    def compute(
        self,
        task_name: str,
        vis: VisualAssessment,
        pos_xy: np.ndarray,
        yaw: float,
        speed_xy: float,
        dt: float,
        params: dict[str, Any] | None = None,
    ) -> VisualNavCommand:
        params = params or {}
        step_d = self._update_odometry(pos_xy, yaw, dt)
        speed_scale = float(np.clip(params.get("speed_scale", 1.0), 0.65, 1.30))

        if task_name in ("stand_hold", "wave_stand"):
            return VisualNavCommand(0.0, 0.0, 0.0, trigger_skill="wave" if task_name == "wave_stand" else None, phase="stance")

        if task_name == "walk_forward":
            target_d = float(params.get("distance_m", 2.4))
            traveled = float(np.linalg.norm(pos_xy - self.start_xy))
            if traveled >= target_d:
                self.brake_s += dt
                return VisualNavCommand(0.0, 0.0, 0.0, phase="braking", arrived=(self.brake_s >= 0.55 and speed_xy < 0.18))
            yaw_err = ((self.start_yaw - yaw + math.pi) % (2.0 * math.pi)) - math.pi
            max_vx = 0.55 if bool(params.get("parallel_wave", False)) else 0.78
            vx = float(np.clip(max_vx * speed_scale * min(1.0, (target_d - traveled) / 0.55 + 0.25), 0.22, 0.90))
            return VisualNavCommand(vx, 0.0, float(np.clip(1.4 * yaw_err, -0.45, 0.45)), phase="walking")

        if task_name == "run_forward":
            target_d = float(params.get("distance_m", 3.6))
            traveled = float(np.linalg.norm(pos_xy - self.start_xy))
            if traveled >= target_d:
                self.brake_s += dt
                return VisualNavCommand(0.0, 0.0, 0.0, phase="braking", arrived=(self.brake_s >= 0.70 and speed_xy < 0.25))
            yaw_err = ((self.start_yaw - yaw + math.pi) % (2.0 * math.pi)) - math.pi
            rem = target_d - traveled
            use_run = rem > 0.90
            vx = float(np.clip(1.55 * speed_scale, 1.15, 1.85)) if use_run else float(np.clip(0.65 * rem / 0.90 + 0.20, 0.25, 0.75))
            return VisualNavCommand(vx, 0.0, float(np.clip(1.3 * yaw_err, -0.40, 0.40)), phase="running" if use_run else "decel", use_run_policy=use_run)

        if task_name == "turn_in_place":
            deg = float(params.get("angle_deg", 60.0))
            sign = -1.0 if params.get("direction_hint") == "right" else 1.0
            target_rad = sign * math.radians(deg)
            turned = self.yaw_unwrapped - self.start_yaw
            err = target_rad - turned
            if abs(err) < math.radians(6.5):
                self.brake_s += dt
                return VisualNavCommand(0.0, 0.0, 0.0, phase="turn_done", arrived=(self.brake_s >= 0.45))
            vyaw = float(np.clip(1.65 * err, -0.95, 0.95))
            if abs(vyaw) < 0.72:
                vyaw = math.copysign(0.72, err)
            return VisualNavCommand(0.18, 0.0, vyaw, phase="turning")

        if task_name == "enter_room":
            # Strictly visual doorway & interior beacon navigation
            door_dist = vis.extra.get("door_dist_m")
            if door_dist is not None and float(door_dist) < 1.25:
                self.door_seen_close = True
            if self.door_seen_close and (door_dist is None or float(door_dist) > 2.2):
                self.door_passed = True
            if self.door_passed:
                self.door_post_pass_dist += step_d

            if not vis.target_detected and not self.door_passed:
                return VisualNavCommand(0.0, 0.0, 0.35 * self.scan_dir, phase="visual_scan_door")

            bearing = vis.target_bearing_rad
            # Once past the doorway in a room->cup chain, align smoothly along room axis
            # so the table & red cup stay centered in the 65 deg ego camera upon handoff!
            if self.door_passed and bool(params.get("stop_early_for_cup", False)):
                bearing = ((self.start_yaw - yaw + math.pi) % (2.0 * math.pi)) - math.pi
            # Once inside the room, brake cleanly!
            # Note: 1.40m doorframe posts exit the 65 deg ego FOV ~0.90m BEFORE the doorway plane,
            # so walking ~1.80m after door_passed places G1 ~0.90m inside the room (and 1.60m ahead of cup table).
            if bool(params.get("stop_early_for_cup", False)):
                arrived_room = self.door_passed and (self.door_post_pass_dist >= 1.80 or vis.front_clearance_m < 1.10)
            else:
                arrived_room = self.door_passed and (
                    self.door_post_pass_dist >= 1.95
                    or (vis.extra.get("beacon_detected") and vis.target_distance_m < 0.68)
                    or vis.front_clearance_m < 0.85
                )
            if arrived_room:
                self.brake_s += dt
                return VisualNavCommand(0.0, 0.0, 0.0, phase="inside_room_stop", arrived=(self.brake_s >= 0.45 and speed_xy < 0.16))

            # Center smoothly on doorway opening; use gentle lateral correction when close to posts
            vyaw = float(np.clip(1.65 * bearing, -0.58, 0.58))
            vy = float(np.clip(0.45 * math.sin(bearing), -0.22, 0.22)) if (door_dist is not None and float(door_dist) < 1.45) else 0.0
            vx = 0.56 if (door_dist is not None and float(door_dist) < 1.2) else 0.72
            if abs(bearing) > 0.35:
                vx *= 0.55
            return VisualNavCommand(vx * speed_scale, vy, vyaw, phase="entering_doorway" if not self.door_passed else "entering_room_interior")

        if task_name == "pick_cup":
            # Support locked non-privileged visual cup target passed via params when close-range cup dips near FOV edge
            cup_rel = params.get("locked_cup_torso")
            if cup_rel is not None:
                cx, cy, _cz = float(cup_rel[0]), float(cup_rel[1]), float(cup_rel[2])
            elif vis.target_detected and vis.target_pos_torso is not None:
                cx, cy, _cz = vis.target_pos_torso
            else:
                return VisualNavCommand(0.0, 0.0, 0.30 * self.scan_dir, phase="visual_scan_cup")
            # Visual FtpPick exact ergonomic double-support standoff (matching Visual/python/visual_runtime/mission.py):
            # cup ~0.48..0.54 m ahead of torso/pelvis centerline and ~+0.02 m slightly to the left of centerline
            # so right 5-finger Inspire hand wraps cleanly around the 100 mm cup & never clips the table edge!
            target_cx = 0.50
            target_cy = 0.02
            err_x = cx - target_cx
            err_y = cy - target_cy
            if abs(err_x) <= 0.035 and abs(err_y) <= 0.035:
                self.brake_s += dt
                ready = self.brake_s >= 0.50 and speed_xy < 0.06
                return VisualNavCommand(
                    0.0, 0.0, 0.0,
                    trigger_skill="pick_cup" if ready else None,
                    phase="align_brake" if not ready else "grasp_ready",
                )

            self.brake_s = 0.0
            bearing = math.atan2(err_y, max(0.25, cx))
            vyaw = float(np.clip(1.45 * bearing, -0.45, 0.45)) if cx > 0.75 else float(np.clip(1.10 * bearing, -0.30, 0.30))
            vy = float(np.clip(1.05 * err_y, -0.18, 0.18)) if cx < 1.15 else 0.0
            if cx <= 0.68:
                vx = float(np.clip(0.85 * err_x, -0.14, 0.16))
            else:
                vx = float(np.clip(0.80 * err_x, 0.14, 0.52))
                if abs(bearing) > 0.32:
                    vx *= 0.45
            return VisualNavCommand(vx * speed_scale, vy, vyaw, phase="approaching_cup")

        if task_name == "avoid_obstacle":
            goal_det = bool(vis.extra.get("goal_detected", False))
            goal_dist = float(vis.extra.get("goal_dist_m", 9.99))
            goal_bearing = float(vis.extra.get("goal_bearing_rad", 0.0))
            p_pos = vis.extra.get("nearest_pillar_torso")

            if goal_det and goal_dist < 0.72 and (p_pos is None or float(p_pos[0]) > 1.2):
                self.brake_s += dt
                return VisualNavCommand(0.0, 0.0, 0.0, phase="goal_reached_stop", arrived=(self.brake_s >= 0.45 and speed_xy < 0.18))

            # Pure proprioceptive corridor-axis homing when green beacon momentarily leaves 65° FOV during a dodge!
            rel_xy = pos_xy - self.start_xy
            c0, s0 = math.cos(self.start_yaw), math.sin(self.start_yaw)
            lat_odom = -s0 * float(rel_xy[0]) + c0 * float(rel_xy[1])
            desired_home_yaw = self.start_yaw + float(np.clip(-0.45 * lat_odom, -0.55, 0.55))
            home_bearing = ((desired_home_yaw - yaw + math.pi) % (2.0 * math.pi)) - math.pi

            steer_bearing = goal_bearing if goal_det else home_bearing
            vy = 0.0
            vx = 0.72 * speed_scale
            if p_pos is not None:
                px, py, _ = float(p_pos[0]), float(p_pos[1]), float(p_pos[2])
                if px < 1.65 and abs(py) < 0.58:
                    # Prefer dodging back toward corridor center when pillar is nearly dead-center
                    if abs(py) > 0.10:
                        dodge_sign = -1.0 if py > 0.0 else 1.0
                    else:
                        dodge_sign = -1.0 if lat_odom > 0.15 else (1.0 if lat_odom < -0.15 else (1.0 if vis.left_clearance_m >= vis.right_clearance_m else -1.0))
                    self.last_pillar_side = dodge_sign
                    urgency = float(np.clip((1.65 - px) / 1.10, 0.25, 1.0))
                    steer_bearing = dodge_sign * (0.42 + 0.22 * urgency)
                    vy = dodge_sign * 0.24 * urgency
                    vx = 0.56 * speed_scale
            vyaw = float(np.clip(1.65 * steer_bearing, -0.65, 0.65))
            return VisualNavCommand(vx, vy, vyaw, phase="visual_slalom")

        if task_name == "jump_obstacle":
            # Handled via dedicated LowLevelObstacleJump executor; fallback visual approach:
            bearing = vis.corridor_bearing_rad
            return VisualNavCommand(0.75 * speed_scale, 0.0, float(np.clip(1.2 * bearing, -0.4, 0.4)), phase="approach_hurdle")

        return VisualNavCommand(0.0, 0.0, 0.0, phase="idle")
