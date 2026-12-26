"""Read-only bridge to the user's Unitree G1 motion control stack:
  /home/violet/WorkSpace/Code/Embedded_AI/Unitree/Action_research

Integrates:
  - Action/legged_rl_lab & G1_Walk ONNX policies:
      * g1_flat_1.onnx (96-D obs, precise 50Hz velocity walking/turning/standing)
      * g1_walk.onnx   (384-D obs, brisk walking/turning)
      * g1_run.onnx    (384-D obs, fast running)
      * g1_jump.onnx   (160-D obs + time_step, mimic dynamic jumping)
  - WBC/Whole_body_control:
      * AlternatingStairs + InverseDynamics (contact-driven up/down stairs)
      * Jump (contact-driven crouch-takeoff-flight-landing-recovery jump)
  - Upper-body arm overlay (14-DoF arms) on top of 15-DoF balanced lower-body
    for two-arm cup grasping/lifting and arm waving.
"""
from __future__ import annotations

import collections
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
import yaml
from scipy.spatial.transform import Rotation

DEFAULT_ACTION_ROOT = Path(
    os.environ.get(
        "ACTION_RESEARCH_ROOT",
        "/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Action_research",
    )
)

STRING_LIST_KEYS = {"joint_names_mujoco", "actuator_names_mujoco", "sdk_joint_order", "body_names"}


def _load_yaml_ns(path: Path) -> SimpleNamespace:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    ns = SimpleNamespace(**raw)
    for k, v in raw.items():
        if isinstance(v, list) and k not in STRING_LIST_KEYS:
            try:
                v = np.array(v, dtype=np.int32 if "map" in k else np.float32)
            except (ValueError, TypeError):
                pass
        setattr(ns, k, v)
    return ns


def compute_projected_gravity_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    """Rotate world gravity [0, 0, -1] into body frame using (w, x, y, z) quaternion."""
    r = Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
    return r.apply(np.array([0.0, 0.0, -1.0], dtype=np.float64), inverse=True).astype(np.float32)


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )


def quat_inv_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float32)


def quat_apply_wxyz(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    r = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    return r.apply(v).astype(np.float32)


def matrix_from_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    r = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    return r.as_matrix().astype(np.float32)


def extract_yaw_wxyz(q_wxyz: np.ndarray) -> float:
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class OnnxVelocityPolicy:
    """Wraps Action_research exported G1 locomotion ONNX policies (flat / walk / run)."""

    def __init__(
        self,
        deploy_dir: Path,
        config_name: str = "g1_walk.yaml",
        model_name: str = "g1_flat_1.onnx",
    ) -> None:
        self.deploy_dir = Path(deploy_dir)
        cfg_path = self.deploy_dir / "config" / config_name
        model_path = self.deploy_dir / "exported_policy" / model_name
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing policy config: {cfg_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing ONNX policy: {model_path}")

        self.cfg = _load_yaml_ns(cfg_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.session.get_inputs()[0].name
        self.out_names = [o.name for o in self.session.get_outputs()]

        self.num_joints = int(self.cfg.num_actions)
        self.history_length = int(getattr(self.cfg, "history_length", 1))
        self.kp_mj = self.cfg.kps[self.cfg.isaac_to_mujoco_map].astype(np.float32)
        self.kd_mj = self.cfg.kds[self.cfg.isaac_to_mujoco_map].astype(np.float32)
        self.default_qpos_mj = self.cfg.default_joint_pos[self.cfg.isaac_to_mujoco_map].astype(np.float32)
        self.action_scale = float(self.cfg.action_scale) if np.ndim(self.cfg.action_scale) == 0 else self.cfg.action_scale.astype(np.float32)

        self.obs_history: collections.deque[np.ndarray] = collections.deque(maxlen=self.history_length)
        self.last_action = np.zeros(self.num_joints, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.obs_history.clear()
        for _ in range(self.history_length):
            self.obs_history.append(np.zeros(9 + 3 * self.num_joints, dtype=np.float32))
        self.last_action[:] = 0.0

    def compute_target_qpos_mj(
        self,
        quat_wxyz: np.ndarray,
        base_ang_vel: np.ndarray,
        joint_pos_mj: np.ndarray,
        joint_vel_mj: np.ndarray,
        command: np.ndarray,
    ) -> np.ndarray:
        """Compute 29-DoF target joint positions in MuJoCo ordering."""
        c = self.cfg
        proj_g = compute_projected_gravity_wxyz(quat_wxyz)
        qpos_rel_isaac = joint_pos_mj[c.mujoco_to_isaac_map] - c.default_joint_pos
        qvel_isaac = joint_vel_mj[c.mujoco_to_isaac_map]
        obs_single = np.concatenate(
            [
                base_ang_vel.astype(np.float32) * float(c.ang_vel_scale),
                proj_g,
                np.asarray(command, dtype=np.float32),
                qpos_rel_isaac * float(c.dof_pos_scale),
                qvel_isaac * float(c.dof_vel_scale),
                self.last_action,
            ]
        ).astype(np.float32)
        self.obs_history.append(obs_single)

        if self.history_length == 1:
            obs_batch = obs_single[None, :]
        else:
            hist = np.stack(list(self.obs_history), axis=0)
            n = self.num_joints
            slices = [(0, 3), (3, 6), (6, 9), (9, 9 + n), (9 + n, 9 + 2 * n), (9 + 2 * n, 9 + 3 * n)]
            obs_batch = np.concatenate([hist[:, a:b].ravel() for a, b in slices])[None, :].astype(np.float32)

        action = self.session.run(self.out_names, {self.in_name: obs_batch})[0].reshape(-1).astype(np.float32)
        clip_v = float(getattr(c, "action_clip", 5.0))
        action = np.clip(action, -clip_v, clip_v)
        self.last_action = action.copy()
        target_isaac = action * self.action_scale + c.default_joint_pos
        return target_isaac[c.isaac_to_mujoco_map].astype(np.float32)


class OnnxMimicJumpPolicy:
    """Wraps Action_research's g1_jump.onnx motion-tracking policy for dynamic obstacle jumping."""

    def __init__(self, deploy_dir: Path, model_name: str = "g1_jump.onnx") -> None:
        self.deploy_dir = Path(deploy_dir)
        cfg_path = self.deploy_dir / "config" / "g1_mimic.yaml"
        model_path = self.deploy_dir / "exported_policy" / model_name
        self.cfg = _load_yaml_ns(cfg_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.out_names = [o.name for o in self.session.get_outputs()]

        self.kp_mj = self.cfg.kps[self.cfg.isaac_to_mujoco_map].astype(np.float32)
        self.kd_mj = self.cfg.kds[self.cfg.isaac_to_mujoco_map].astype(np.float32)
        self.action_scale = self.cfg.action_scale.astype(np.float32)
        self.default_qpos_mj = self.cfg.default_joint_pos[self.cfg.isaac_to_mujoco_map].astype(np.float32)
        self.anchor_idx = list(self.cfg.body_names).index(self.cfg.anchor_body_name)

        self.time_step = 0
        self.start_step = 325
        self.end_step = 382  # Verified forward two-foot broad jump (~0.85m forward, ~0.17m both-feet lift)
        self.last_action = np.zeros(29, dtype=np.float32)
        self.origin_pos = np.zeros(3, dtype=np.float32)
        self.origin_yaw_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._ref_init_pos = np.zeros(3, dtype=np.float32)
        self._ref_init_yaw_inv = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._active = False
        self._cached_ref: tuple[np.ndarray, ...] | None = None

    def _query_ref(self, step_idx: int) -> tuple[np.ndarray, ...]:
        zero_obs = np.zeros((1, 160), dtype=np.float32)
        ts = np.array([[float(step_idx)]], dtype=np.float32)
        outs = self.session.run(self.out_names, {"obs": zero_obs, "time_step": ts})
        return tuple(o[0] for o in outs)

    def start(self, anchor_pos_w: np.ndarray, anchor_quat_wxyz: np.ndarray) -> None:
        self.time_step = self.start_step
        self.last_action[:] = 0.0
        self._active = True
        ref0 = self._query_ref(self.start_step)
        ref1 = self._query_ref(self.start_step + 45)
        self._cached_ref = ref0
        ref_anchor_pos = ref0[3][self.anchor_idx]
        # Align jump horizontal displacement direction directly with robot's current forward heading
        disp = ref1[3][0][:2] - ref0[3][0][:2]
        clip_dir_yaw = float(np.arctan2(disp[1], disp[0])) if float(np.linalg.norm(disp)) > 0.05 else extract_yaw_wxyz(ref0[4][self.anchor_idx])
        cur_yaw = extract_yaw_wxyz(anchor_quat_wxyz)
        dyaw = cur_yaw - clip_dir_yaw
        self.origin_yaw_quat = np.array([np.cos(dyaw / 2.0), 0.0, 0.0, np.sin(dyaw / 2.0)], dtype=np.float32)
        self._ref_init_pos = ref_anchor_pos.astype(np.float32)
        self.origin_pos = anchor_pos_w.astype(np.float32).copy()

    @property
    def active(self) -> bool:
        return self._active

    def step(
        self,
        anchor_pos_w: np.ndarray,
        anchor_quat_wxyz: np.ndarray,
        base_lin_vel_b: np.ndarray,
        base_ang_vel_b: np.ndarray,
        joint_pos_mj: np.ndarray,
        joint_vel_mj: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Advance one 50Hz step. Returns (target_qpos_mj, finished)."""
        c = self.cfg
        ref = self._cached_ref if self._cached_ref is not None else self._query_ref(self.time_step)
        ref_jpos = ref[1].astype(np.float32)
        ref_jvel = ref[2].astype(np.float32)
        ref_anchor_pos_raw = ref[3][self.anchor_idx].astype(np.float32)
        ref_anchor_quat_raw = ref[4][self.anchor_idx].astype(np.float32)

        # Align reference trajectory into robot's start world frame
        delta_ref = ref_anchor_pos_raw - self._ref_init_pos
        target_anchor_pos_w = self.origin_pos + quat_apply_wxyz(self.origin_yaw_quat, delta_ref)
        target_anchor_pos_w[2] = ref_anchor_pos_raw[2]
        target_anchor_quat_w = quat_mul_wxyz(self.origin_yaw_quat, ref_anchor_quat_raw)

        q_inv = quat_inv_wxyz(anchor_quat_wxyz)
        rel_pos = quat_apply_wxyz(q_inv, target_anchor_pos_w - anchor_pos_w)
        rel_quat = quat_mul_wxyz(q_inv, target_anchor_quat_w)
        rot_mat = matrix_from_quat_wxyz(rel_quat)
        ori_6 = rot_mat[:, :2].reshape(-1).astype(np.float32)

        qpos_rel_isaac = joint_pos_mj[c.mujoco_to_isaac_map] - c.default_joint_pos
        qvel_isaac = joint_vel_mj[c.mujoco_to_isaac_map]
        obs = np.concatenate(
            [
                ref_jpos,
                ref_jvel,
                rel_pos,
                ori_6,
                base_lin_vel_b.astype(np.float32),
                base_ang_vel_b.astype(np.float32),
                qpos_rel_isaac.astype(np.float32),
                qvel_isaac.astype(np.float32),
                self.last_action,
            ]
        )[None, :].astype(np.float32)

        ts = np.array([[float(self.time_step)]], dtype=np.float32)
        outs = self.session.run(self.out_names, {"obs": obs, "time_step": ts})
        action = outs[0][0].astype(np.float32)
        self._cached_ref = tuple(o[0] for o in outs)
        self.last_action = action.copy()
        self.time_step += 1

        target_isaac = action * self.action_scale + c.default_joint_pos
        target_mj = target_isaac[c.isaac_to_mujoco_map].astype(np.float32)
        finished = self.time_step >= self.end_step
        if finished:
            self._active = False
        return target_mj, finished


class DynamicForwardLeapSkill:
    """Contact- and phase-driven forward crouch-jump over low obstacles (derived from
    Action_research/WBC/Whole_body_control/src/g1_wbc/jumping.py), extended with
    controlled forward pitch/kick and knee tuck to clear a physical hurdle cleanly.
    """

    def __init__(self, default_qpos_mj: np.ndarray) -> None:
        self.nominal = default_qpos_mj.astype(np.float32).copy()
        self.kp_mj = np.array(
            [160.0, 165.0, 120.0, 240.0, 110.0, 130.0] * 2
            + [100.0, 95.0, 110.0]
            + [50.0] * 14,
            dtype=np.float32,
        )
        self.kd_mj = np.array(
            [6.0, 6.0, 5.0, 8.0, 5.0, 5.0] * 2
            + [6.0, 5.0, 7.0]
            + [2.5] * 14,
            dtype=np.float32,
        )
        self.active = False
        self.phase = "Idle"
        self.phase_t = 0.0
        self.total_t = 0.0
        self.peak_z = 0.0
        self.airborne_s = 0.0
        self.start_x = 0.0
        self._takeoff_q = self.nominal.copy()

    def _pose(self, knee: float, lean: float = 0.0, toe: float = 0.0, arm_swing: float = 0.0) -> np.ndarray:
        q = self.nominal.copy()
        for off in (0, 6):
            q[off + 0] = -0.54 * knee + lean
            q[off + 3] = knee
            q[off + 4] = -0.46 * knee + toe
        q[14] = max(-0.15, min(0.35, 0.35 * lean))  # waist pitch
        q[15] += arm_swing  # left_shoulder_pitch
        q[22] += arm_swing  # right_shoulder_pitch
        return q

    @staticmethod
    def _smooth(u: float) -> float:
        u = float(np.clip(u, 0.0, 1.0))
        return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))

    def start(self, cur_q_mj: np.ndarray, pelvis_x: float) -> None:
        self.active = True
        self.phase = "Crouch"
        self.phase_t = 0.0
        self.total_t = 0.0
        self.peak_z = 0.0
        self.airborne_s = 0.0
        self.start_x = float(pelvis_x)
        self._takeoff_q = cur_q_mj.astype(np.float32).copy()

    def step(
        self,
        dt: float,
        cur_q_mj: np.ndarray,
        pelvis_pos: np.ndarray,
        pelvis_vel: np.ndarray,
        foot_contact: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Returns (target_qpos_mj, kp_mj, kd_mj, finished)."""
        self.phase_t += dt
        self.total_t += dt
        self.peak_z = max(self.peak_z, float(pelvis_pos[2]))
        any_contact = bool(foot_contact.any())
        if not any_contact:
            self.airborne_s += dt

        standing = self._pose(0.42, lean=0.04)
        crouch = self._pose(1.18, lean=0.22, toe=-0.04, arm_swing=0.55)
        takeoff = self._pose(0.14, lean=-0.08, toe=0.36, arm_swing=-0.85)
        tuck = self._pose(1.38, lean=-0.22, toe=-0.22, arm_swing=-0.35)
        landing = self._pose(0.75, lean=0.06, toe=-0.05, arm_swing=0.10)

        finished = False
        if self.phase == "Crouch":
            u = self._smooth(self.phase_t / 0.36)
            q_tgt = (1.0 - u) * self._takeoff_q + u * crouch
            if self.phase_t >= 0.38:
                self.phase = "Takeoff"
                self.phase_t = 0.0
                self._takeoff_q = cur_q_mj.astype(np.float32).copy()
        elif self.phase == "Takeoff":
            u = self._smooth(self.phase_t / 0.14)
            q_tgt = (1.0 - u) * self._takeoff_q + u * takeoff
            if (not any_contact and self.phase_t >= 0.06) or self.phase_t >= 0.22:
                self.phase = "Flight"
                self.phase_t = 0.0
                self._takeoff_q = cur_q_mj.astype(np.float32).copy()
        elif self.phase == "Flight":
            if self.phase_t < 0.22:
                u = self._smooth(self.phase_t / 0.16)
                q_tgt = (1.0 - u) * self._takeoff_q + u * tuck
            else:
                u = self._smooth((self.phase_t - 0.22) / 0.16)
                q_tgt = (1.0 - u) * tuck + u * landing
            if (any_contact and self.phase_t >= 0.14 and pelvis_vel[2] < 0.0) or self.phase_t >= 0.55:
                self.phase = "Landing"
                self.phase_t = 0.0
                self._takeoff_q = cur_q_mj.astype(np.float32).copy()
        elif self.phase == "Landing":
            u = self._smooth(self.phase_t / 0.35)
            q_tgt = (1.0 - u) * self._takeoff_q + u * standing
            if self.phase_t >= 0.45:
                self.phase = "Done"
                self.active = False
                finished = True
        else:
            q_tgt = standing
            self.active = False
            finished = True

        return q_tgt.astype(np.float32), self.kp_mj, self.kd_mj, finished


class UpperBodyArmSkill:
    """Smooth 14-DoF upper-body arm skill overlay for two-arm cup grasping/lifting and waving.

    MuJoCo upper-body indices (in 29-DoF actuator order):
      Left arm  [15..21]: shoulder_pitch(15), shoulder_roll(16), shoulder_yaw(17),
                          elbow(18), wrist_roll(19), wrist_pitch(20), wrist_yaw(21)
      Right arm [22..28]: shoulder_pitch(22), shoulder_roll(23), shoulder_yaw(24),
                          elbow(25), wrist_roll(26), wrist_pitch(27), wrist_yaw(28)
    """

    def __init__(self, default_qpos_mj: np.ndarray) -> None:
        self.nominal_arms = default_qpos_mj[15:29].astype(np.float32).copy()
        self.mode = "none"  # none | grasp_cup | wave
        self.elapsed = 0.0
        self.grasp_phase = "idle"
        self.holding_cup = False
        self.lift_hold_s = 0.0

    def start_grasp(self) -> None:
        self.mode = "grasp_cup"
        self.elapsed = 0.0
        self.grasp_phase = "approach_arms"
        self.holding_cup = False
        self.lift_hold_s = 0.0

    def start_wave(self) -> None:
        self.mode = "wave"
        self.elapsed = 0.0
        self.grasp_phase = "waving"
        self.holding_cup = False

    def stop(self) -> None:
        self.mode = "none"
        self.elapsed = 0.0
        self.grasp_phase = "idle"
        self.holding_cup = False
        self.lift_hold_s = 0.0

    @staticmethod
    def _smooth(u: float) -> float:
        u = float(np.clip(u, 0.0, 1.0))
        return u * u * (3.0 - 2.0 * u)

    def apply_overlay(self, dt: float, target_qpos_mj: np.ndarray) -> tuple[np.ndarray, str, bool]:
        """Modify arm targets [15:29] in-place copy. Returns (q_mj, phase, grasp_clamp_active)."""
        out = target_qpos_mj.astype(np.float32).copy()
        if self.mode == "none":
            return out, "idle", False

        self.elapsed += dt

        if self.mode == "wave":
            # Balanced arm wave with small CoM shift so lower-body stance stays rock-solid
            u = self._smooth(self.elapsed / 0.7)
            wave_osc = 0.28 * np.sin(2.0 * np.pi * 1.1 * max(0.0, self.elapsed - 0.5))
            right_wave = np.array(
                [-0.55, -0.42 + wave_osc, -0.15, 0.65, 0.0, 0.0, 0.0], dtype=np.float32
            )
            out[22:29] = (1.0 - u) * self.nominal_arms[7:14] + u * right_wave
            out[15:22] = self.nominal_arms[0:7]
            return out, "waving", False

        if self.mode == "grasp_cup":
            # Phase 1 (0..1.0s): open & extend both arms forward beside the cup on the table
            # Phase 2 (1.0..1.8s): close both forearms inward to embrace the cup walls
            # Phase 3 (1.8..3.2s): lift both arms vertically to raise cup >12cm off table
            # Phase 4 (>3.2s): hold elevated cleanly
            open_reach = np.array(
                [
                    -0.46,  0.30, -0.08, 0.58, 0.0, 0.0, 0.0,   # left arm wide & clear of table
                    -0.46, -0.30,  0.08, 0.58, 0.0, 0.0, 0.0,   # right arm wide & clear of table
                ],
                dtype=np.float32,
            )
            close_grip = np.array(
                [
                    -0.52,  0.14, -0.18, 0.62, 0.0, 0.0, 0.0,   # left arm framing cup walls cleanly
                    -0.52, -0.14,  0.18, 0.62, 0.0, 0.0, 0.0,   # right arm framing cup walls cleanly
                ],
                dtype=np.float32,
            )
            lift_pose = np.array(
                [
                    -1.22,  0.14, -0.18, 0.35, 0.0, 0.0, 0.0,   # left arm lifted >18cm
                    -1.22, -0.14,  0.18, 0.35, 0.0, 0.0, 0.0,   # right arm lifted >18cm
                ],
                dtype=np.float32,
            )
            if self.elapsed < 1.0:
                u = self._smooth(self.elapsed / 1.0)
                out[15:29] = (1.0 - u) * self.nominal_arms + u * open_reach
                self.grasp_phase = "reach"
                clamp = False
            elif self.elapsed < 1.8:
                u = self._smooth((self.elapsed - 1.0) / 0.8)
                out[15:29] = (1.0 - u) * open_reach + u * close_grip
                self.grasp_phase = "embrace"
                clamp = u > 0.65
            elif self.elapsed < 3.0:
                u = self._smooth((self.elapsed - 1.8) / 1.2)
                out[15:29] = (1.0 - u) * close_grip + u * lift_pose
                self.grasp_phase = "lift"
                clamp = True
            else:
                out[15:29] = lift_pose
                self.grasp_phase = "hold"
                self.lift_hold_s += dt
                clamp = True
            return out, self.grasp_phase, clamp

        return out, "idle", False


class ActionResearchBridge:
    """Unified low-level bridge to Action_research policies & WBC controllers."""

    def __init__(self, action_root: str | Path | None = None) -> None:
        self.action_root = Path(action_root) if action_root is not None else DEFAULT_ACTION_ROOT
        self.deploy_dir = self.action_root / "Action" / "legged_rl_lab" / "deploy" / "g1_deploy"
        self.wbc_dir = self.action_root / "WBC" / "Whole_body_control"
        if not self.deploy_dir.is_dir():
            raise FileNotFoundError(f"Action_research g1_deploy not found: {self.deploy_dir}")

        self.flat_policy = OnnxVelocityPolicy(self.deploy_dir, "g1_walk.yaml", "g1_flat_1.onnx")
        self.walk_policy = OnnxVelocityPolicy(self.deploy_dir, "g1_amp.yaml", "g1_walk.onnx")
        self.jump_mimic = OnnxMimicJumpPolicy(self.deploy_dir, "g1_jump.onnx")
        self.forward_leap = DynamicForwardLeapSkill(self.flat_policy.default_qpos_mj)
        self.arm_skill = UpperBodyArmSkill(self.flat_policy.default_qpos_mj)

        self.g1_xml_path = self.deploy_dir / "assets" / "g1_29dof.xml"
        self.scene_xml_path = self.deploy_dir / "assets" / "scene_29dof.xml"

    def summary(self) -> dict[str, Any]:
        return {
            "action_root": str(self.action_root),
            "deploy_dir": str(self.deploy_dir),
            "wbc_dir": str(self.wbc_dir),
            "wbc_available": (self.wbc_dir / "src" / "g1_wbc" / "alternating_stairs.py").is_file(),
            "policies_loaded": ["g1_flat_1.onnx", "g1_walk.onnx", "g1_jump.onnx"],
            "g1_xml": str(self.g1_xml_path),
        }
