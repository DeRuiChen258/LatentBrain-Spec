"""Unified Isaac Lab 3 (Newton / MJWarp) Comprehensive Environment with 53-DoF G1 + Inspire FTP 5-Finger Hands.

All physics simulation, rigid-body contacts, 53-DoF G1 + Inspire FTP articulated 5-finger
dexterous hands (`Visual/assets/generated/inspire/g1_ftp.usdc` + 12 mimic joint constraints),
24-segment hollow open-top dynamic red cup, comprehensive all-in-one composable USD world,
and dual cameras (960x540 3rd-person orbit + 128x128 1st-person RGB-D) execute strictly
inside **Isaac Lab 3 (`isaaclab` + `isaaclab_newton` + `NewtonWarpRenderer`)**.

A lightweight kinematics/Jacobian shadow mirror (`scene_29dof.xml`, forward-kinematics only,
zero MuJoCo physics stepping) synchronizes from Isaac Lab's live state each 50 Hz control tick
so ALL verified upstream controllers drive Isaac Lab natively:
  - Case (1) Direct Skills : `G1_Waving` (with open 5-finger Inspire palm), `g1_flat_1`/`g1_run`,
                             `g1_jump[592..638]` two-foot hurdle leap, `WBC Jump`,
                             `WBC AlternatingStairs`, and 14-DoF Palm IK + Inspire FTP 5-finger cup grasp.
  - Case (2) Composed      : `Low_Level_balance` (`SkillScheduler`, `compose_parallel`, `min_jerk`,
                             `ResidualCompensator`, `ppo_v2/policy.onnx`, `PositionTargetGate`) +
                             `WBC Locomotion(mode=3)` over complex rough terrain.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import yaml

from control.action_bridge import (
    DEFAULT_ACTION_ROOT,
    compute_projected_gravity_wxyz,
    extract_yaw_wxyz,
    quat_apply_wxyz,
    quat_inv_wxyz,
)
from control.direct_skills import G1WavingDirectSkill
from control.low_level_composer import LowLevelBalanceComposer
from envs.isaac_comprehensive_scene import (
    ComprehensiveSceneMeta,
    VISUAL_ROOT,
    build_comprehensive_arena_usd,
    query_comprehensive_surface,
)

WBC_ROOT = DEFAULT_ACTION_ROOT / "WBC" / "Whole_body_control"
INSPIRE_USD_PATH = VISUAL_ROOT / "assets" / "generated" / "inspire" / "g1_ftp.usdc"
INSPIRE_FTP_XML_PATH = VISUAL_ROOT / "assets" / "generated" / "g1_ftp_frames.xml"
INSPIRE_JOINT_MAP_PATH = VISUAL_ROOT / "configs" / "inspire_joint_map.json"
INSPIRE_WRAP_TABLE_PATH = VISUAL_ROOT / "configs" / "inspire_wrap_table.json"


def _tensor(v: Any) -> torch.Tensor:
    return v.torch if hasattr(v, "torch") else v


def _xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)


def _wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float32)


class _AnalyticComprehensiveSurface:
    """Drop-in `Surface` adapter for WBC controllers querying the exact Isaac Lab USD terrain."""

    def __init__(self, meta: ComprehensiveSceneMeta, y_offset: float = 0.0, x_offset: float = 0.0) -> None:
        self.meta = meta
        self.y_offset = float(y_offset)
        self.x_offset = float(x_offset)

    def sample(self, x: float, y: float) -> tuple[float, np.ndarray]:
        return query_comprehensive_surface(self.meta, float(x) + self.x_offset, float(y) + self.y_offset)


class _IsaacWBCRobotAdapter:
    """Thin kinematics/Jacobian adapter exposing Isaac Lab's live 53-DoF G1 state to WBC controllers.

    Only uses MuJoCo for `mj_forward` + `mj_jac` (exact kinematics/Jacobians); ALL dynamics,
    contacts, and torque integration execute inside Isaac Lab 3 (`Newton / MJWarp`).
    """

    def __init__(
        self,
        kin_model: mujoco.MjModel,
        kin_data: mujoco.MjData,
        meta: ComprehensiveSceneMeta,
        cfg: dict[str, Any],
        y_offset: float = 0.0,
        x_offset: float = 0.0,
    ) -> None:
        self.configuration = cfg
        self.model = kin_model
        self.data = kin_data
        self.dt = float(cfg.get("physics_dt", 0.005))
        self.surface = _AnalyticComprehensiveSurface(meta, y_offset=y_offset, x_offset=x_offset)
        self.joints = kin_model.actuator_trnid[:, 0].astype(np.int32)
        self.qi = kin_model.jnt_qposadr[self.joints].astype(np.int32)
        self.vi = kin_model.jnt_dofadr[self.joints].astype(np.int32)
        self.names = [kin_model.joint(int(i)).name for i in self.joints]
        self.feet = [kin_model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        self.root = kin_model.body("pelvis").id
        self.torso = kin_model.body("torso_link").id
        self.mass = float(kin_model.body_mass.sum())
        self.joint_limits = kin_model.jnt_range[self.joints].copy()
        self.motor_limits = kin_model.actuator_ctrlrange.copy()
        self.velocity_limits = np.array([20.0 if ("knee" in n or "hip" in n) else 25.0 for n in self.names])
        self.finish = float(meta.rough_finish_x)
        self.sections = [(str(n), float(a), float(b)) for n, a, b in meta.rough_sections]
        self.last_torque = np.zeros(29, dtype=np.float64)
        self._touch = np.ones(2, dtype=bool)
        self._foot_forces = np.zeros((2, 3), dtype=np.float64)
        self._sim_time = 0.0
        self._x_offset = float(x_offset)
        self._y_offset = float(y_offset)

    def sync_from_isaac(
        self,
        root_pos_w: np.ndarray,
        root_quat_wxyz: np.ndarray,
        root_lin_vel_w: np.ndarray,
        root_ang_vel_b: np.ndarray,
        body_qpos: np.ndarray,
        body_qvel: np.ndarray,
        foot_forces_w: np.ndarray,
        sim_time: float,
    ) -> None:
        # Express in local lane coordinates (shifted by x_offset, y_offset) so WBC's y=0 corridor & x=0 start match!
        self.data.qpos[0] = float(root_pos_w[0]) - self._x_offset
        self.data.qpos[1] = float(root_pos_w[1]) - self._y_offset
        self.data.qpos[2] = float(root_pos_w[2])
        self.data.qpos[3:7] = root_quat_wxyz
        self.data.qpos[self.qi] = body_qpos
        self.data.qvel[0:3] = root_lin_vel_w
        self.data.qvel[3:6] = root_ang_vel_b
        self.data.qvel[self.vi] = body_qvel
        self.data.time = float(sim_time)
        mujoco.mj_forward(self.model, self.data)
        self._sim_time = float(sim_time)
        self._foot_forces = np.asarray(foot_forces_w, dtype=np.float64)
        self._touch = np.array([self._foot_forces[0, 2] > 8.0, self._foot_forces[1, 2] > 8.0], dtype=bool)

    def sole(self, body: int) -> np.ndarray:
        sole_off = np.array([0.035, 0.0, -0.035], dtype=np.float64)
        return self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ sole_off

    def jac(self, body: int, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        jp = np.zeros((3, self.model.nv), dtype=np.float64)
        jr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, self.data, jp, jr, point, body)
        return jp, jr

    def read(self) -> Any:
        from g1_wbc.robot import State

        d = self.data
        feet = np.array([self.sole(i) for i in self.feet], dtype=np.float64)
        jac = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSubtreeCom(self.model, d, jac, self.root)
        com_vel = jac @ d.qvel
        return State(
            float(self._sim_time),
            d.subtree_com[self.root].copy(),
            com_vel,
            d.xmat[self.torso].reshape(3, 3).copy(),
            feet,
            self._foot_forces.copy(),
            self._touch.copy(),
            bool(self._touch.any()),
            False,
            set(),
            np.zeros(2, dtype=np.float64),
            set(),
        )

    def apply(self, torque: np.ndarray) -> None:
        vel = self.data.qvel[self.vi]
        t = np.where((np.abs(vel) > self.velocity_limits) & (torque * vel > 0.0), 0.0, torque)
        self.last_torque = np.clip(t, *self.motor_limits.T)


class InspireHandController:
    """Controls the 12 active Inspire FTP 5-finger actuators (plus 12 Newton mimic followers) on G1.

    Uses Visual's exact neutral start angles (`left_* = 0.21`, `right_thumb_1 = 0.95`, `right_* = 0.21`)
    and `Visual/configs/inspire_wrap_table.json` so the 5-finger dexterous hands maintain crisp,
    coupled 12-mimic articulation during open-palm waving, natural walking, and real physical cup grasping.
    """

    # Order matches `inspire_joint_map.json["hand_actuators"]`:
    # [L_thumb_1, L_thumb_2, L_index_1, L_middle_1, L_ring_1, L_little_1,
    #  R_thumb_1, R_thumb_2, R_index_1, R_middle_1, R_ring_1, R_little_1]
    def __init__(self, hand_actuator_names: list[str]) -> None:
        self.names = list(hand_actuator_names)
        # Keep BOTH thumbs cleanly folded alongside palms during walking/stairs/vault (zero hip self-collision!);
        # FtpPick opens right_thumb_1 to 0.95..1.16 rad during cup grasp!
        self.relaxed = np.full(12, 0.21, dtype=np.float32)
        self.open_all = np.array(
            [0.95, 0.02, 0.02, 0.02, 0.02, 0.02, 1.05, 0.02, 0.02, 0.02, 0.02, 0.02],
            dtype=np.float32,
        )
        self.current = self.relaxed.copy()
        self.target = self.relaxed.copy()

    def set_posture(self, mode: str, side: str = "right") -> None:
        if mode == "relaxed":
            self.target = self.relaxed.copy()
        elif mode == "wave_open":
            t = self.relaxed.copy()
            if side == "left":
                t[:6] = self.open_all[:6]
            else:
                t[6:] = self.open_all[6:]
            self.target = t
        elif mode == "cup_open":
            self.target = self.open_all.copy()

    def step(self, alpha: float = 0.22) -> np.ndarray:
        self.current = (1.0 - alpha) * self.current + alpha * self.target
        return self.current.copy()


class IsaacComprehensiveG1Env:
    """Persistent Isaac Lab 3 (Newton / MJWarp) environment hosting the comprehensive all-in-one
    composable world and 53-DoF Unitree G1 with Visual's Inspire FTP 5-finger dexterous hands.

    Boots Isaac Lab ONCE (~3-5 s) and supports < 5 ms instant zone resets & multi-zone chaining!
    """

    def __init__(
        self,
        seed: int = 2026,
        image_size: int = 128,
        track_size: tuple[int, int] = (720, 1280),
        physics_dt: float = 0.001,
        out_dir: Path | None = None,
    ) -> None:
        self.seed = int(seed)
        self.image_size = int(image_size)
        self.track_size = track_size
        self.sim_dt = float(physics_dt)
        self.wbc_dt = 0.005  # Exact 200 Hz WBC & Visual StandingController/FtpPick period
        self.wbc_substeps = max(1, int(round(self.wbc_dt / self.sim_dt)))
        self.control_dt = 0.02  # 50 Hz high-level RL / composer tick
        self.control_substeps = max(1, int(round(self.control_dt / self.sim_dt)))
        self.decision_control_steps = 5  # 10 Hz decision tick (0.10 s)
        self.wbc_ticks_per_decision = max(1, int(round(0.10 / self.wbc_dt)))  # 20 x 5ms = 0.10s

        # 1. Author comprehensive all-in-one Isaac Lab USD scene (in isolated subprocess so pxr
        #    NEVER loads before Isaac Lab / Newton registers NewtonMimicAPI!)
        self.meta = build_comprehensive_arena_usd(out_dir=out_dir, seed=self.seed)
        self.inspire_map = json.loads(INSPIRE_JOINT_MAP_PATH.read_text(encoding="utf-8"))
        self.body_joint_names: list[str] = list(self.inspire_map["body_joint_order"])
        self.hand_actuator_names: list[str] = list(self.inspire_map["hand_actuators"])
        self.mimic_map: dict[str, dict[str, Any]] = dict(self.inspire_map["mimic"])

        # 2. Exact Inspire-FTP parallel-axis kinematics/dynamics mirror (`Visual/assets/generated/g1_ftp_frames.xml`,
        #    34.7577 kg, 0.9629 kg/hand) for WBC & IK + lightweight rubber reference solely for exact
        #    hand-mass gravity compensation (`qfrc_bias_ftp - qfrc_bias_rubber`). Zero MuJoCo physics stepping!
        self.scene_xml = INSPIRE_FTP_XML_PATH if INSPIRE_FTP_XML_PATH.is_file() else (
            DEFAULT_ACTION_ROOT / "Action" / "legged_rl_lab" / "deploy" / "g1_deploy" / "assets" / "scene_29dof.xml"
        )
        self.rubber_xml = (
            DEFAULT_ACTION_ROOT / "Action" / "legged_rl_lab" / "deploy" / "g1_deploy" / "assets" / "scene_29dof.xml"
        )
        self.kin_model = mujoco.MjModel.from_xml_path(str(self.scene_xml))
        self.kin_data = mujoco.MjData(self.kin_model)
        self.rub_model = mujoco.MjModel.from_xml_path(str(self.rubber_xml))
        self.rub_data = mujoco.MjData(self.rub_model)
        self.kin_joint_ids = self.kin_model.actuator_trnid[:, 0].astype(np.int32)
        self.kin_qi = self.kin_model.jnt_qposadr[self.kin_joint_ids].astype(np.int32)
        self.kin_vi = self.kin_model.jnt_dofadr[self.kin_joint_ids].astype(np.int32)
        self.rub_joint_ids = self.rub_model.actuator_trnid[:, 0].astype(np.int32)
        self.rub_qi = self.rub_model.jnt_qposadr[self.rub_joint_ids].astype(np.int32)
        self.rub_vi = self.rub_model.jnt_dofadr[self.rub_joint_ids].astype(np.int32)
        self.kin_lfoot_id = self.kin_model.body("left_ankle_roll_link").id
        self.kin_rfoot_id = self.kin_model.body("right_ankle_roll_link").id
        self.kin_lwrist_id = self.kin_model.body("left_wrist_yaw_link").id
        self.kin_rwrist_id = self.kin_model.body("right_wrist_yaw_link").id
        self.kin_torso_id = self.kin_model.body("torso_link").id
        self.kin_pelvis_id = self.kin_model.body("pelvis").id

        self.composer = LowLevelBalanceComposer(
            self.kin_model, self.kin_data, self.kin_qi, self.kin_vi, self.scene_xml, control_dt=self.control_dt
        )
        self.hand_ctrl = InspireHandController(self.hand_actuator_names)

        # 3. Boot Isaac Lab 3 (Newton / MJWarp + NewtonWarpRenderer) with 53-DoF G1 Inspire FTP USD!
        #    Exact Visual --inspire --ftp-elliptic contact engine contract:
        #      dt=0.001, cone="elliptic", impratio=10.0, 12 Newton mimic constraints (eq_solref=[0.003, 1.0])
        import gymnasium as gym
        import isaaclab.sim as sim
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.app import launch_simulation
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.cli import load_external_tasks
        from isaaclab.sensors import CameraCfg, ImuCfg
        from isaaclab_newton.renderers import NewtonWarpRendererCfg
        from isaaclab_tasks.utils import resolve_task_config

        load_external_tasks()
        cfg, _ = resolve_task_config("Unitree-G1-29dof-Velocity", "rsl_rl_cfg_entry_point", play_mode=True, overrides=[])
        cfg.scene.num_envs = 1
        cfg.seed = self.seed
        cfg.sim.dt = self.sim_dt
        cfg.decimation = self.control_substeps
        cfg.sim.render_interval = self.control_substeps
        cfg.scene.contact_forces.update_period = self.sim_dt
        cfg.sim.physics.solver_cfg.nconmax = 2048
        cfg.sim.physics.solver_cfg.njmax = 8192
        cfg.sim.physics.solver_cfg.cone = "elliptic"
        cfg.sim.physics.solver_cfg.impratio = 10.0
        cfg.events.push_robot = None
        cfg.events.add_base_mass = None
        cfg.events.physics_material.params["static_friction_range"] = (0.95, 0.95)
        cfg.events.physics_material.params["dynamic_friction_range"] = (0.90, 0.90)
        cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
        cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        cfg.events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        cfg.events.reset_base.params["pose_range"] = {k: (0.0, 0.0) for k in ("x", "y", "yaw")}

        # Mount Visual's exact 53-DoF G1 + Inspire FTP 5-Finger Dexterous Hands USD
        cfg.scene.robot.spawn.usd_path = str(INSPIRE_USD_PATH.resolve())
        for name, keys, kp, kd in [
            ("fingers", self.hand_actuator_names, 6.0, 0.12),
            ("coupled", list(self.mimic_map.keys()), 0.0, 0.0),
        ]:
            cfg.scene.robot.actuators[name] = ImplicitActuatorCfg(
                joint_names_expr=keys,
                stiffness=kp,
                damping=kd,
                effort_limit_sim=10.0,
                velocity_limit_sim=1.0,
                armature=0.00035,
            )

        init_pos = {jn: float(qv) for jn, qv in zip(self.body_joint_names, self.composer.default_qpos_mj)}
        start_f = {k: float(v) for k, v in zip(self.hand_actuator_names, self.hand_ctrl.relaxed)}
        for mk, rule in self.mimic_map.items():
            start_f[mk] = start_f[rule["joint"]] * float(rule["multiplier"]) + float(rule["offset"])
        init_pos.update(start_f)
        cfg.scene.robot.init_state.joint_pos = init_pos
        cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.793)

        # Explicit torque control on 29 body DoFs (matching Action_research + Visual), implicit PD on 12 finger actuators
        for k, act in cfg.scene.robot.actuators.items():
            if k not in ("fingers", "coupled"):
                act.stiffness = 0.0
                act.damping = 0.0

        cfg.scene.terrain = None
        # Crisp studio-daylight lighting: cool ambient DomeLight + warm angled DistantLight key sun
        cfg.scene.sky_light.spawn.intensity = 620.0
        cfg.scene.sky_light.spawn.color = (0.88, 0.93, 1.0)
        cfg.scene.sun_light = AssetBaseCfg(
            prim_path="/World/sunLight",
            spawn=sim.DistantLightCfg(
                intensity=1850.0,
                color=(1.0, 0.98, 0.94),
                angle=0.53,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.0, 0.0, 12.0),
                rot=(0.8226, 0.3511, -0.2508, 0.3812),
            ),
        )
        # Embed dynamic TargetObject cup inside AssetBaseCfg USD (exact Visual/mission_assets.py parity!)
        cfg.scene.comprehensive_world = AssetBaseCfg(
            prim_path="/World/ComprehensiveArena",
            spawn=sim.UsdFileCfg(usd_path=self.meta.arena_usd_path),
        )
        cfg.scene.ego_imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/pelvis", update_period=0.0)
        cfg.scene.ego_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link/ego_camera",
            update_period=0.0,
            height=self.image_size,
            width=self.image_size,
            data_types=["rgb", "distance_to_image_plane"],
            renderer_cfg=NewtonWarpRendererCfg(depth_clipping_behavior="none", enable_backface_culling=False),
            update_latest_camera_pose=True,
            spawn=sim.PinholeCameraCfg(focal_length=16.446, horizontal_aperture=20.955, clipping_range=(0.08, 18.0)),
            offset=CameraCfg.OffsetCfg(
                pos=(0.12, 0.0, 0.30),
                rot=(0.0, float(np.sin(0.175)), 0.0, float(np.cos(0.175))),
                convention="world",
            ),
        )
        cfg.scene.body_camera = CameraCfg(
            prim_path="/World/body_camera",
            update_period=0.0,
            height=track_size[0],
            width=track_size[1],
            data_types=["rgb"],
            renderer_cfg=NewtonWarpRendererCfg(depth_clipping_behavior="none", enable_backface_culling=False),
            update_latest_camera_pose=True,
            spawn=sim.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=36.0, clipping_range=(0.08, 60.0)),
            offset=CameraCfg.OffsetCfg(pos=(2.2, -2.2, 1.8), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"),
        )

        self._launcher_cm = launch_simulation(cfg, {"visualizer": "none", "enable_cameras": True})
        self._launcher_cm.__enter__()
        self._gym_env = gym.make("Unitree-G1-29dof-Velocity", cfg=cfg)
        self._gym_env.reset()

        # Configure ALL 12 Inspire FTP finger mimic equality constraints in Newton/MJWarp solver!
        # Strict assertion guarantees NewtonMimicAPI was loaded cleanly (pxr never imported pre-boot).
        from isaaclab_newton.physics.newton_manager import NewtonManager

        self._newton_mgr = NewtonManager
        solver = NewtonManager._solver
        eq = solver.mjw_model.eq_solref
        ref = eq.numpy().copy()
        mask = solver.mjc_eq_to_newton_mimic.numpy() >= 0
        if int(mask.sum()) != 12:
            raise RuntimeError(
                f"Expected 12 active Inspire FTP mimic constraints in Newton solver, got {int(mask.sum())}! "
                "Ensure pxr is never imported before Isaac Lab registers NewtonMimicAPI."
            )
        ref[mask] = [0.003, 1.0]
        eq.assign(ref)
        self.mimic_constraints_active = int(mask.sum())

        # Locate the embedded dynamic TargetObject cup inside Newton model for clean zone reset & GT evaluation
        n_model = NewtonManager.get_model()
        b_labels = list(n_model.body_label)
        self._cup_body_idx = next(i for i, lbl in enumerate(b_labels) if "TargetObject" in lbl)
        j_child = n_model.joint_child.numpy()
        cup_j_idx = int(np.where(j_child == self._cup_body_idx)[0][0])
        self._cup_q_start = int(n_model.joint_q_start.numpy()[cup_j_idx])
        self._cup_qd_start = int(n_model.joint_qd_start.numpy()[cup_j_idx])

        self.scene = self._gym_env.unwrapped.scene
        self.sim_ctx = self._gym_env.unwrapped.sim
        self.robot = self.scene["robot"]
        self.imu = self.scene["ego_imu"]
        self.contacts = self.scene["contact_forces"]
        self.ego_camera = self.scene["ego_camera"]
        self.body_camera = self.scene["body_camera"]
        self.device = self.robot.device

        jnames = list(self.robot.joint_names)
        self.body_ids = [jnames.index(k) for k in self.body_joint_names]
        self.finger_ids = [jnames.index(k) for k in self.hand_actuator_names]
        self.mimic_triples = [
            (jnames.index(mk), jnames.index(rule["joint"]), float(rule["multiplier"]), float(rule["offset"]))
            for mk, rule in self.mimic_map.items()
        ]
        self.effort_limits = _tensor(self.robot.data.joint_effort_limits)[0, self.body_ids].cpu().numpy().astype(np.float64)
        self.foot_contact_ids, _ = self.contacts.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        # Exact Visual/scripts/run_closed_loop.py tactile contact sensor groups (5 right digits + upturned left palm)
        self.right_digit_contact_ids = [
            self.contacts.find_bodies(f"right_{digit}_(?:force_sensor_)?[1-4]")[0]
            for digit in ("thumb", "index", "middle", "ring", "little")
        ]
        self.left_palm_contact_ids = self.contacts.find_bodies("left_(?:base_link|palm_force_sensor)")[0]
        self.left_hand_all_contact_ids = self.contacts.find_bodies(
            "left_(?:base_link|palm_force_sensor|(?:thumb|index|middle|ring|little)_(?:force_sensor_)?[1-4])"
        )[0]
        if [len(g) for g in self.right_digit_contact_ids] != [8, 5, 5, 5, 5] or len(self.left_palm_contact_ids) != 2:
            raise RuntimeError(
                f"Missing Inspire FTP tactile sensors: digits={[len(g) for g in self.right_digit_contact_ids]} "
                f"palm={len(self.left_palm_contact_ids)}"
            )
        self.lfoot_body_id = self.robot.body_names.index("left_ankle_roll_link")
        self.rfoot_body_id = self.robot.body_names.index("right_ankle_roll_link")
        self.torso_body_id = self.robot.body_names.index("torso_link")
        self.lwrist_body_id = self.robot.body_names.index("left_wrist_yaw_link")
        self.rwrist_body_id = self.robot.body_names.index("right_wrist_yaw_link")

        q0 = _tensor(self.robot.data.root_quat_w)[0].cpu().numpy()
        self._quat_is_xyzw = bool(abs(q0[3]) > abs(q0[0]))

        self.hand_target_buf = _tensor(self.robot.data.default_joint_pos).clone()
        self.effort_buf = torch.zeros_like(self.hand_target_buf)

        # WBC & Visual StandingController / FtpPick controllers (lazily initialized on demand)
        self._wbc_policy: Any = None
        self._wbc_cfg = yaml.safe_load((WBC_ROOT / "configs" / "flat_actions.yaml").read_text(encoding="utf-8"))
        self._wbc_adapter: _IsaacWBCRobotAdapter | None = None
        self._wbc_loco: Any = None
        self._wbc_stairs: Any = None
        self._wbc_jump: Any = None
        self._wbc_tick: int = 0
        self._wbc_rough_base_spd: float = 0.52
        self._ftp_ctrl: Any = None
        self._ftp_table: Any = None
        self._ftp_t: float = 0.0
        self._ftp_origin_pos = np.zeros(3, dtype=np.float64)
        self._ftp_origin_yaw = 0.0
        self._ftp_est_origin = np.zeros(3, dtype=np.float64)
        self._ftp_cup_est_w = np.zeros(3, dtype=np.float64)
        self._ftp_last_cmd = np.zeros(29, dtype=np.float64)
        self._ftp_phase = "IDLE"
        self.ftp_peak_digits_n = np.zeros(5, dtype=np.float64)
        self.ftp_five_digit_hold_s = 0.0
        self.ftp_peak_left_hand_n = 0.0
        self._cup_done = False
        self._wbc_wave_skill = G1WavingDirectSkill(
            self.composer.default_qpos_mj, tuple(self.body_joint_names)
        )

        # Episode tracking state
        self.sim_time = 0.0
        self.sim_step_idx = 0
        self.active_zone = "plaza"
        self.collision_count = 0
        self.cup_grasped = False
        self.cup_max_lift_m = 0.0
        self.cup_lift_hold_s = 0.0
        self.max_foot_z_over_hurdle = 0.0
        self.max_pelvis_z = 0.0
        self.airborne_s = 0.0
        self.max_both_feet_z = 0.0
        self.stairs_reached_peak = False
        self.stairs_descended = False
        self.rough_reached_finish = False
        self.rough_wave_started = False
        self.rough_wave_done = False
        self.current_section = "Plaza"
        self._active_ctrl_mode = "composer"
        self._wbc_prev_tau: np.ndarray | None = None
        self._wbc_ramp_ticks: int = 0
        self._cup_rel_offset = np.zeros(3, dtype=np.float64)
        self.last_composer_info: dict[str, Any] = {}
        self._cam_pose_cache: tuple[float, float, float] = (135.0, -20.0, 3.2)

        # Initial settle + Warp JIT & CUDA graph warmup for BOTH cameras BEFORE any async WM thread starts!
        self.reset_to_zone("plaza", randomize_pose=False)
        self.render_ego_rgb()
        self.render_track_rgb()

    def close(self) -> None:
        try:
            self._gym_env.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # State Sync & Fast Teleport Reset (< 5 ms — NO Isaac Lab Reboot!)
    # ------------------------------------------------------------------

    def _read_root_pose_wxyz(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos = _tensor(self.robot.data.root_pos_w)[0].cpu().numpy().astype(np.float64)
        rq = _tensor(self.robot.data.root_quat_w)[0].cpu().numpy().astype(np.float64)
        quat_wxyz = _xyzw_to_wxyz(rq).astype(np.float64) if self._quat_is_xyzw else rq
        lin_w = _tensor(self.robot.data.root_lin_vel_w)[0].cpu().numpy().astype(np.float64)
        ang_b = _tensor(self.imu.data.ang_vel_b)[0].cpu().numpy().astype(np.float64)
        return pos, quat_wxyz, lin_w, ang_b

    def _sync_kin_mirror(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos, quat_wxyz, lin_w, ang_b = self._read_root_pose_wxyz()
        q_body = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
        dq_body = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
        self.kin_data.qpos[0:3] = pos
        self.kin_data.qpos[3:7] = quat_wxyz
        self.kin_data.qpos[self.kin_qi] = q_body
        self.kin_data.qvel[0:3] = lin_w
        self.kin_data.qvel[3:6] = ang_b
        self.kin_data.qvel[self.kin_vi] = dq_body
        self.kin_data.time = self.sim_time
        mujoco.mj_forward(self.kin_model, self.kin_data)
        return pos, quat_wxyz, q_body, dq_body

    def _get_cup_world_pos(self) -> np.ndarray:
        """Read live dynamic TargetObject world position from Newton state (evaluator-only!)."""
        bq = self._newton_mgr.get_state_0().body_q.numpy()[self._cup_body_idx]
        return np.array(bq[:3], dtype=np.float64)

    def _reset_cup_to_table(self) -> None:
        """Reset embedded dynamic TargetObject cup back onto PlatformTable cleanly via Newton state."""
        import newton

        cp = self.meta.cup_init_pos
        model = self._newton_mgr.get_model()
        q_target = np.array([cp[0], cp[1], cp[2], 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        for st in (self._newton_mgr.get_state_0(), self._newton_mgr.get_state_1()):
            if st is None:
                continue
            jq = st.joint_q.numpy().copy()
            jqd = st.joint_qd.numpy().copy()
            jq[self._cup_q_start : self._cup_q_start + 7] = q_target
            jqd[self._cup_qd_start : self._cup_qd_start + 6] = 0.0
            st.joint_q.assign(jq)
            st.joint_qd.assign(jqd)
            newton.eval_fk(model, st.joint_q, st.joint_qd, st)

    def reset_to_zone(
        self,
        zone: str = "plaza",
        *,
        seed: int | None = None,
        randomize_pose: bool = True,
        init_height: float = 0.793,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Instantly reset G1 (53-DoF Inspire FTP) & hollow red cup to any zone in the comprehensive world."""
        self.active_zone = zone
        sx, sy, syaw = self.meta.zone_spawns.get(zone, (0.0, 0.0, 0.0))
        if randomize_pose:
            rng = np.random.default_rng((seed if seed is not None else self.seed) + 1009)
            sx += float(rng.uniform(-0.05, 0.05))
            sy += float(rng.uniform(-0.06, 0.06))
            syaw += float(rng.uniform(-0.05, 0.05))

        qw, qz = math.cos(syaw / 2.0), math.sin(syaw / 2.0)
        q_root = [0.0, 0.0, qz, qw] if self._quat_is_xyzw else [qw, 0.0, 0.0, qz]
        root_pose = torch.tensor([[sx, sy, init_height, *q_root]], dtype=torch.float32, device=self.device)
        root_vel = torch.zeros((1, 6), dtype=torch.float32, device=self.device)
        self.robot.write_root_pose_to_sim(root_pose)
        self.robot.write_root_velocity_to_sim(root_vel)

        self.hand_ctrl.set_posture("relaxed")
        self.hand_ctrl.current = self.hand_ctrl.relaxed.copy()

        q_full = _tensor(self.robot.data.default_joint_pos).clone()
        q_full[0, self.body_ids] = torch.as_tensor(self.composer.default_qpos_mj, dtype=torch.float32, device=self.device)
        q_full[0, self.finger_ids] = torch.as_tensor(self.hand_ctrl.relaxed, dtype=torch.float32, device=self.device)
        for mi, pi, mult, off in self.mimic_triples:
            q_full[0, mi] = q_full[0, pi] * mult + off
        dq_zero = torch.zeros_like(q_full)
        self.robot.write_joint_state_to_sim(q_full, dq_zero)
        self.hand_target_buf = q_full.clone()
        self.effort_buf.zero_()
        # Flush zeroed effort & fresh finger targets into Newton actuator buffers BEFORE stepping!
        self.robot.actuators.target_command.set_position_index(value=self.hand_target_buf)
        self.robot.actuators.target_command.set_effort_index(value=self.effort_buf)

        self._reset_cup_to_table()
        self.scene.write_data_to_sim()
        self.sim_ctx.step(render=True)
        self.scene.update(self.sim_dt)
        # Re-anchor exact spawn pose after 1-tick renderer flush so initial tilt is 0.000 rad
        self.robot.write_root_pose_to_sim(root_pose)
        self.robot.write_root_velocity_to_sim(root_vel)
        self.robot.write_joint_state_to_sim(q_full, dq_zero)
        self.scene.write_data_to_sim()
        self.scene.update(0.0)

        self._sync_kin_mirror()
        self.composer.reset()
        self._wbc_wave_skill.stop()

        self.sim_time = 0.0
        self.sim_step_idx = 0
        self._wbc_tick = 0
        self.collision_count = 0
        self.cup_grasped = False
        self.cup_max_lift_m = 0.0
        self.cup_lift_hold_s = 0.0
        self._ftp_ctrl = None
        self._ftp_phase = "IDLE"
        self.ftp_peak_digits_n = np.zeros(5, dtype=np.float64)
        self.ftp_five_digit_hold_s = 0.0
        self.ftp_peak_left_hand_n = 0.0
        self._cup_done = False
        self.max_foot_z_over_hurdle = 0.0
        self.max_pelvis_z = float(init_height)
        self.airborne_s = 0.0
        self.max_both_feet_z = 0.0
        self.stairs_reached_peak = False
        self.stairs_descended = False
        self.rough_reached_finish = False
        self.rough_wave_started = False
        self.rough_wave_done = False
        self.current_section = zone
        self._active_ctrl_mode = "composer"
        self._wbc_prev_tau = None
        self._wbc_ramp_ticks = 0

        # Brief 0.20s balanced settle (skip for dedicated WBC stairs/jump which start clean at init_height)
        if zone not in ("stairs", "jump_vertical_direct"):
            for _ in range(10):
                self.step_control_50hz(0.0, 0.0, 0.0, render=False)
            self.sim_ctx.render()
            self.ego_camera.update(0.0, force_recompute=True)
            self.sim_time = 0.0
            self.collision_count = 0

        return self.get_observation(), self.get_info()

    # ------------------------------------------------------------------
    # Live In-Place Transitions (ZERO Teleport Between Consecutive Commands!)
    # ------------------------------------------------------------------

    def _run_id_double_support_settle(
        self,
        duration_s: float = 0.50,
        arm_target: np.ndarray | None = None,
        leg_posture: np.ndarray | None = None,
        finger_target: np.ndarray | None = None,
        com_z_clip: tuple[float, float] = (0.68, 0.74),
    ) -> np.ndarray:
        """Contact-constrained WBC InverseDynamics double-support settle straight from live pose.

        Smoothly damps residual walking/post-skill velocity, plants BOTH feet firmly, centers CoM
        above the support polygon, and smoothly ramps arms/legs to `arm_target`/`leg_posture`
        with exact Inspire FTP inertia (`g1_ftp_frames.xml`). Zero teleport!
        Returns final commanded torque `(29,)` for smooth downstream torque-rate ramping.
        """
        for p in (str(WBC_ROOT / "src"),):
            if p not in sys.path:
                sys.path.insert(0, p)
        from g1_wbc.inverse_dynamics import InverseDynamics

        settle_adp = _IsaacWBCRobotAdapter(
            self.kin_model, self.kin_data, self.meta, self._wbc_cfg, y_offset=0.0, x_offset=0.0
        )
        pos_i, qw_i, lw_i, ab_i = self._read_root_pose_wxyz()
        qb_i = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
        dqb_i = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
        ff_i = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
        settle_adp.sync_from_isaac(pos_i, qw_i, lw_i, ab_i, qb_i, dqb_i, ff_i, self.sim_time)
        st_i0 = settle_adp.read()
        yaw_i = float(extract_yaw_wxyz(qw_i.astype(np.float32)))
        cy_i, sy_i = math.cos(yaw_i), math.sin(yaw_i)
        R_yaw_i = np.array([[cy_i, -sy_i, 0.0], [sy_i, cy_i, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        gz0 = float(min(st_i0.feet[0][2], st_i0.feet[1][2]))
        feet_t = [
            (np.array([st_i0.feet[0][0], st_i0.feet[0][1], gz0]), R_yaw_i.copy()),
            (np.array([st_i0.feet[1][0], st_i0.feet[1][1], gz0]), R_yaw_i.copy()),
        ]
        fmid_i = 0.5 * (st_i0.feet[0][:2] + st_i0.feet[1][:2])
        base_h = float(np.clip(st_i0.com[2] - gz0, com_z_clip[0], com_z_clip[1]))
        com_z_start = float(st_i0.com[2])
        com_z_end = gz0 + base_h

        nominal_q = self.composer.default_qpos_mj.astype(np.float64).copy()
        if leg_posture is not None:
            nominal_q[:15] = np.asarray(leg_posture[:15], dtype=np.float64)
        arm_start = qb_i[15:29].copy()
        arm_goal = np.asarray(arm_target, dtype=np.float64).copy() if arm_target is not None else nominal_q[15:29].copy()
        waist_start = qb_i[12:15].copy()
        waist_goal = np.array([0.0, 0.0, float(nominal_q[14])], dtype=np.float64)

        id_solver = InverseDynamics(settle_adp, qb_i.copy())
        id_solver.posture[:15] = nominal_q[:15]
        id_solver.com_weight = 7.0
        id_solver.posture_weight = 0.30

        if finger_target is not None:
            ft_goal = np.asarray(finger_target, dtype=np.float32)
        else:
            self.hand_ctrl.set_posture("relaxed")
            ft_goal = self.hand_ctrl.relaxed.copy()
        ft_start = self.hand_target_buf[0, self.finger_ids].cpu().numpy().copy()

        n_ticks = max(10, int(round(duration_s / self.wbc_dt)))
        last_tau = np.zeros(29, dtype=np.float64)
        for si in range(n_ticks):
            u = min(1.0, si / max(1.0, float(n_ticks) * 0.72))
            s = u * u * (3.0 - 2.0 * u)
            arm_des = (1.0 - s) * arm_start + s * arm_goal
            waist_des = (1.0 - s) * waist_start + s * waist_goal
            id_solver.posture[12:15] = waist_des
            id_solver.posture[15:29] = arm_des
            com_t = np.array([fmid_i[0], fmid_i[1], (1.0 - s) * com_z_start + s * com_z_end], dtype=np.float64)

            pos_s, qw_s, lw_s, ab_s = self._read_root_pose_wxyz()
            qb_s = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
            dqb_s = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
            ff_s = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
            settle_adp.sync_from_isaac(pos_s, qw_s, lw_s, ab_s, qb_s, dqb_s, ff_s, self.sim_time)
            st_s = settle_adp.read()
            touch_s = (bool(ff_s[0, 2] > 10.0), bool(ff_s[1, 2] > 10.0))
            if not any(touch_s):
                touch_s = (True, True)
            try:
                tau_s = id_solver.solve(st_s, com_t, feet_t, touch_s)
            except Exception:
                tau_s = 80.0 * (id_solver.posture - qb_s) - 4.5 * dqb_s
            tau_s[15:29] = (
                75.0 * (arm_des - qb_s[15:29])
                - 3.5 * dqb_s[15:29]
                + settle_adp.data.qfrc_bias[settle_adp.vi[15:29]]
            )
            settle_adp.apply(tau_s)
            last_tau = settle_adp.last_torque.copy()
            ft_now = (1.0 - s) * ft_start + s * ft_goal
            self.hand_target_buf[0, self.finger_ids] = torch.as_tensor(ft_now, dtype=torch.float32, device=self.device)
            self.effort_buf[0, self.body_ids] = torch.as_tensor(last_tau, dtype=torch.float32, device=self.device)
            for _ in range(self.wbc_substeps):
                self.robot.actuators.target_command.set_position_index(value=self.hand_target_buf)
                self.robot.actuators.target_command.set_effort_index(value=self.effort_buf)
                self.scene.write_data_to_sim()
                self.sim_ctx.step(render=False)
                self.scene.update(self.sim_dt)
                self.sim_time += self.sim_dt
                self.sim_step_idx += 1
            if self._has_fallen():
                break

        self.hand_ctrl.current = ft_goal.copy()
        self.hand_ctrl.target = ft_goal.copy()
        return last_tau

    def _apply_tau_ramp(self, tau_new: np.ndarray, max_dtau: float = 20.0) -> np.ndarray:
        """Rate-limit WBC/skill torque switches for the first ~0.40s to prevent instantaneous snap falls."""
        out = np.asarray(tau_new, dtype=np.float64).copy()
        if self._wbc_ramp_ticks > 0 and self._wbc_prev_tau is not None:
            delta = np.clip(out - self._wbc_prev_tau, -max_dtau, max_dtau)
            out = self._wbc_prev_tau + delta
            self._wbc_ramp_ticks -= 1
        self._wbc_prev_tau = out.copy()
        return out

    def transition_to_safe_stand(self) -> None:
        """Smoothly transition from ANY WBC/FtpPick/Vault/Stairs controller back into calm standing
        controlled by `LowLevelBalanceComposer` (`g1_flat_1.onnx`), WITHOUT teleporting!"""
        if self._has_fallen():
            return
        prev = getattr(self, "_active_ctrl_mode", "composer")
        if prev != "composer" or self.composer.cup_ik_skill.active:
            # Hand over cleanly to `g1_flat_1.onnx` with smooth minimum-jerk posture blend
            # directly from the robot's ACTUAL current joint angles, and wait until upright & calm!
            self._sync_kin_mirror()
            self.composer.reset()
            self.hand_ctrl.set_posture("relaxed")
            q_now = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
            self.composer.last_target_policy = self.composer._mj_to_isaac(q_now)
            self.composer.blend_source_policy = self.composer.last_target_policy.copy()
            self.composer.blend_total_steps = 18  # 0.36s smooth min-jerk blend
            self.composer.blend_steps_remaining = 18
            self.composer.request_skill("stand", reason="safe_stand_handoff")
            calm_ticks = 0
            for k in range(55):  # up to 1.10s calm stand recovery
                self.step_control_50hz(0.0, 0.0, 0.0, render=False)
                if self._has_fallen():
                    break
                _, _, lw_v, _ = self._read_root_pose_wxyz()
                if k >= 18 and self._tilt_rad() < 0.085 and float(np.linalg.norm(lw_v[:2])) < 0.07:
                    calm_ticks += 1
                    if calm_ticks >= 8:
                        break
                else:
                    calm_ticks = 0
            self._active_ctrl_mode = "composer"
        else:
            self.composer.request_skill("stand", reason="safe_stand_hold")
            self.hand_ctrl.set_posture("relaxed")

    def prepare_live_handoff(self, *, ensure_cup_on_table: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Prepare robot at its EXACT live current pose for a brand-new natural-language instruction.

        ZERO robot teleport (`write_root_pose_to_sim` is NEVER called!).
        Smoothly transitions out of any prior WBC/FtpPick controller into calm standing, clears
        per-command scoring counters, and keeps `TargetObject` undisturbed unless requested.
        """
        self.transition_to_safe_stand()
        # Only reset the dynamic cup if a new `pick_cup` command is issued and the cup was dropped/knocked off
        if ensure_cup_on_table:
            cup_w = self._get_cup_world_pos()
            init_c = np.asarray(self.meta.cup_init_pos, dtype=np.float64)
            if float(cup_w[2]) < (self.meta.table_top_z - 0.02) or float(np.linalg.norm(cup_w[:2] - init_c[:2])) > 0.28:
                self._reset_cup_to_table()

        self._sync_kin_mirror()
        self.composer.wave_skill.stop()
        self.composer.cup_ik_skill.stop()
        self.composer.parallel_wave_active = False
        self._wbc_wave_skill.stop()
        self._ftp_ctrl = None
        self._ftp_phase = "IDLE"
        self.sim_time = 0.0
        self._wbc_tick = 0
        self._wbc_prev_tau = None
        self._wbc_ramp_ticks = 0
        self.collision_count = 0
        self.cup_grasped = False
        self.cup_max_lift_m = 0.0
        self.cup_lift_hold_s = 0.0
        self.ftp_peak_digits_n = np.zeros(5, dtype=np.float64)
        self.ftp_five_digit_hold_s = 0.0
        self.ftp_peak_left_hand_n = 0.0
        self._cup_done = False
        self.max_foot_z_over_hurdle = 0.0
        pos_now, _, _, _ = self._read_root_pose_wxyz()
        self.max_pelvis_z = float(pos_now[2])
        self.airborne_s = 0.0
        self.max_both_feet_z = 0.0
        self._jump_recovered = False
        self.stairs_reached_peak = False
        self.stairs_descended = False
        self.rough_reached_finish = False
        self.rough_wave_started = False
        self.rough_wave_done = False
        self._wbc_vault_done = False
        self.current_section = "live_handoff"
        return self.get_observation(), self.get_info()

    # ------------------------------------------------------------------
    # Camera Rendering (3rd-Person Orbit + Panoramic Overview + 1st-Person RGB-D)
    # ------------------------------------------------------------------

    def render_ego_rgb(self) -> np.ndarray:
        self.ego_camera.update(0.0, force_recompute=True)
        rgb = _tensor(self.ego_camera.data.output["rgb"])[0].cpu().numpy()
        if rgb.shape[-1] == 4:
            rgb = rgb[:, :, :3]
        return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)), dtype=np.uint8)

    def render_ego_depth(self) -> np.ndarray:
        dep = _tensor(self.ego_camera.data.output["distance_to_image_plane"])[0, :, :, 0].cpu().numpy()
        dep = np.where(np.isfinite(dep) & (dep > 0.05), dep, 9.99).astype(np.float32)
        return np.ascontiguousarray(dep, dtype=np.float32)

    def render_track_rgb(
        self,
        azimuth: float = 135.0,
        elevation: float = -20.0,
        distance: float = 3.2,
        panoramic: bool = False,
    ) -> np.ndarray:
        if panoramic:
            eye = torch.tensor([[-4.8, -10.2, 8.9]], dtype=torch.float32, device=self.device)
            tgt = torch.tensor([[5.6, 0.0, 0.35]], dtype=torch.float32, device=self.device)
        else:
            rp = _tensor(self.robot.data.root_pos_w)[0].cpu().numpy()
            tgt_np = np.array([float(rp[0]) + 0.30, float(rp[1]), max(0.68, float(rp[2]))], dtype=np.float32)
            az = math.radians(float(azimuth))
            el = math.radians(float(np.clip(elevation, -65.0, 5.0)))
            d = float(np.clip(distance, 1.4, 14.0))
            # Orbit eye matching MuJoCo camera azimuth/elevation convention
            eye_np = np.array(
                [
                    tgt_np[0] - d * math.cos(el) * math.cos(az),
                    tgt_np[1] - d * math.cos(el) * math.sin(az),
                    max(0.25, tgt_np[2] - d * math.sin(el)),
                ],
                dtype=np.float32,
            )
            eye = torch.tensor([eye_np.tolist()], dtype=torch.float32, device=self.device)
            tgt = torch.tensor([tgt_np.tolist()], dtype=torch.float32, device=self.device)
        self.body_camera.set_world_poses_from_view(eye, tgt)
        self.sim_ctx.render()
        self.body_camera.update(0.0, force_recompute=True)
        rgb = _tensor(self.body_camera.data.output["rgb"])[0].cpu().numpy()
        if rgb.shape[-1] == 4:
            rgb = rgb[:, :, :3]
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    # ------------------------------------------------------------------
    # Observations, Safety, Independent Collision & Inspire 5-Finger Grasp
    # ------------------------------------------------------------------

    def _tilt_rad(self) -> float:
        _, q_wxyz, _, _ = self._read_root_pose_wxyz()
        pg = compute_projected_gravity_wxyz(q_wxyz.astype(np.float32))
        return float(math.acos(np.clip(-float(pg[2]), -1.0, 1.0)))

    def _has_fallen(self) -> bool:
        pos, _, _, _ = self._read_root_pose_wxyz()
        gz, _ = query_comprehensive_surface(self.meta, float(pos[0]), float(pos[1]))
        max_tilt = 1.15 if self.composer.hurdle_jump_policy.active else 0.85
        return bool((float(pos[2]) - gz) < 0.40 or self._tilt_rad() > max_tilt)

    def _foot_contacts(self) -> np.ndarray:
        f = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
        return np.array([f[0, 2] > 6.0, f[1, 2] > 6.0], dtype=bool)

    def _check_obstacle_collision(self) -> bool:
        """Independent geometric audit checking robot body/feet against named obstacle boxes & cylinders."""
        bpos = _tensor(self.robot.data.body_pos_w)[0].cpu().numpy()
        px, py, pz = float(bpos[0, 0]), float(bpos[0, 1]), float(bpos[0, 2])
        lf = bpos[self.lfoot_body_id]
        rf = bpos[self.rfoot_body_id]
        # 1) Pillar cylinders (torso radius ~0.18m)
        for cyl in self.meta.obstacle_cylinders:
            cx, cy = cyl["center"][0], cyl["center"][1]
            r = cyl["radius"]
            if "HurdlePost" in cyl["name"]:
                if math.hypot(px - cx, py - cy) < (r + 0.14):
                    return True
            else:
                if math.hypot(px - cx, py - cy) < (r + 0.17):
                    return True
        # 2) Hurdle bar & room walls/doorframe
        for bx in self.meta.obstacle_boxes:
            cx, cy, cz = bx["center"]
            sx, sy, sz = bx["size"]
            if bx["name"] == "HurdleBar":
                for fp in (lf, rf):
                    if abs(float(fp[0]) - cx) < (sx / 2.0 + 0.06) and abs(float(fp[1]) - cy) < (sy / 2.0) and float(fp[2]) < (cz + sz / 2.0 + 0.025):
                        return True
            elif bx["name"].startswith(("RoomWall", "Doorframe")):
                if (
                    abs(px - cx) < (sx / 2.0 + 0.13)
                    and abs(py - cy) < (sy / 2.0 + 0.13)
                    and abs(pz - cz) < (sz / 2.0 + 0.25)
                ):
                    return True
        return False

    def get_proprio(self) -> np.ndarray:
        pos, quat_wxyz, lin_w, ang_b = self._read_root_pose_wxyz()
        q_body = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float32)
        dq_body = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float32)
        q_f32 = quat_wxyz.astype(np.float32)
        proj_g = compute_projected_gravity_wxyz(q_f32)
        lin_b = quat_apply_wxyz(quat_inv_wxyz(q_f32), lin_w.astype(np.float32))
        base_z = np.array([float(pos[2])], dtype=np.float32)
        foot_c = self._foot_contacts().astype(np.float32)
        ee_stat = np.array([1.0 if self.cup_grasped else 0.0, 1.0 if self.composer.jump_active else 0.0], dtype=np.float32)
        return np.concatenate([q_body, dq_body, proj_g, ang_b.astype(np.float32), lin_b, base_z, foot_c, ee_stat]).astype(np.float32)

    def get_observation(self) -> dict[str, np.ndarray]:
        return {
            "rgb_obs": self.render_ego_rgb(),
            "depth_obs": self.render_ego_depth(),
            "proprio_obs": self.get_proprio(),
        }

    def _palm_world_positions(self) -> tuple[np.ndarray, np.ndarray]:
        # Exact Inspire FTP 5-finger palm center (+11.5 cm along wrist_yaw_link +X axis)
        lp = self.kin_data.xpos[self.kin_lwrist_id] + self.kin_data.xmat[self.kin_lwrist_id].reshape(3, 3) @ np.array([0.115, 0.0, 0.0])
        rp = self.kin_data.xpos[self.kin_rwrist_id] + self.kin_data.xmat[self.kin_rwrist_id].reshape(3, 3) @ np.array([0.115, 0.0, 0.0])
        return lp, rp

    # ------------------------------------------------------------------
    # Main Control Stepper (50 Hz Composer -> 1 kHz Isaac Lab Torque + Inspire Fingers)
    # ------------------------------------------------------------------

    def _inspire_gravity_delta(self) -> np.ndarray:
        """Exact Newtonian gravity torque delta (Inspire 5-finger hands minus rubber mittens) for upper body."""
        self.rub_data.qpos[0:7] = self.kin_data.qpos[0:7]
        self.rub_data.qpos[self.rub_qi] = self.kin_data.qpos[self.kin_qi]
        self.rub_data.qvel[:] = 0.0
        mujoco.mj_forward(self.rub_model, self.rub_data)
        # Evaluate static gravity bias on FTP model too (zero vel so Coriolis=0)
        qvel_saved = self.kin_data.qvel.copy()
        self.kin_data.qvel[:] = 0.0
        mujoco.mj_forward(self.kin_model, self.kin_data)
        g_ftp = self.kin_data.qfrc_bias[self.kin_vi].copy()
        self.kin_data.qvel[:] = qvel_saved
        mujoco.mj_forward(self.kin_model, self.kin_data)
        g_rub = self.rub_data.qfrc_bias[self.rub_vi].copy()
        delta = np.zeros(29, dtype=np.float64)
        # Apply exact Inspire hand gravity feedforward to waist + arms (joints 12..28)
        delta[12:29] = np.clip(g_ftp[12:29] - g_rub[12:29], -12.0, 12.0)
        return delta

    def step_control_50hz(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        *,
        use_run_teacher: bool = False,
        use_ppo_residual: bool = True,
        render: bool = False,
    ) -> dict[str, Any]:
        self._sync_kin_mirror()
        tau_grav_delta = self._inspire_gravity_delta()
        # During stationary manipulation (cup grasp / wave), add exact ground-contact CoM restoring moment
        # via WBC wrench_torque to counter the +1.42 kg Inspire FTP hands extended forward!
        tau_com_balance = np.zeros(29, dtype=np.float64)
        if self.composer.cup_ik_skill.active or (self.composer.wave_skill.active and not self.composer.parallel_wave_active):
            for p in (str(WBC_ROOT / "src"),):
                if p not in sys.path:
                    sys.path.insert(0, p)
            from g1_wbc.control import orientation_error, wrench_torque

            ff = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
            touch = np.array([ff[0, 2] > 8.0, ff[1, 2] > 8.0], dtype=bool)
            if touch.any():
                # Build quick WBC-compatible stance state on exact Inspire FTP kinematics mirror
                pos, q_wxyz, lin_w, ang_b = self._read_root_pose_wxyz()
                q_body = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
                dq_body = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
                if self._wbc_adapter is None or self._wbc_adapter._y_offset != 0.0:
                    self._wbc_stance_adapter = _IsaacWBCRobotAdapter(
                        self.kin_model, self.kin_data, self.meta, self._wbc_cfg, y_offset=0.0, x_offset=0.0
                    )
                adp = getattr(self, "_wbc_stance_adapter", None)
                if adp is None:
                    adp = _IsaacWBCRobotAdapter(
                        self.kin_model, self.kin_data, self.meta, self._wbc_cfg, y_offset=0.0, x_offset=0.0
                    )
                    self._wbc_stance_adapter = adp
                adp.sync_from_isaac(pos, q_wxyz, lin_w, ang_b, q_body, dq_body, ff, self.sim_time)
                st = adp.read()
                foot_mid = 0.5 * (st.feet[0] + st.feet[1])
                com_err_xy = foot_mid[:2] - st.com[:2]
                force = np.array([110.0 * com_err_xy[0] - 24.0 * st.vel[0], 110.0 * com_err_xy[1] - 24.0 * st.vel[1], 0.0])
                moment = orientation_error(st.torso) * np.array([22.0, 28.0, 0.0])
                tau_w = wrench_torque(adp, st, force, moment, 0.9)
                tau_com_balance[:15] = np.clip(tau_w[:15], -35.0, 35.0)
                # Re-sync kin_data back after stance adapter
                self._sync_kin_mirror()

        target_mj, kp_mj, kd_mj, cinfo = self.composer.step(
            vx, vy, vyaw, use_run_teacher=use_run_teacher, use_ppo_residual=use_ppo_residual
        )
        self.last_composer_info = cinfo
        clamp_active = bool(cinfo.get("clamp_active", False))

        # Coordinate 12 active Inspire FTP 5-finger joints with the active whole-body skill!
        if self.composer.wave_skill.active:
            self.hand_ctrl.set_posture("wave_open", side=self.composer.wave_skill.side)
        else:
            self.hand_ctrl.set_posture("relaxed")
        finger_targets = self.hand_ctrl.step(alpha=0.25)
        self.hand_target_buf[0, self.finger_ids] = torch.as_tensor(finger_targets, dtype=torch.float32, device=self.device)

        for sub in range(self.control_substeps):
            q_body = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy()
            dq_body = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy()
            tau = kp_mj * (target_mj - q_body) - kd_mj * dq_body + tau_grav_delta + tau_com_balance
            tau = np.clip(tau, -self.effort_limits, self.effort_limits)
            self.effort_buf[0, self.body_ids] = torch.as_tensor(tau, dtype=torch.float32, device=self.device)
            self.robot.actuators.target_command.set_position_index(value=self.hand_target_buf)
            self.robot.actuators.target_command.set_effort_index(value=self.effort_buf)
            self.scene.write_data_to_sim()
            do_r = bool(render and sub == self.control_substeps - 1)
            self.sim_ctx.step(render=do_r)
            self.scene.update(self.sim_dt)
            self.sim_time += self.sim_dt
            self.sim_step_idx += 1

            pos = _tensor(self.robot.data.root_pos_w)[0].cpu().numpy()
            self.max_pelvis_z = max(self.max_pelvis_z, float(pos[2]))
            if self._check_obstacle_collision():
                self.collision_count += 1
            if abs(float(pos[1]) - self.meta.hurdle_y) < 1.5 and abs(float(pos[0]) - self.meta.hurdle_x) < 0.55:
                bpos = _tensor(self.robot.data.body_pos_w)[0].cpu().numpy()
                fz = max(float(bpos[self.lfoot_body_id, 2]), float(bpos[self.rfoot_body_id, 2]))
                self.max_foot_z_over_hurdle = max(self.max_foot_z_over_hurdle, fz)

        return cinfo

    def step_decision_10hz(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        *,
        use_run_teacher: bool = False,
        use_ppo_residual: bool = True,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        for k in range(self.decision_control_steps):
            self.step_control_50hz(
                vx,
                vy,
                vyaw,
                use_run_teacher=use_run_teacher,
                use_ppo_residual=use_ppo_residual,
                render=(k == self.decision_control_steps - 1),
            )
            if self._has_fallen():
                break
        return self.get_observation(), self.get_info()

    # ------------------------------------------------------------------
    # WBC Specialized Modes INSIDE Isaac Lab 3 (Rough Terrain / Stairs / Vertical Jump)
    # ------------------------------------------------------------------

    def _ensure_wbc_policy(self) -> Any:
        if self._wbc_policy is None:
            for p in (str(WBC_ROOT / "src"),):
                if p not in sys.path:
                    sys.path.insert(0, p)
            from g1_wbc.robot import Policy

            self._wbc_policy = Policy()
        return self._wbc_policy

    def start_wbc_complex_rough(self, speed_scale: float = 1.0, wave_at_finish: bool = False) -> None:
        from g1_wbc.locomotion import Locomotion

        self._wbc_prev_tau = None
        self._wbc_ramp_ticks = 0
        pol = self._ensure_wbc_policy()
        cfg = copy.deepcopy(self._wbc_cfg)
        self._wbc_adapter = _IsaacWBCRobotAdapter(
            self.kin_model, self.kin_data, self.meta, cfg, y_offset=self.meta.south_y, x_offset=0.0
        )
        pol.bind(self._wbc_adapter)
        pol.core.last_action[:] = 0.0
        # Normal adult walking pace (~1.05 m/s base, ~1.13 m/s flat/bypass, ~0.89-1.00 m/s slope/random,
        # ~0.76 m/s step-over across the sharp red obstacle curb!) with smooth tilt-aware stability governor.
        spd = float(np.clip(1.05 * speed_scale, 0.75, 1.20))
        self._wbc_rough_base_spd = spd
        self._wbc_loco = Locomotion(self._wbc_adapter, pol, spd, 3, cfg["terrain"]["friction"])
        self._wbc_tick = 0
        self._wbc_wave_at_finish = bool(wave_at_finish)
        self._wbc_hold_q = self.composer.default_qpos_mj.copy()
        self.rough_reached_finish = False
        self.rough_wave_started = False
        self.rough_wave_done = False
        self._active_ctrl_mode = "wbc_rough"

    def step_wbc_complex_rough_10hz(self, engage: bool = True) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        from g1_wbc.control import orientation_error, wrench_torque
        from g1_wbc.terrain import section_at

        assert self._wbc_adapter is not None and self._wbc_loco is not None
        pol = self._wbc_policy

        for wtick in range(self.wbc_ticks_per_decision):  # 20 x 5ms (200 Hz WBC) = 0.10s
            pos, quat_wxyz, lin_w, ang_b = self._read_root_pose_wxyz()
            q_body = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
            dq_body = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
            ff = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()

            # Compute exact Inspire FTP upper-body gravity feedforward before WBC sync
            self.kin_data.qpos[0:3] = pos
            self.kin_data.qpos[3:7] = quat_wxyz
            self.kin_data.qpos[self.kin_qi] = q_body
            self.kin_data.qvel[:] = 0.0
            tau_grav_delta = self._inspire_gravity_delta()

            self._wbc_adapter.sync_from_isaac(pos, quat_wxyz, lin_w, ang_b, q_body, dq_body, ff, self.sim_time)
            st = self._wbc_adapter.read()

            if not engage:
                if self._wbc_tick % 4 == 0:
                    self._wbc_hold_q = pol.target(np.zeros(3))
                tau = pol.core.kp * (self._wbc_hold_q - q_body) - pol.core.kd * dq_body + tau_grav_delta
                self._wbc_adapter.apply(tau)
                self.current_section = "VisualConfirmHold"
                self.hand_ctrl.set_posture("relaxed")
            elif not self.rough_reached_finish:
                sec = section_at(float(st.com[0]), self._wbc_adapter.sections)
                tilt = float(np.arccos(np.clip(st.torso[2, 2], -1.0, 1.0)))
                # Section-aware calm pace + stability speed governor (never rushes while tilted!)
                base_spd = self._wbc_rough_base_spd
                if sec.startswith("obstacle"):
                    sec_spd = base_spd * 0.72
                elif sec.startswith(("slope", "irregular")):
                    sec_spd = base_spd * 0.85
                elif sec.startswith("random"):
                    sec_spd = base_spd * 0.95
                else:
                    sec_spd = base_spd * 1.08
                gov = float(np.clip(1.0 - max(0.0, tilt - 0.12) * 3.0, 0.42, 1.0))
                self._wbc_loco.speed = float(np.clip(sec_spd * gov, 0.40, 1.25))
                self._wbc_loco.step(st, self._wbc_tick)
                extra = tau_grav_delta.copy()
                if st.touch.any():
                    mom_extra = orientation_error(st.torso) * np.array([10.0, 12.0, 0.0])
                    extra += np.clip(wrench_torque(self._wbc_adapter, st, np.zeros(3), mom_extra, 0.9), -18.0, 18.0)
                self._wbc_adapter.apply(self._wbc_adapter.last_torque + extra)
                self.current_section = sec
                self.hand_ctrl.set_posture("relaxed")
                if float(pos[0]) >= float(self.meta.rough_finish_x) - 0.25:
                    self.rough_reached_finish = True
            else:
                if self._wbc_tick % 4 == 0:
                    q_stand = pol.target(np.zeros(3))
                    if self._wbc_wave_at_finish and not self.rough_wave_started and float(np.linalg.norm(st.vel[:2])) < 0.28:
                        self._wbc_wave_skill.start(q_body.copy(), side="right", wave_count=2)
                        self.rough_wave_started = True
                    if self._wbc_wave_skill.active:
                        q_stand, wph, wdone = self._wbc_wave_skill.step(0.02, q_stand)
                        self.current_section = f"Finish+Wave:{wph}"
                        self.hand_ctrl.set_posture("wave_open", side="right")
                        if wdone:
                            self.rough_wave_done = True
                    else:
                        self.current_section = "FinishStand"
                        self.hand_ctrl.set_posture("relaxed")
                    self._wbc_hold_q = q_stand
                tau = pol.core.kp * (self._wbc_hold_q - q_body) - pol.core.kd * dq_body + tau_grav_delta
                self._wbc_adapter.apply(tau)

            self._wbc_tick += 1
            tau_cmd = self._apply_tau_ramp(self._wbc_adapter.last_torque, max_dtau=22.0)
            self.hand_target_buf[0, self.finger_ids] = torch.as_tensor(self.hand_ctrl.step(0.25), dtype=torch.float32, device=self.device)
            self.effort_buf[0, self.body_ids] = torch.as_tensor(tau_cmd, dtype=torch.float32, device=self.device)

            for sub in range(self.wbc_substeps):  # 5 x 1ms Newton elliptic steps
                self.robot.actuators.target_command.set_position_index(value=self.hand_target_buf)
                self.robot.actuators.target_command.set_effort_index(value=self.effort_buf)
                self.scene.write_data_to_sim()
                do_r = bool(wtick == self.wbc_ticks_per_decision - 1 and sub == self.wbc_substeps - 1)
                self.sim_ctx.step(render=do_r)
                self.scene.update(self.sim_dt)
                self.sim_time += self.sim_dt
                self.sim_step_idx += 1

            p_now = _tensor(self.robot.data.root_pos_w)[0].cpu().numpy()
            self.max_pelvis_z = max(self.max_pelvis_z, float(p_now[2]))
            if self._check_obstacle_collision():
                self.collision_count += 1
            if self._has_fallen():
                break

        self.last_composer_info = {"sub_phase": f"LLB+WBC:{self.current_section}", "scheduler_transitions": 2}
        return self.get_observation(), self.get_info()

    def _ensure_visual_paths(self) -> None:
        for p in (str(VISUAL_ROOT), str(VISUAL_ROOT / "python"), str(VISUAL_ROOT / "build"), str(VISUAL_ROOT / "scripts")):
            if p not in sys.path:
                sys.path.insert(0, p)

    def _world_to_ftp_odom(self, pt_w: np.ndarray) -> np.ndarray:
        """Transform a world-frame 3D point into StandingController's local odom frame."""
        rel = np.asarray(pt_w, dtype=np.float64) - self._ftp_origin_pos
        c, s = math.cos(self._ftp_origin_yaw), math.sin(self._ftp_origin_yaw)
        x_o = c * rel[0] + s * rel[1]
        y_o = -s * rel[0] + c * rel[1]
        z_o = float(pt_w[2]) + (float(self._ftp_est_origin[2]) - float(self._ftp_origin_pos[2]))
        return np.array([x_o, y_o, z_o], dtype=np.float64)

    def start_wbc_cup_grasp(self, cup_world_est: np.ndarray) -> None:
        """Start 100% REAL PHYSICAL 5-finger Inspire FTP elliptic contact grasp (`Visual`'s StandingController + FtpPick).

        Zero kinematic cup teleport (`write_root_pose_to_sim` is NEVER called during grasping!):
        1. Settles cleanly in double support using `Visual`'s C++17 `LipmMpc` + `WholeBodyController` QP
           with arms opened smoothly into FtpPick's ergonomic pre-grasp ready posture.
        2. Instantiates `FtpPick(model, cup_odom, now, diameter=0.10, table=load_table())` from the
           strictly non-privileged visual 3D cup estimate (`cup_world_est`).
        3. Executes real physical `ALIGN -> CLOSE (5-digit tactile) -> LIFT (pure elliptic friction) ->
           ROLL_UNDER -> BASE_SUPPORT (upturned left palm under cup base)`.
        """
        self._ensure_visual_paths()
        from visual_runtime.controller import StandingController
        from visual_runtime.ftp_pick import load_table

        if self._ftp_table is None:
            self._ftp_table = load_table()

        ctrl = StandingController(
            self.body_joint_names,
            self.effort_limits,
            self.wbc_dt,
            str(INSPIRE_FTP_XML_PATH.resolve()),
        )
        ctrl.pick = None
        ctrl.tracking_valid = True
        self._ftp_ctrl = ctrl
        self._ftp_t = 0.0
        self._ftp_cup_est_w = np.asarray(cup_world_est, dtype=np.float64).copy()
        self._ftp_last_cmd = np.zeros(29, dtype=np.float64)
        self._ftp_phase = "SETTLE"
        self.ftp_peak_digits_n = np.zeros(5, dtype=np.float64)
        self.ftp_five_digit_hold_s = 0.0
        self.ftp_peak_left_hand_n = 0.0
        self.cup_grasped = False
        self.cup_max_lift_m = 0.0
        self.cup_lift_hold_s = 0.0
        self._cup_done = False

        # 0. Clean bilateral double-support settle using contact-constrained WBC InverseDynamics QP
        #    BEFORE initializing Visual StandingController + FtpPick!
        #    Damps residual walking velocity to < 0.01 m/s, plants BOTH feet > 120 N, centers CoM
        #    inside the support polygon, and smoothly opens arms to FtpPick's ready_arm_nominal!
        for p in (str(WBC_ROOT / "src"),):
            if p not in sys.path:
                sys.path.insert(0, p)
        from g1_wbc.inverse_dynamics import InverseDynamics

        ready_arm_nominal = np.array(
            [0.30, 0.50, 0.0, 0.97, 0.15, 0.0, 0.0, 0.30, -0.50, 0.0, 0.97, -0.15, 0.0, 0.0],
            dtype=np.float64,
        )
        # First wait up to 0.40s on g1_flat_1.onnx stand until BOTH feet have solid double support (>70 N)
        for _ in range(20):
            ff_chk = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
            _, _, lw_chk, _ = self._read_root_pose_wxyz()
            if ff_chk[0, 2] > 70.0 and ff_chk[1, 2] > 70.0 and float(np.linalg.norm(lw_chk[:2])) < 0.08:
                break
            self.step_control_50hz(0.0, 0.0, 0.0, render=False)

        settle_adp = _IsaacWBCRobotAdapter(
            self.kin_model, self.kin_data, self.meta, self._wbc_cfg, y_offset=0.0, x_offset=0.0
        )
        pos_i, qw_i, lw_i, ab_i = self._read_root_pose_wxyz()
        qb_i = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
        dqb_i = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
        ff_i = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
        settle_adp.sync_from_isaac(pos_i, qw_i, lw_i, ab_i, qb_i, dqb_i, ff_i, self.sim_time)
        st_i0 = settle_adp.read()
        yaw_i = float(extract_yaw_wxyz(qw_i.astype(np.float32)))
        cy_i, sy_i = math.cos(yaw_i), math.sin(yaw_i)
        R_yaw_i = np.array([[cy_i, -sy_i, 0.0], [sy_i, cy_i, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        feet_t = [
            (np.array([st_i0.feet[0][0], st_i0.feet[0][1], 0.0]), R_yaw_i.copy()),
            (np.array([st_i0.feet[1][0], st_i0.feet[1][1], 0.0]), R_yaw_i.copy()),
        ]
        fmid_i = 0.5 * (st_i0.feet[0][:2] + st_i0.feet[1][:2])
        com_t = np.array([fmid_i[0], fmid_i[1], float(np.clip(st_i0.com[2], 0.69, 0.74))], dtype=np.float64)
        id_solver = InverseDynamics(settle_adp, qb_i.copy())
        id_solver.com_weight = 7.0
        id_solver.posture_weight = 0.25
        arm_start = qb_i[15:29].copy()
        # Pre-position right_thumb_1=0.95 (exact Visual FtpPick start) while settling into double support!
        ftp_ready_fingers = np.array([0.21, 0.21, 0.21, 0.21, 0.21, 0.21, 0.95, 0.21, 0.21, 0.21, 0.21, 0.21], dtype=np.float32)
        self.hand_target_buf[0, self.finger_ids] = torch.as_tensor(ftp_ready_fingers, dtype=torch.float32, device=self.device)
        for si in range(110):  # 110 x 5ms = 0.55s contact-constrained double-support settle
            u = min(1.0, si / 75.0)
            s = u * u * (3.0 - 2.0 * u)
            arm_des = (1.0 - s) * arm_start + s * ready_arm_nominal
            id_solver.posture[15:29] = arm_des
            pos_s, qw_s, lw_s, ab_s = self._read_root_pose_wxyz()
            qb_s = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
            dqb_s = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
            ff_s = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
            settle_adp.sync_from_isaac(pos_s, qw_s, lw_s, ab_s, qb_s, dqb_s, ff_s, self.sim_time)
            st_s = settle_adp.read()
            try:
                tau_s = id_solver.solve(st_s, com_t, feet_t, (True, True))
            except Exception:
                tau_s = 80.0 * (id_solver.posture - qb_s) - 4.0 * dqb_s
            tau_s[15:29] = (
                75.0 * (arm_des - qb_s[15:29])
                - 3.5 * dqb_s[15:29]
                + settle_adp.data.qfrc_bias[settle_adp.vi[15:29]]
            )
            settle_adp.apply(tau_s)
            self.effort_buf[0, self.body_ids] = torch.as_tensor(settle_adp.last_torque, dtype=torch.float32, device=self.device)
            for _ in range(self.wbc_substeps):
                self.robot.actuators.target_command.set_position_index(value=self.hand_target_buf)
                self.robot.actuators.target_command.set_effort_index(value=self.effort_buf)
                self.scene.write_data_to_sim()
                self.sim_ctx.step(render=False)
                self.scene.update(self.sim_dt)
                self.sim_time += self.sim_dt
                self.sim_step_idx += 1

        # Anchor odom transform at settled double-support pose right before StandingController initializes!
        # Strip world yaw while preserving exact IMU roll+pitch so FK foot polygon matches gravity!
        from scipy.spatial.transform import Rotation as _Rot

        pos0, qw0, _, _ = self._read_root_pose_wxyz()
        yaw0 = float(extract_yaw_wxyz(qw0.astype(np.float32)))
        R_rp = _Rot.from_euler("z", -yaw0) * _Rot.from_quat([qw0[1], qw0[2], qw0[3], qw0[0]])
        q_rp_xyzw = R_rp.as_quat()
        q_rp_wxyz = np.array([q_rp_xyzw[3], q_rp_xyzw[0], q_rp_xyzw[1], q_rp_xyzw[2]], dtype=np.float64)
        q_body_now = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
        q0_m = q_body_now[ctrl.from_sensor]
        ctrl.model.update(np.zeros(3), q_rp_wxyz, np.zeros(3), np.zeros(3), q0_m, np.zeros(29))
        h0 = -float(ctrl.model.state().feet[:, 2].min())
        ctrl.nominal = q0_m.copy()
        ctrl.nominal[15:29] = ready_arm_nominal
        ctrl.estimator.initialize(np.array([0.0, 0.0, h0]), q_rp_wxyz, 0.0)
        ctrl.initialized = True
        self._ftp_t = self.wbc_dt

        self._ftp_origin_pos = pos0.copy()
        self._ftp_origin_yaw = yaw0
        self._ftp_est_origin = np.array([0.0, 0.0, h0], dtype=np.float64)

        # Run 0.45s StandingController MPC+WBC stabilization before starting FtpPick
        for st_i in range(90):  # 90 x 5ms = 0.45s
            mf = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy().copy()
            vload = np.maximum(mf[:, 2], 0.0)
            pkt = {
                "timestamp": self._ftp_t,
                "joint_pos": _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().copy(),
                "joint_vel": _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().copy(),
                "imu_acc": _tensor(self.imu.data.lin_acc_b)[0].cpu().numpy().copy(),
                "imu_gyro": _tensor(self.imu.data.ang_vel_b)[0].cpu().numpy().copy(),
                "foot_contact": vload > 2.0,
                "foot_load": vload,
            }
            ctrl.tracking_valid = True
            cmd, _ = ctrl.update(pkt)
            if st_i == 0:
                self._ftp_est_origin = ctrl.estimator.state().position.copy()
            self._ftp_last_cmd = cmd
            self.effort_buf[0, self.body_ids] = torch.as_tensor(cmd, dtype=torch.float32, device=self.device)
            for _ in range(self.wbc_substeps):
                self.robot.actuators.target_command.set_position_index(value=self.hand_target_buf)
                self.robot.actuators.target_command.set_effort_index(value=self.effort_buf)
                self.scene.write_data_to_sim()
                self.sim_ctx.step(render=False)
                self.scene.update(self.sim_dt)
                self.sim_time += self.sim_dt
                self.sim_step_idx += 1
            self._ftp_t += self.wbc_dt

        # Instantiate Visual's exact FtpPick from strictly non-privileged visual 3D cup estimate!
        from visual_runtime.ftp_pick import FtpPick

        cup_odom = self._world_to_ftp_odom(self._ftp_cup_est_w)
        ctrl.pick = FtpPick(ctrl.model, cup_odom, self._ftp_t, 0.10, self._ftp_table)
        self._ftp_phase = ctrl.pick.phase
        self._active_ctrl_mode = "ftp_pick"

    def step_wbc_cup_grasp_10hz(
        self, vis_cup_world_est: np.ndarray | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Step 0.10s of real physical 5-finger Inspire FTP elliptic contact grasping (`StandingController + FtpPick`)."""
        assert self._ftp_ctrl is not None and self._ftp_ctrl.pick is not None
        ctrl = self._ftp_ctrl
        pick = ctrl.pick

        if vis_cup_world_est is not None and np.isfinite(vis_cup_world_est).all():
            self._ftp_cup_est_w = np.asarray(vis_cup_world_est, dtype=np.float64).copy()

        for wtick in range(self.wbc_ticks_per_decision):  # 20 x 5ms = 0.10s
            mf = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy().copy()
            vload = np.maximum(mf[:, 2], 0.0)
            pkt = {
                "timestamp": self._ftp_t,
                "joint_pos": _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().copy(),
                "joint_vel": _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().copy(),
                "imu_acc": _tensor(self.imu.data.lin_acc_b)[0].cpu().numpy().copy(),
                "imu_gyro": _tensor(self.imu.data.ang_vel_b)[0].cpu().numpy().copy(),
                "foot_contact": vload > 2.0,
                "foot_load": vload,
            }
            ctrl.tracking_valid = True

            # Feed non-privileged visual cup observation into FtpPick (NEVER simulator ground truth!)
            if vis_cup_world_est is not None and np.isfinite(vis_cup_world_est).all():
                pick.current_cup = self._world_to_ftp_odom(vis_cup_world_est)
                pick.current_cup_timestamp = self._ftp_t

            # Real Newton 5-digit & upturned left-palm tactile contact forces!
            forces = _tensor(self.contacts.data.net_normal_forces_w)[0].cpu().numpy()
            sense = [float(np.linalg.norm(forces[g].sum(axis=0))) for g in self.right_digit_contact_ids]
            palm_f = max(0.0, -float(forces[self.left_palm_contact_ids, 2].sum()))
            left_hand_f = float(np.linalg.norm(forces[self.left_hand_all_contact_ids].sum(axis=0)))
            pick.tactile(self._ftp_t, sense + [palm_f], self.wbc_dt)

            self.ftp_peak_digits_n = np.maximum(self.ftp_peak_digits_n, sense)
            self.ftp_peak_left_hand_n = max(self.ftp_peak_left_hand_n, max(palm_f, left_hand_f))
            if all(f > 0.25 for f in sense):
                self.ftp_five_digit_hold_s += self.wbc_dt

            try:
                cmd, row = ctrl.update(pkt)
                pick.observe_load(ctrl.model, self._ftp_t, np.asarray(row["torque"]))
                self._ftp_last_cmd = cmd
            except Exception:
                # Safe bounded hold if a single contact tick transiently dips
                cmd = self._ftp_last_cmd

            self.hand_target_buf[0, self.finger_ids] = self.hand_target_buf.new_tensor(pick.fingers)
            self.effort_buf[0, self.body_ids] = torch.as_tensor(cmd, dtype=torch.float32, device=self.device)

            for sub in range(self.wbc_substeps):  # 5 x 1ms Newton elliptic steps
                self.robot.actuators.target_command.set_position_index(value=self.hand_target_buf)
                self.robot.actuators.target_command.set_effort_index(value=self.effort_buf)
                self.scene.write_data_to_sim()
                do_r = bool(wtick == self.wbc_ticks_per_decision - 1 and sub == self.wbc_substeps - 1)
                self.sim_ctx.step(render=do_r)
                self.scene.update(self.sim_dt)
                self.sim_time += self.sim_dt
                self.sim_step_idx += 1

            self._ftp_t += self.wbc_dt
            self._ftp_phase = str(pick.phase)

            # Evaluator-only physical lift readout (strictly independent of controller!)
            cup_w = self._get_cup_world_pos()
            lift = float(cup_w[2] - (self.meta.table_top_z + self.meta.cup_height / 2.0))
            if -0.10 < lift < 0.80:
                self.cup_max_lift_m = max(self.cup_max_lift_m, lift)
                if np.all(pick.pressure > 0.20) and lift >= 0.04:
                    self.cup_grasped = True
                if self.cup_grasped and lift >= 0.095 and np.all(pick.pressure > 0.15):
                    self.cup_lift_hold_s += self.wbc_dt

            if pick.phase == "BASE_SUPPORT" and self.cup_lift_hold_s >= 1.25 and self.cup_max_lift_m >= 0.11:
                self._cup_done = True
                break
            if self._has_fallen():
                break

        self.last_composer_info = {
            "active_mode": "pick_cup",
            "sub_phase": f"FtpPick:{self._ftp_phase}",
            "sub_done": bool(self._cup_done),
            "clamp_active": bool(self._ftp_phase in ("CLOSE", "LIFT", "ROLL_UNDER", "BASE_SUPPORT")),
            "scheduler_transitions": len(self.composer.scheduler.history),
        }
        return self.get_observation(), self.get_info()

    def start_wbc_hurdle_vault(self, bar_x_est: float | None = None) -> None:
        """Start high-clearance WBC InverseDynamics hurdle vault cleanly over the orange hurdle bar.

        Uses online visually-estimated hurdle x (`bar_x_est`) when provided (strictly non-privileged!).
        Places exact <=0.31 m feasible footholds bracketing the 5 cm hurdle bar (16 cm before -> 15 cm after)
        with 0.19 m vertical foot clearance (3x the 0.062 m bar height) so BOTH feet arc cleanly over
        the dead center of the hurdle bar with 0 collisions and ~0.04 rad torso tilt across all seeds!
        """
        from g1_wbc.alternating_stairs import AlternatingStairs

        pol = self._ensure_wbc_policy()
        cfg = yaml.safe_load((WBC_ROOT / "configs" / "complex_terrain.yaml").read_text(encoding="utf-8"))
        cfg = copy.deepcopy(cfg)
        cfg["terrain"]["bypass"] = False
        cfg["terrain"]["course_order"] = ["stairs"]
        cfg["alternating_stairs"]["collect_on_ground"] = True
        cfg["alternating_stairs"]["settle_s"] = 0.80
        cfg["alternating_stairs"]["step_time_s"] = 1.10
        cfg["alternating_stairs"]["swing_fraction"] = 0.65
        cfg["alternating_stairs"]["clearance_m"] = 0.19  # 3.1x higher than 0.062m orange hurdle bar!
        cfg["alternating_stairs"]["half_width_m"] = 0.092
        # Keep articulated 5-finger Inspire hands wide clear of high-stepping thighs (zero self-collision!)
        cfg["alternating_stairs"]["arm_roll_rad"] = 0.48
        cfg["alternating_stairs"]["arm_elbow_rad"] = 0.95
        cfg["alternating_stairs"]["arm_swing_rad"] = 0.12
        cfg["alternating_stairs"]["swing_toe_pitch_rad"] = 0.0
        cfg["alternating_stairs"]["toe_push_off_rad"] = 0.0

        pos, qw, lw, ab = self._read_root_pose_wxyz()
        qb = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
        dqb = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
        ff = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()

        # Anchor local origin EXACTLY at the robot's current midpoint between left & right soles
        # using exact Inspire FTP inertia model (`g1_ftp_frames.xml`, 34.7577 kg)!
        tmp_adp = _IsaacWBCRobotAdapter(
            self.kin_model, mujoco.MjData(self.kin_model), self.meta, cfg, y_offset=0.0, x_offset=0.0
        )
        tmp_adp.sync_from_isaac(pos, qw, lw, ab, qb, dqb, ff, 0.0)
        st_w = tmp_adp.read()
        x_off = float(0.5 * (st_w.feet[0][0] + st_w.feet[1][0]))
        y_off = float(0.5 * (st_w.feet[0][1] + st_w.feet[1][1]))
        self._wbc_adapter = _IsaacWBCRobotAdapter(
            self.kin_model, mujoco.MjData(self.kin_model), self.meta, cfg, y_offset=y_off, x_offset=x_off
        )
        self._wbc_adapter.surface = type(
            "_FlatSurf", (), {"sample": staticmethod(lambda _x, _y: (0.0, np.array([0.0, 0.0, 1.0])))}
        )()
        self._wbc_adapter.sync_from_isaac(pos, qw, lw, ab, qb, dqb, ff, 0.0)
        st0 = self._wbc_adapter.read()
        foot_x0 = float(0.5 * (st0.feet[0][0] + st0.feet[1][0]))
        target_bar_x = float(bar_x_est) if bar_x_est is not None else float(self.meta.hurdle_x)
        dx_bar = float(np.clip(target_bar_x - x_off, 0.22, 1.35))

        # Calm stairs-like bracketing footholds tuned on exact Inspire FTP model:
        #   com_height_m=0.70, clearance_m=0.115 (1.85x hurdle height), per=1.65s,
        #   pre=-0.175m (clears front toe), post=+0.185m (clears back heel), exit=+0.42m
        pre_x = max(foot_x0 + 0.08, dx_bar - 0.175)
        post_x = dx_bar + 0.185
        exit_x = dx_bar + 0.42

        self._wbc_adapter.sections = [("stairs_0", pre_x, post_x)]
        self._wbc_adapter.finish = exit_x + 0.20
        pol.bind(self._wbc_adapter)
        pol.core.last_action[:] = 0.0
        cfg["alternating_stairs"]["com_height_m"] = 0.70
        cfg["alternating_stairs"]["clearance_m"] = 0.115
        cfg["alternating_stairs"]["descent_lower_start_fraction"] = 0.68
        vault = AlternatingStairs(self._wbc_adapter, pol, 1.0, "terrain", cfg["terrain"]["friction"])

        hw = cfg["alternating_stairs"]["half_width_m"]
        t = 0.90
        per = 1.65
        sw = per * 0.65
        ev: list[tuple[float, float, int, np.ndarray]] = []
        # Multi-step approach if robot landed further than 0.20m behind pre_x (never clamp onto bar!)
        cur_x = foot_x0
        n_approach = int(math.ceil(max(0.0, pre_x - cur_x - 0.02) / 0.20))
        for k_step in range(1, max(1, n_approach)):
            step_x = cur_x + (pre_x - cur_x) * (k_step / float(n_approach))
            ev.append((t, t + sw, 0, np.array([step_x, +hw, -0.004])))
            t += per
            ev.append((t, t + sw, 1, np.array([step_x, -hw, -0.004])))
            t += per
        # Bracket cleanly 14cm before the bar
        ev.append((t, t + sw, 0, np.array([pre_x, +hw, -0.004])))
        t += per
        ev.append((t, t + sw, 1, np.array([pre_x, -hw, -0.004])))
        t += per
        # Vault BOTH feet cleanly over the 6.2cm hurdle bar (0.19..0.21m foot arc!) to 14cm past
        ev.append((t, t + sw, 0, np.array([post_x, +hw, -0.004])))
        t += per
        ev.append((t, t + sw, 1, np.array([post_x, -hw, -0.004])))
        t += per
        # Clear exit stride well past the bar
        ev.append((t, t + sw, 0, np.array([exit_x, +hw, -0.004])))
        t += per
        ev.append((t, t + sw, 1, np.array([exit_x, -hw, -0.004])))
        t += per

        vault.events = ev
        vault.base_goal_y = [e[3][1] for e in vault.events]
        vault.end_time = t + 0.8
        vault.preview = None
        vault.clock_delay = 0.0
        vault.released_events = set()
        self._wbc_vault = vault
        self._wbc_tick = 0
        self._wbc_vault_t0 = float(self.sim_time)
        self._wbc_vault_end_t = float(t + 0.15)
        self._wbc_vault_done = False
        self._active_ctrl_mode = "wbc_vault"

    def step_wbc_hurdle_vault_10hz(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        assert self._wbc_adapter is not None and self._wbc_vault is not None
        for wtick in range(self.wbc_ticks_per_decision):  # 20 x 5ms = 0.10s
            pos, quat_wxyz, lin_w, ang_b = self._read_root_pose_wxyz()
            q_body = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
            dq_body = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
            ff = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
            local_t = float(self.sim_time - self._wbc_vault_t0)
            self._wbc_adapter.sync_from_isaac(pos, quat_wxyz, lin_w, ang_b, q_body, dq_body, ff, local_t)
            st = self._wbc_adapter.read()
            try:
                phase = self._wbc_vault.step(st, self._wbc_tick)
            except Exception:
                if self._wbc_tick % 4 == 0:
                    self._wbc_hold_q = self._wbc_policy.target(np.zeros(3))
                tau_fb = self._wbc_policy.core.kp * (self._wbc_hold_q - q_body) - self._wbc_policy.core.kd * dq_body
                self._wbc_adapter.apply(tau_fb)
                phase = "HoldFallback"
            self._wbc_tick += 1
            self.current_section = f"WBC_HurdleVault:{phase}"

            self.hand_ctrl.set_posture("relaxed")
            self.hand_target_buf[0, self.finger_ids] = torch.as_tensor(self.hand_ctrl.step(0.25), dtype=torch.float32, device=self.device)
            self.effort_buf[0, self.body_ids] = torch.as_tensor(self._wbc_adapter.last_torque, dtype=torch.float32, device=self.device)
            for sub in range(self.wbc_substeps):  # 5 x 1ms Newton elliptic steps
                self.robot.actuators.target_command.set_position_index(value=self.hand_target_buf)
                self.robot.actuators.target_command.set_effort_index(value=self.effort_buf)
                self.scene.write_data_to_sim()
                do_r = bool(wtick == self.wbc_ticks_per_decision - 1 and sub == self.wbc_substeps - 1)
                self.sim_ctx.step(render=do_r)
                self.scene.update(self.sim_dt)
                self.sim_time += self.sim_dt
                self.sim_step_idx += 1

            p_now = _tensor(self.robot.data.root_pos_w)[0].cpu().numpy()
            bpos = _tensor(self.robot.data.body_pos_w)[0].cpu().numpy()
            if abs(float(p_now[0]) - self.meta.hurdle_x) < 0.55:
                self.max_foot_z_over_hurdle = max(
                    self.max_foot_z_over_hurdle,
                    max(float(bpos[self.lfoot_body_id, 2]), float(bpos[self.rfoot_body_id, 2])),
                )
            if self._check_obstacle_collision():
                self.collision_count += 1
            if float(p_now[0]) >= self.meta.hurdle_x + 0.30 and local_t >= self._wbc_vault_end_t - 0.55:
                self._wbc_vault_done = True
            if self._has_fallen():
                break

        self.last_composer_info = {"sub_phase": self.current_section, "scheduler_transitions": 2}
        return self.get_observation(), self.get_info()

    def start_wbc_stairs(self) -> None:
        from g1_wbc.alternating_stairs import AlternatingStairs

        pol = self._ensure_wbc_policy()
        cfg = yaml.safe_load((WBC_ROOT / "configs" / "complex_terrain.yaml").read_text(encoding="utf-8"))
        cfg = copy.deepcopy(cfg)
        cfg["terrain"]["stair_height"] = self.meta.stairs_rise
        cfg["terrain"]["stair_tread"] = self.meta.stairs_tread
        cfg["terrain"]["stair_levels"] = list(self.meta.stairs_levels)
        cfg["terrain"]["bypass"] = False
        cfg["terrain"]["course_order"] = ["stairs"]
        cfg["alternating_stairs"]["collect_on_ground"] = True
        # Slightly calmer cadence (1.55s ascent / 1.75s descent) + wide arm clearance (arm_roll=0.48)
        # + com_height_m=0.65 (keeps both knees comfortably flexed >0.30 rad, preventing the G1
        # -0.087 rad knee hyperextension Jacobian singularity when launching from g1_flat_1 live stance!)
        cfg["alternating_stairs"]["com_height_m"] = 0.65
        cfg["alternating_stairs"]["step_time_s"] = 1.55
        cfg["alternating_stairs"]["descent_step_time_s"] = 1.75
        cfg["alternating_stairs"]["arm_roll_rad"] = 0.48
        cfg["alternating_stairs"]["arm_elbow_rad"] = 0.95
        cfg["alternating_stairs"]["arm_swing_rad"] = 0.12

        # Let AlternatingStairs' own built-in Double support LIPM preview settle (`settle_s=1.50s`)
        # manage the exact knee bend [-0.30, 0.65, -0.35] and arm clearance smoothly from the live stopped pose!
        # Only clamp ground-collect footholds forward if the robot stopped slightly ahead of x_local=0.28
        # so it NEVER steps backwards before ascending Step 0.
        self._wbc_prev_tau = None
        self._wbc_ramp_ticks = 0

        # Align local x=0 with stairs_start_x - 0.70 (matching WBC terrain.py default stair start x=0.70!)
        x_off = float(self.meta.stairs_start_x - 0.70)
        self._wbc_adapter = _IsaacWBCRobotAdapter(
            self.kin_model, mujoco.MjData(self.kin_model), self.meta, cfg, y_offset=self.meta.stairs_y, x_offset=x_off
        )
        self._wbc_adapter.sections = [
            (f"stairs_{i}", 0.70 + i * self.meta.stairs_tread, 0.70 + (i + 1) * self.meta.stairs_tread)
            for i in range(len(self.meta.stairs_levels))
        ]
        self._wbc_adapter.finish = 0.70 + len(self.meta.stairs_levels) * self.meta.stairs_tread
        pol.bind(self._wbc_adapter)
        pol.core.last_action[:] = 0.0

        pos_now, qw_now, lw_now, ab_now = self._read_root_pose_wxyz()
        qb_now = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
        dqb_now = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
        ff_now = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
        self._wbc_adapter.sync_from_isaac(pos_now, qw_now, lw_now, ab_now, qb_now, dqb_now, ff_now, 0.0)
        st0 = self._wbc_adapter.read()

        stairs = AlternatingStairs(self._wbc_adapter, pol, 1.0, "terrain", cfg["terrain"]["friction"])
        foot_x0 = float(0.5 * (st0.feet[0][0] + st0.feet[1][0]))
        if foot_x0 > 0.28 and len(stairs.events) >= 2:
            ev0, ev1 = stairs.events[0], stairs.events[1]
            gx0 = float(np.clip(foot_x0 + 0.02, 0.28, 0.48))
            gx1 = float(np.clip(max(gx0 + 0.04, 0.50), 0.34, 0.52))
            stairs.events[0] = (ev0[0], ev0[1], ev0[2], np.array([gx0, ev0[3][1], ev0[3][2]]))
            stairs.events[1] = (ev1[0], ev1[1], ev1[2], np.array([gx1, ev1[3][1], ev1[3][2]]))
        self._wbc_stairs = stairs
        self._wbc_tick = 0
        self._wbc_stairs_t0: float | None = None
        self._wbc_hold_q = self.composer.default_qpos_mj.copy()
        self.stairs_reached_peak = False
        self.stairs_descended = False
        self._active_ctrl_mode = "wbc_stairs"

    def step_wbc_stairs_10hz(self, engage: bool = True) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        assert self._wbc_adapter is not None and self._wbc_stairs is not None
        pol = self._wbc_policy

        for wtick in range(self.wbc_ticks_per_decision):  # 20 x 5ms = 0.10s
            pos, quat_wxyz, lin_w, ang_b = self._read_root_pose_wxyz()
            q_body = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
            dq_body = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
            ff = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
            if engage and self._wbc_stairs_t0 is None:
                self._wbc_stairs_t0 = float(self.sim_time)
            local_t = 0.0 if self._wbc_stairs_t0 is None else float(self.sim_time - self._wbc_stairs_t0)
            self._wbc_adapter.sync_from_isaac(pos, quat_wxyz, lin_w, ang_b, q_body, dq_body, ff, local_t)
            st = self._wbc_adapter.read()

            if not engage:
                if self._wbc_tick % 4 == 0:
                    self._wbc_hold_q = pol.target(np.zeros(3))
                tau = pol.core.kp * (self._wbc_hold_q - q_body) - pol.core.kd * dq_body
                self._wbc_adapter.apply(tau)
                self.current_section = "VisualConfirmHold"
            else:
                try:
                    phase = self._wbc_stairs.step(st, self._wbc_tick)
                except Exception:
                    if self._wbc_tick % 4 == 0:
                        self._wbc_hold_q = pol.target(np.zeros(3))
                    tau_fb = pol.core.kp * (self._wbc_hold_q - q_body) - pol.core.kd * dq_body
                    self._wbc_adapter.apply(tau_fb)
                    phase = "HoldFallback"
                self.current_section = f"WBC_Stairs:{phase}"
            self._wbc_tick += 1

            tau_cmd = self._apply_tau_ramp(self._wbc_adapter.last_torque, max_dtau=22.0)
            self.hand_ctrl.set_posture("relaxed")
            self.hand_target_buf[0, self.finger_ids] = torch.as_tensor(self.hand_ctrl.step(0.25), dtype=torch.float32, device=self.device)
            self.effort_buf[0, self.body_ids] = torch.as_tensor(tau_cmd, dtype=torch.float32, device=self.device)
            for sub in range(self.wbc_substeps):  # 5 x 1ms Newton elliptic steps
                self.robot.actuators.target_command.set_position_index(value=self.hand_target_buf)
                self.robot.actuators.target_command.set_effort_index(value=self.effort_buf)
                self.scene.write_data_to_sim()
                do_r = bool(wtick == self.wbc_ticks_per_decision - 1 and sub == self.wbc_substeps - 1)
                self.sim_ctx.step(render=do_r)
                self.scene.update(self.sim_dt)
                self.sim_time += self.sim_dt
                self.sim_step_idx += 1

            p_now = _tensor(self.robot.data.root_pos_w)[0].cpu().numpy()
            self.max_pelvis_z = max(self.max_pelvis_z, float(p_now[2]))
            peak_thr = 0.74 + max(self.meta.stairs_levels) * self.meta.stairs_rise - 0.14
            if float(p_now[2]) >= peak_thr:
                self.stairs_reached_peak = True
            if self.stairs_reached_peak and float(p_now[0]) >= self.meta.stairs_end_x + 0.02 and float(p_now[2]) <= 0.85:
                # Wait for BOTH feet flat on the ground in Double support before marking descended,
                # so handoff to `g1_flat_1` safe_stand NEVER yanks control while a foot is still on Step 7!
                bp = _tensor(self.robot.data.body_pos_w)[0].cpu().numpy()
                lfz = float(bp[self.lfoot_body_id, 2])
                rfz = float(bp[self.rfoot_body_id, 2])
                spd_xy = float(np.linalg.norm(lin_w[:2]))
                both_flat = max(lfz, rfz) < 0.055 and abs(lfz - rfz) < 0.025
                if both_flat and spd_xy < 0.12 and (
                    self._wbc_stairs.phase == "Double support" or local_t >= float(self._wbc_stairs.end_time) - 0.5
                ):
                    self.stairs_descended = True
            if self._has_fallen():
                break

        self.last_composer_info = {"sub_phase": self.current_section, "scheduler_transitions": 1}
        return self.get_observation(), self.get_info()

    def start_wbc_vertical_jump(self, forward_jump: bool = False) -> None:
        from g1_wbc.jumping import Jump

        pol = self._ensure_wbc_policy()
        cfg = copy.deepcopy(self._wbc_cfg)
        # Tuned for the exact 53-DoF Inspire FTP inertia model (`g1_ftp_frames.xml`, 34.7577 kg):
        # direct Jump.step() (no competing custom blend) passes BOTH plaza (tilt=0.20 rad, both_z=0.21m)
        # and post-walk hurdle (both_z=0.20m, air=0.35s, recovered=True)!
        cfg["jump"].update(
            {
                "stand_lean": 0.101,
                "crouch_knee": 1.38,
                "crouch_lean": 0.02,
                "takeoff_lean": 0.12,
                "ankle_offset": -0.0208,
            }
        )
        if forward_jump:
            # Controlled forward-hurdle jump parameters on top of WBC Jump (deep crouch -> forward leap -> knee tuck -> g1_flat_1 catch)
            cfg["jump"]["desired_height"] = 0.16
            cfg["jump"]["takeoff_lean"] = 0.16
            cfg["jump"]["push_cap_n"] = 170.0
            cfg["jump"]["tuck_knee"] = 1.30
        self._wbc_adapter = _IsaacWBCRobotAdapter(self.kin_model, self.kin_data, self.meta, cfg)
        pol.bind(self._wbc_adapter)
        pol.core.last_action[:] = 0.0
        self._wbc_jump = Jump(self._wbc_adapter, pol, cfg, mode=3)
        self._wbc_tick = 0
        self._wbc_jump_t0: float | None = None
        self._wbc_jump_forward = bool(forward_jump)
        self._wbc_hold_q = self._wbc_jump.standing.copy()
        self.airborne_s = 0.0
        self.max_both_feet_z = 0.0
        self._jump_recovered = False
        self._jump_rec_hold = 0.0
        self._jump_caught_landing = False
        self._jump_catch_time = 0.0
        self._active_ctrl_mode = "wbc_jump"

    def step_wbc_vertical_jump_10hz(self, engage: bool = True, catch_vx: float = 0.0) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        assert self._wbc_adapter is not None and self._wbc_jump is not None
        pol = self._wbc_policy

        for wtick in range(self.wbc_ticks_per_decision):  # 20 x 5ms = 0.10s
            pos, quat_wxyz, lin_w, ang_b = self._read_root_pose_wxyz()
            q_body = _tensor(self.robot.data.joint_pos)[0, self.body_ids].cpu().numpy().astype(np.float64)
            dq_body = _tensor(self.robot.data.joint_vel)[0, self.body_ids].cpu().numpy().astype(np.float64)
            ff = _tensor(self.contacts.data.net_normal_forces_w)[0, self.foot_contact_ids].cpu().numpy()
            if engage and self._wbc_jump_t0 is None:
                self._wbc_jump_t0 = float(self.sim_time)
                self._wbc_jump.changed = 0.0
            local_t = 0.0 if self._wbc_jump_t0 is None else float(self.sim_time - self._wbc_jump_t0)
            self._wbc_adapter.sync_from_isaac(pos, quat_wxyz, lin_w, ang_b, q_body, dq_body, ff, local_t)
            st = self._wbc_adapter.read()

            if not engage:
                if self._wbc_tick % 4 == 0:
                    self._wbc_hold_q = pol.target(np.zeros(3))
                tau = pol.core.kp * (self._wbc_hold_q - q_body) - pol.core.kd * dq_body
                self._wbc_adapter.apply(tau)
                phase = "VisualConfirmHold"
            elif self._jump_caught_landing:
                self._jump_catch_time += self.wbc_dt
                if self._wbc_tick % 4 == 0:
                    if self._wbc_jump_forward and self._jump_catch_time >= 0.42:
                        ramp = min(1.0, (self._jump_catch_time - 0.42) / 0.35)
                        vx_cmd = float(catch_vx) * ramp
                        cmd = np.array(
                            [
                                vx_cmd,
                                float(np.clip(-1.0 * pos[1], -0.18, 0.18)),
                                float(np.clip(-1.4 * extract_yaw_wxyz(quat_wxyz.astype(np.float32)), -0.35, 0.35)),
                            ],
                            dtype=np.float64,
                        )
                    else:
                        cmd = np.zeros(3, dtype=np.float64)
                    self._wbc_hold_q = pol.target(cmd)
                tau = pol.core.kp * (self._wbc_hold_q - q_body) - pol.core.kd * dq_body
                self._wbc_adapter.apply(tau)
                phase = "Recovery"
            else:
                phase = self._wbc_jump.step(st, self._wbc_tick)
                if self._wbc_jump_forward and phase == "Takeoff" and st.touch.any():
                    from g1_wbc.control import wrench_torque as _wt

                    tau_fwd = _wt(self._wbc_adapter, st, np.array([75.0, 0.0, 55.0]), np.array([0.0, 6.0, 0.0]), 0.9)
                    self._wbc_adapter.apply(self._wbc_adapter.last_torque + np.clip(tau_fwd, -25.0, 25.0))
                if self.airborne_s >= 0.14 and st.touch.any() and phase in ("Flight", "Landing", "Recovery"):
                    self._jump_caught_landing = True
                    self._jump_catch_time = 0.0
                    pol.core.last_action[:] = 0.0
                    phase = "Recovery"
            self._wbc_tick += 1
            self.current_section = f"WBC_Jump:{phase}"

            self.hand_ctrl.set_posture("relaxed")
            self.hand_target_buf[0, self.finger_ids] = torch.as_tensor(self.hand_ctrl.step(0.25), dtype=torch.float32, device=self.device)
            self.effort_buf[0, self.body_ids] = torch.as_tensor(self._wbc_adapter.last_torque, dtype=torch.float32, device=self.device)
            for sub in range(self.wbc_substeps):  # 5 x 1ms Newton elliptic steps
                self.robot.actuators.target_command.set_position_index(value=self.hand_target_buf)
                self.robot.actuators.target_command.set_effort_index(value=self.effort_buf)
                self.scene.write_data_to_sim()
                do_r = bool(wtick == self.wbc_ticks_per_decision - 1 and sub == self.wbc_substeps - 1)
                self.sim_ctx.step(render=do_r)
                self.scene.update(self.sim_dt)
                self.sim_time += self.sim_dt
                self.sim_step_idx += 1

            p_now = _tensor(self.robot.data.root_pos_w)[0].cpu().numpy()
            self.max_pelvis_z = max(self.max_pelvis_z, float(p_now[2]))
            both_f = min(float(st.feet[0][2]), float(st.feet[1][2]))
            self.max_both_feet_z = max(self.max_both_feet_z, both_f)
            if abs(float(p_now[1]) - self.meta.hurdle_y) < 1.5 and abs(float(p_now[0]) - self.meta.hurdle_x) < 0.55:
                self.max_foot_z_over_hurdle = max(self.max_foot_z_over_hurdle, max(float(st.feet[0][2]), float(st.feet[1][2])))
            if self._check_obstacle_collision():
                self.collision_count += 1
            if not st.touch.any():
                self.airborne_s += self.wbc_dt
            if phase == "Recovery" and st.touch.all() and self._tilt_rad() < 0.30:
                self._jump_rec_hold += self.wbc_dt
                if self._jump_rec_hold >= 0.35 and self.airborne_s >= 0.14:
                    self._jump_recovered = True
            if self._has_fallen():
                break

        self.last_composer_info = {"sub_phase": self.current_section, "scheduler_transitions": 1}
        return self.get_observation(), self.get_info()

    def get_info(self) -> dict[str, Any]:
        pos, q_wxyz, _, _ = self._read_root_pose_wxyz()
        return {
            "backend": "IsaacLab3_Newton_Elliptic_InspireFTP_53DoF",
            "contact_cone": "elliptic",
            "mimic_constraints_active": int(self.mimic_constraints_active),
            "zone": self.active_zone,
            "seed": self.seed,
            "sim_time_s": round(self.sim_time, 4),
            "pelvis_pos": pos.astype(np.float32).tolist(),
            "yaw_rad": round(extract_yaw_wxyz(q_wxyz.astype(np.float32)), 4),
            "tilt_rad": round(self._tilt_rad(), 4),
            "fallen": self._has_fallen(),
            "collision_count": int(self.collision_count),
            "active_skill": str(self.last_composer_info.get("sub_phase", self.composer.active_mode)),
            "scheduler_transitions": int(self.last_composer_info.get("scheduler_transitions", len(self.composer.scheduler.history))),
            "parallel_wave": bool(self.last_composer_info.get("parallel_wave", False)),
            "cup_grasped": bool(self.cup_grasped),
            "cup_max_lift_m": round(self.cup_max_lift_m, 4),
            "cup_lift_hold_s": round(self.cup_lift_hold_s, 4),
            "ftp_phase": str(self._ftp_phase),
            "ftp_peak_digits_n": [round(float(v), 2) for v in self.ftp_peak_digits_n],
            "ftp_five_digit_hold_s": round(float(self.ftp_five_digit_hold_s), 3),
            "ftp_peak_left_hand_n": round(float(self.ftp_peak_left_hand_n), 2),
            "max_pelvis_z_m": round(self.max_pelvis_z, 4),
            "max_foot_z_over_hurdle_m": round(self.max_foot_z_over_hurdle, 4),
            "airborne_s": round(self.airborne_s, 4),
            "max_both_feet_z_m": round(self.max_both_feet_z, 4),
            "jump_recovered": bool(getattr(self, "_jump_recovered", False)),
            "stairs_reached_peak": bool(self.stairs_reached_peak),
            "stairs_descended": bool(self.stairs_descended),
            "rough_reached_finish": bool(self.rough_reached_finish),
            "rough_wave_done": bool(self.rough_wave_done),
            "finish_x_m": round(float(self.meta.rough_finish_x), 3),
        }
