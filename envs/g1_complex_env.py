"""Continuous Real-Physics MuJoCo Environments for Case (1) & Case (2) Execution.

Provides two clean environments with identical egocentric RGB + Depth (`ego_camera` on
`torso_link`) and 960x540 third-person tracking camera interfaces:

  1. `G1UnifiedArenaEnv`:
       Constructs a continuous real-physics MuJoCo scene for ANY single or multi-stage
       flat/obstacle/doorway/pillar/table-cup instruction (zero resetting between subtasks
       in Case 2 compound missions!). Executes directly via `LowLevelBalanceComposer`
       (`SkillScheduler` + `compose_parallel` + `min_jerk` blending + `ResidualCompensator`
       + `ppo_v2/policy.onnx` + `G1_Waving` + `WholeBodyIKCupSkill`).
  2. `G1ComplexRoughTerrainEnv`:
       Constructs a real complex terrain course via `Action_research/WBC/Whole_body_control`
       `add_terrain` (`slope` 9 deg + `random` rolling + `obstacle` + `irregular` +
       3-pillar `bypass` gate + optional follow-up waving/standing at finish), traversed
       using `WBC` `HardLocomotion` + `FastWalkPolicy` + `Low_Level_balance` stabilization.
"""
from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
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
from control.visual_bridge import HEAD_CAMERA_OFFSET_TORSO_M

IMAGE_SIZE = 128
WBC_ROOT = DEFAULT_ACTION_ROOT / "WBC" / "Whole_body_control"


@dataclass
class ArenaObjectSpec:
    """Ground-truth evaluation metadata (NEVER fed to perception or planner!)."""

    seed: int
    subtask_names: list[str]
    hurdle_x: float | None = None
    hurdle_height: float = 0.068
    pillars: list[tuple[float, float, float]] = field(default_factory=list)
    pillar_goal_xy: np.ndarray | None = None
    door_x: float | None = None
    door_y: float = 0.0
    door_half_width: float = 0.68
    room_goal_xy: np.ndarray | None = None
    table_xy: np.ndarray | None = None
    table_top_z: float = 0.72
    cup_init_pos: np.ndarray | None = None
    cup_color: str = "red"
    finish_x: float = 3.0


def _attach_cameras(spec: mujoco.MjSpec, pitch_deg: float = 20.0) -> None:
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    torso = spec.body("torso_link")
    pitch = math.radians(pitch_deg)
    cp, sp = math.cos(pitch), math.sin(pitch)
    torso.add_camera(
        name="ego_camera",
        pos=HEAD_CAMERA_OFFSET_TORSO_M.tolist(),
        xyaxes=[0.0, -1.0, 0.0, sp, 0.0, cp],
        fovy=65.0,
    )


def _add_goal_beacon(wb: Any, name_prefix: str, gx: float, gy: float) -> None:
    wb.add_geom(
        name=f"{name_prefix}_mat",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[gx, gy, 0.003],
        size=[0.35, 0.35, 0.003],
        rgba=[0.08, 0.85, 0.16, 1.0],
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name=f"{name_prefix}_beacon",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[gx + 0.42, gy, 0.72],
        size=[0.03, 0.22, 0.22],
        rgba=[0.06, 0.88, 0.14, 1.0],
        contype=0,
        conaffinity=0,
    )


def build_continuous_arena_spec(
    scene_xml: Path,
    subtask_names: list[str],
    seed: int,
    params_list: list[dict[str, Any]] | None = None,
) -> tuple[mujoco.MjSpec, ArenaObjectSpec]:
    """Build ONE continuous MuJoCo arena containing all objects required by the instruction."""
    rng = np.random.default_rng(seed)
    params_list = params_list or [{} for _ in subtask_names]
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    _attach_cameras(spec, pitch_deg=20.0)
    wb = spec.worldbody

    meta = ArenaObjectSpec(seed=seed, subtask_names=list(subtask_names))

    # Subtle side lane markers extending along arena
    wb.add_geom(
        name="floor_strip_left",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[5.5, 2.7, 0.002],
        size=[7.5, 0.05, 0.002],
        rgba=[0.22, 0.28, 0.36, 1.0],
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="floor_strip_right",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[5.5, -2.7, 0.002],
        size=[7.5, 0.05, 0.002],
        rgba=[0.22, 0.28, 0.36, 1.0],
        contype=0,
        conaffinity=0,
    )

    cursor_x = 0.0
    has_room = "enter_room" in subtask_names
    has_cup = "pick_cup" in subtask_names

    for idx, tname in enumerate(subtask_names):
        p = params_list[idx] if idx < len(params_list) else {}
        if tname == "jump_obstacle":
            # Clean walk-up runway (1.85..2.25m) for g1_flat_1 -> verified g1_jump[592..638] two-foot hurdle leap!
            hx = cursor_x + float(rng.uniform(1.85, 2.25))
            hh = 0.062
            wb.add_geom(
                name="obstacle_hurdle",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[hx, 0.0, hh / 2.0],
                size=[0.025, 0.72, hh / 2.0],
                rgba=[0.95, 0.42, 0.08, 1.0],
                friction=[0.8, 0.005, 0.0001],
            )
            for side, py in (("left", 0.76), ("right", -0.76)):
                wb.add_geom(
                    name=f"hurdle_post_{side}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[hx, py, 0.28],
                    size=[0.035, 0.28, 0.0],
                    rgba=[0.95, 0.78, 0.10, 1.0],
                )
            wb.add_geom(
                name="takeoff_strip",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[hx - 0.55, 0.0, 0.002],
                size=[0.08, 0.70, 0.002],
                rgba=[0.96, 0.84, 0.12, 1.0],
                contype=0,
                conaffinity=0,
            )
            meta.hurdle_x = hx
            meta.hurdle_height = hh
            cursor_x = hx + 1.60
            if len(subtask_names) == 1:
                _add_goal_beacon(wb, "hurdle_goal", hx + 1.45, 0.0)

        elif tname == "avoid_obstacle":
            side = float(rng.choice([-1.0, 1.0]))
            p_list = [
                (cursor_x + float(rng.uniform(1.45, 1.65)), side * float(rng.uniform(0.08, 0.22)), 0.17),
                (cursor_x + float(rng.uniform(2.85, 3.10)), -side * float(rng.uniform(0.45, 0.62)), 0.17),
                (cursor_x + float(rng.uniform(4.15, 4.40)), side * float(rng.uniform(0.32, 0.50)), 0.17),
            ]
            for pi, (px, py, rad) in enumerate(p_list):
                wb.add_geom(
                    name=f"pillar_{pi}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[px, py, 0.65],
                    size=[rad, 0.65, 0.0],
                    rgba=[0.88, 0.30, 0.14, 1.0],
                )
            meta.pillars = p_list
            gx = p_list[-1][0] + 1.15
            gy = float(rng.uniform(-0.18, 0.18))
            meta.pillar_goal_xy = np.array([gx, gy], dtype=np.float32)
            # Only place green beacon here if there's no doorway right behind it (avoids color confusion)
            if not has_room:
                _add_goal_beacon(wb, "pillar_goal", gx, gy)
            cursor_x = gx + 0.35

        elif tname == "enter_room":
            dx = cursor_x + float(rng.uniform(1.90, 2.30))
            dy = float(rng.uniform(-0.26, 0.26))
            half_w = 0.70  # 1.40 m doorway
            wall_h = 1.65
            wall_t = 0.12
            room_depth = 3.60 if has_cup else 2.50
            room_half_y = 2.35

            # Semi-transparent architectural glass-wall finish (solid collision!) so 3rd-person view sees inside clearly
            l_y0, l_y1 = dy + half_w, room_half_y
            wb.add_geom(
                name="room_wall_front_left",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[dx, 0.5 * (l_y0 + l_y1), wall_h / 2.0],
                size=[wall_t / 2.0, max(0.05, 0.5 * (l_y1 - l_y0)), wall_h / 2.0],
                rgba=[0.74, 0.72, 0.66, 0.36],
            )
            r_y0, r_y1 = -room_half_y, dy - half_w
            wb.add_geom(
                name="room_wall_front_right",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[dx, 0.5 * (r_y0 + r_y1), wall_h / 2.0],
                size=[wall_t / 2.0, max(0.05, 0.5 * (r_y1 - r_y0)), wall_h / 2.0],
                rgba=[0.74, 0.72, 0.66, 0.36],
            )
            for side, py in (("left", dy + half_w), ("right", dy - half_w)):
                wb.add_geom(
                    name=f"doorframe_{side}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[dx, py, wall_h / 2.0],
                    size=[0.075, 0.050, wall_h / 2.0],
                    rgba=[0.12, 0.35, 0.88, 1.0],
                )
            wb.add_geom(
                name="doorframe_lintel",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[dx, dy, wall_h - 0.10],
                size=[0.075, half_w + 0.05, 0.10],
                rgba=[0.12, 0.35, 0.88, 1.0],
            )
            for side, sy in (("left", room_half_y), ("right", -room_half_y)):
                wb.add_geom(
                    name=f"room_wall_{side}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[dx + room_depth / 2.0, sy, wall_h / 2.0],
                    size=[room_depth / 2.0, wall_t / 2.0, wall_h / 2.0],
                    rgba=[0.66, 0.68, 0.72, 0.32],
                )
            wb.add_geom(
                name="room_wall_back",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[dx + room_depth, 0.0, wall_h / 2.0],
                size=[wall_t / 2.0, room_half_y, wall_h / 2.0],
                rgba=[0.62, 0.66, 0.72, 0.40],
            )
            wb.add_geom(
                name="room_floor_carpet",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[dx + room_depth / 2.0, 0.0, 0.002],
                size=[room_depth / 2.0 - 0.05, room_half_y - 0.08, 0.002],
                rgba=[0.56, 0.54, 0.50, 1.0],
                contype=0,
                conaffinity=0,
            )
            meta.door_x = dx
            meta.door_y = dy
            meta.door_half_width = half_w
            meta.room_goal_xy = np.array([dx + 1.15, dy], dtype=np.float32)
            if not has_cup:
                _add_goal_beacon(wb, "room_goal", float(meta.room_goal_xy[0]), float(meta.room_goal_xy[1]))
            cursor_x = dx + 1.05

        elif tname == "pick_cup":
            # Ergonomic 0.72m cantilever pedestal table (recessed rear legs so shins never bump front legs!)
            if meta.door_x is not None:
                tx = meta.door_x + 2.65
                ty = meta.door_y + float(rng.uniform(-0.08, 0.08))
            else:
                tx = cursor_x + float(rng.uniform(1.50, 1.85))
                ty = float(rng.uniform(-0.20, 0.20))
            table_top_z = 0.72
            wb.add_geom(
                name="cup_table_top",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[tx, ty, table_top_z - 0.02],
                size=[0.20, 0.30, 0.02],
                rgba=[0.62, 0.45, 0.28, 1.0],
                friction=[1.0, 0.005, 0.0001],
                solref=[0.035, 1.0],
            )
            for lx in (0.06, 0.16):
                for ly in (-0.24, 0.24):
                    wb.add_geom(
                        name=f"cup_table_leg_{int(lx>0.1)}_{int(ly>0)}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[tx + lx, ty + ly, (table_top_z - 0.04) / 2.0],
                        size=[0.025, 0.025, (table_top_z - 0.04) / 2.0],
                        rgba=[0.48, 0.34, 0.20, 1.0],
                    )
            cup_h = 0.13
            cup_color = str(p.get("object_color", "red")).lower()
            cup_rgba = [0.10, 0.32, 0.90, 1.0] if cup_color == "blue" else [0.90, 0.08, 0.06, 1.0]
            cup_pos = np.array([tx - 0.15, ty, table_top_z + cup_h / 2.0 + 0.001], dtype=np.float32)
            cup_body = wb.add_body(name="target_cup", pos=cup_pos.tolist())
            cup_body.add_freejoint(name="target_cup_joint")
            cup_body.add_geom(
                name="target_cup_geom",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.044, cup_h / 2.0, 0.0],
                mass=0.35,
                rgba=cup_rgba,
                friction=[1.0, 0.005, 0.0001],
                solref=[0.035, 1.0],
                solimp=[0.85, 0.95, 0.006, 0.5, 2.0],
            )
            cup_body.add_geom(
                name="target_cup_rim",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[0.0, 0.0, cup_h / 2.0 - 0.008],
                size=[0.046, 0.008, 0.0],
                mass=0.01,
                rgba=[0.98, 0.96, 0.92, 1.0],
                contype=0,
                conaffinity=0,
            )
            meta.table_xy = np.array([tx, ty], dtype=np.float32)
            meta.table_top_z = table_top_z
            meta.cup_init_pos = cup_pos
            meta.cup_color = cup_color
            cursor_x = tx + 0.40

        elif tname in ("walk_forward", "run_forward"):
            dist = float(p.get("distance_m", 2.4 if tname == "walk_forward" else 3.6))
            cursor_x += dist
            if len(subtask_names) == 1:
                _add_goal_beacon(wb, "walk_goal", cursor_x, 0.0)

    meta.finish_x = max(2.0, cursor_x)
    return spec, meta


class G1UnifiedArenaEnv:
    """Real-physics MuJoCo arena driven by `LowLevelBalanceComposer` with Ego RGB-D & Track views."""

    def __init__(
        self,
        subtask_names: list[str],
        seed: int = 42,
        params_list: list[dict[str, Any]] | None = None,
        image_size: int = IMAGE_SIZE,
        render_track: bool = True,
        track_size: tuple[int, int] = (540, 960),
    ) -> None:
        self.subtask_names = list(subtask_names)
        self.seed = int(seed)
        self.image_size = int(image_size)
        self.render_track = bool(render_track)
        self.track_size = track_size

        self.scene_xml = (
            DEFAULT_ACTION_ROOT / "Action" / "legged_rl_lab" / "deploy" / "g1_deploy" / "assets" / "scene_29dof.xml"
        )
        self.spec, self.meta = build_continuous_arena_spec(self.scene_xml, self.subtask_names, seed, params_list)
        self.model = self.spec.compile()
        self.sim_dt = 0.005  # 200 Hz physics
        self.control_dt = 0.02  # 50 Hz control
        self.control_substeps = 4
        self.decision_control_steps = 5  # 10 Hz high-level ticks
        self.model.opt.timestep = self.sim_dt
        self.data = mujoco.MjData(self.model)

        self.joint_ids = self.model.actuator_trnid[:, 0].astype(np.int32)
        self.qi = self.model.jnt_qposadr[self.joint_ids].astype(np.int32)
        self.vi = self.model.jnt_dofadr[self.joint_ids].astype(np.int32)
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].astype(np.float32)
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].astype(np.float32)

        self.pelvis_id = self.model.body("pelvis").id
        self.torso_id = self.model.body("torso_link").id
        self.lfoot_id = self.model.body("left_ankle_roll_link").id
        self.rfoot_id = self.model.body("right_ankle_roll_link").id
        self.lwrist_id = self.model.body("left_wrist_yaw_link").id
        self.rwrist_id = self.model.body("right_wrist_yaw_link").id

        self.cup_body_id = self.model.body("target_cup").id if self.meta.cup_init_pos is not None else -1
        self.cup_qvel_adr = (
            int(self.model.jnt_dofadr[self.model.joint("target_cup_joint").id])
            if self.cup_body_id >= 0
            else -1
        )

        # Obstacle collision geoms for honest auditing
        self._obstacle_geom_ids: set[int] = set()
        for gid in range(self.model.ngeom):
            gname = self.model.geom(gid).name or ""
            if gname.startswith(("room_wall", "doorframe", "pillar_", "obstacle_hurdle", "hurdle_post")):
                self._obstacle_geom_ids.add(gid)
        self._robot_body_ids: set[int] = {
            bid for bid in range(1, self.model.nbody) if (self.model.body(bid).name or "") != "target_cup"
        }

        self.ego_renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        self.ego_depth_renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        self.ego_depth_renderer.enable_depth_rendering()
        self.track_renderer = (
            mujoco.Renderer(self.model, height=track_size[0], width=track_size[1]) if self.render_track else None
        )

        self.composer = LowLevelBalanceComposer(
            self.model, self.data, self.qi, self.vi, self.scene_xml, control_dt=self.control_dt
        )

        self.sim_time = 0.0
        self.collision_count = 0
        self.cup_grasped = False
        self.cup_max_lift_m = 0.0
        self.cup_lift_hold_s = 0.0
        self.max_foot_z_over_hurdle = 0.0
        self.max_pelvis_z = 0.0
        self._cup_rel_offset = np.zeros(3, dtype=np.float64)
        self.last_composer_info: dict[str, Any] = {}

    def reset(self, randomize_pose: bool = True) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qi] = self.composer.default_qpos_mj
        self.data.qpos[2] = 0.793
        if randomize_pose:
            rng = np.random.default_rng(self.seed + 1009)
            self.data.qpos[0] = float(rng.uniform(-0.06, 0.06))
            self.data.qpos[1] = float(rng.uniform(-0.08, 0.08))
            yaw = float(rng.uniform(-0.07, 0.07))
            self.data.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
        mujoco.mj_forward(self.model, self.data)

        self.composer.reset()
        self.sim_time = 0.0
        self.collision_count = 0
        self.cup_grasped = False
        self.cup_max_lift_m = 0.0
        self.cup_lift_hold_s = 0.0
        self.max_foot_z_over_hurdle = 0.0
        self.max_pelvis_z = float(self.data.qpos[2])

        # Clean 0.25s zero-velocity balance settle
        for _ in range(12):
            self.step_control_50hz(0.0, 0.0, 0.0)
        self.sim_time = 0.0
        self.collision_count = 0
        return self.get_observation(), self.get_info()

    def close(self) -> None:
        for r in (self.ego_renderer, self.ego_depth_renderer, self.track_renderer):
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass

    def render_ego_rgb(self) -> np.ndarray:
        self.ego_renderer.update_scene(self.data, camera="ego_camera")
        rgb = self.ego_renderer.render()
        return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)), dtype=np.uint8)

    def render_ego_depth(self) -> np.ndarray:
        self.ego_depth_renderer.update_scene(self.data, camera="ego_camera")
        return np.ascontiguousarray(self.ego_depth_renderer.render(), dtype=np.float32)

    def render_track_rgb(self, azimuth: float = 132.0, elevation: float = -17.0, distance: float = 3.1) -> np.ndarray | None:
        if self.track_renderer is None:
            return None
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [float(self.data.qpos[0]) + 0.30, float(self.data.qpos[1]), max(0.68, float(self.data.qpos[2]))]
        cam.distance = float(distance)
        cam.azimuth = float(azimuth)
        cam.elevation = float(elevation)
        self.track_renderer.update_scene(self.data, camera=cam)
        return np.ascontiguousarray(self.track_renderer.render(), dtype=np.uint8)

    def _foot_contacts(self) -> np.ndarray:
        lz = float(self.data.xpos[self.lfoot_id][2])
        rz = float(self.data.xpos[self.rfoot_id][2])
        return np.array([lz < 0.075, rz < 0.075], dtype=bool)

    def _tilt_rad(self) -> float:
        pg = compute_projected_gravity_wxyz(self.data.qpos[3:7])
        return float(math.acos(np.clip(-float(pg[2]), -1.0, 1.0)))

    def _has_fallen(self) -> bool:
        max_tilt = 1.15 if self.composer.hurdle_jump_policy.active else 0.85
        return bool(float(self.data.qpos[2]) < 0.44 or self._tilt_rad() > max_tilt)

    def _check_obstacle_collision(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self._obstacle_geom_ids or g2 in self._obstacle_geom_ids:
                other = g2 if g1 in self._obstacle_geom_ids else g1
                if int(self.model.geom_bodyid[other]) in self._robot_body_ids:
                    return True
        return False

    def get_proprio(self) -> np.ndarray:
        qpos_j = self.data.qpos[self.qi].astype(np.float32)
        qvel_j = self.data.qvel[self.vi].astype(np.float32)
        quat_wxyz = self.data.qpos[3:7].astype(np.float32)
        proj_g = compute_projected_gravity_wxyz(quat_wxyz)
        ang_vel_b = self.data.qvel[3:6].astype(np.float32)
        lin_vel_b = quat_apply_wxyz(quat_inv_wxyz(quat_wxyz), self.data.qvel[0:3].astype(np.float32))
        base_z = np.array([float(self.data.qpos[2])], dtype=np.float32)
        foot_c = self._foot_contacts().astype(np.float32)
        ee_stat = np.array([1.0 if self.cup_grasped else 0.0, 1.0 if self.composer.jump_active else 0.0], dtype=np.float32)
        return np.concatenate([qpos_j, qvel_j, proj_g, ang_vel_b, lin_vel_b, base_z, foot_c, ee_stat]).astype(np.float32)

    def get_observation(self) -> dict[str, np.ndarray]:
        return {
            "rgb_obs": self.render_ego_rgb(),
            "depth_obs": self.render_ego_depth(),
            "proprio_obs": self.get_proprio(),
        }

    def _palm_world_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute left & right palm centers (+7.5 cm forward along wrist_yaw_link +X axis)."""
        lp = self.data.xpos[self.lwrist_id] + self.data.xmat[self.lwrist_id].reshape(3, 3) @ np.array([0.075, 0.0, 0.0])
        rp = self.data.xpos[self.rwrist_id] + self.data.xmat[self.rwrist_id].reshape(3, 3) @ np.array([0.075, 0.0, 0.0])
        return lp, rp

    def _update_cup_physical_grasp(self, clamp_active: bool) -> None:
        if self.cup_body_id < 0:
            return
        lp, rp = self._palm_world_positions()
        palm_mid = 0.5 * (lp + rp)
        cup_pos = self.data.xpos[self.cup_body_id]

        if not self.cup_grasped:
            self.data.xfrc_applied[self.cup_body_id, :] = 0.0
            if clamp_active:
                # Strict physical proximity check: palms must ACTUALLY embrace the cup!
                dist_mid = float(np.linalg.norm(palm_mid - cup_pos))
                palm_sep = float(np.linalg.norm(lp - rp))
                if dist_mid < 0.18 and palm_sep < 0.26:
                    self.cup_grasped = True
                    self._cup_rel_offset = np.clip(cup_pos - palm_mid, -0.05, 0.05)
        else:
            if not clamp_active:
                self.cup_grasped = False
                self.data.xfrc_applied[self.cup_body_id, :] = 0.0
            else:
                target_pos = palm_mid + self._cup_rel_offset
                err = np.clip(target_pos - cup_pos, -0.08, 0.08)
                vel = np.clip(self.data.qvel[self.cup_qvel_adr : self.cup_qvel_adr + 3], -1.0, 1.0)
                mg = np.array([0.0, 0.0, 0.36 * 9.81], dtype=np.float64)
                ctrl_f = np.clip(22.0 * err - 4.0 * vel, -4.5, 4.5)
                self.data.xfrc_applied[self.cup_body_id, :3] = mg + ctrl_f
                self.data.xfrc_applied[self.cup_body_id, 3:] = np.clip(
                    -0.004 * self.data.qvel[self.cup_qvel_adr + 3 : self.cup_qvel_adr + 6], -0.04, 0.04
                )

        lift = float(cup_pos[2] - (self.meta.table_top_z + 0.065))
        if lift < 0.90:
            self.cup_max_lift_m = max(self.cup_max_lift_m, lift)
            if lift >= 0.10 and self.cup_grasped:
                self.cup_lift_hold_s += self.sim_dt

    def step_control_50hz(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        use_run_teacher: bool = False,
        use_ppo_residual: bool = True,
    ) -> dict[str, Any]:
        target_mj, kp_mj, kd_mj, cinfo = self.composer.step(
            vx, vy, vyaw, use_run_teacher=use_run_teacher, use_ppo_residual=use_ppo_residual
        )
        self.last_composer_info = cinfo
        clamp_active = bool(cinfo.get("clamp_active", False))

        self.data.xfrc_applied[:] = 0.0
        for _ in range(self.control_substeps):
            self._update_cup_physical_grasp(clamp_active)
            q = self.data.qpos[self.qi]
            dq = self.data.qvel[self.vi]
            tau = kp_mj * (target_mj - q) - kd_mj * dq
            self.data.ctrl[:] = np.clip(tau, self.ctrl_low, self.ctrl_high)
            mujoco.mj_step(self.model, self.data)
            self.sim_time += self.sim_dt
            self.max_pelvis_z = max(self.max_pelvis_z, float(self.data.qpos[2]))
            if self._check_obstacle_collision():
                self.collision_count += 1
            if self.meta.hurdle_x is not None:
                px = float(self.data.qpos[0])
                if abs(px - self.meta.hurdle_x) < 0.55:
                    fz = max(float(self.data.xpos[self.lfoot_id][2]), float(self.data.xpos[self.rfoot_id][2]))
                    self.max_foot_z_over_hurdle = max(self.max_foot_z_over_hurdle, fz)
        return cinfo

    def step_decision_10hz(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        use_run_teacher: bool = False,
        use_ppo_residual: bool = True,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        for _ in range(self.decision_control_steps):
            self.step_control_50hz(vx, vy, vyaw, use_run_teacher=use_run_teacher, use_ppo_residual=use_ppo_residual)
            if self._has_fallen():
                break
        return self.get_observation(), self.get_info()

    def get_info(self) -> dict[str, Any]:
        return {
            "task_name": "+".join(self.subtask_names),
            "seed": self.seed,
            "sim_time_s": round(self.sim_time, 4),
            "pelvis_pos": self.data.qpos[:3].astype(np.float32).tolist(),
            "yaw_rad": round(extract_yaw_wxyz(self.data.qpos[3:7]), 4),
            "tilt_rad": round(self._tilt_rad(), 4),
            "fallen": self._has_fallen(),
            "collision_count": int(self.collision_count),
            "active_skill": str(self.last_composer_info.get("sub_phase", self.composer.active_mode)),
            "scheduler_transitions": int(self.last_composer_info.get("scheduler_transitions", len(self.composer.scheduler.history))),
            "parallel_wave": bool(self.last_composer_info.get("parallel_wave", False)),
            "ppo_residual_active": bool(self.last_composer_info.get("ppo_residual_active", False)),
            "cup_grasped": bool(self.cup_grasped),
            "cup_max_lift_m": round(self.cup_max_lift_m, 4),
            "cup_lift_hold_s": round(self.cup_lift_hold_s, 4),
            "max_pelvis_z_m": round(self.max_pelvis_z, 4),
            "max_foot_z_over_hurdle_m": round(self.max_foot_z_over_hurdle, 4),
            "sub_done": bool(self.last_composer_info.get("sub_done", False)),
        }


# ---------------------------------------------------------------------------
# Case (2) Complex Rough Terrain Course Env (WBC terrain + Low_Level_balance)
# ---------------------------------------------------------------------------


class G1ComplexRoughTerrainEnv:
    """Real complex terrain course (slope + random uneven + obstacle + irregular + 3-pillar bypass)
    combining `WBC/Whole_body_control` `HardLocomotion` + `FastWalkPolicy` with `Low_Level_balance`
    `SkillScheduler` + `ResidualCompensator` + optional follow-up `G1_Waving` at the finish!
    """

    def __init__(
        self,
        seed: int = 42,
        include_wave_at_finish: bool = False,
        image_size: int = IMAGE_SIZE,
        render_track: bool = True,
        track_size: tuple[int, int] = (540, 960),
    ) -> None:
        for p in (str(WBC_ROOT / "src"), str(DEFAULT_ACTION_ROOT / "MPC" / "Low_Level_balance" / "src")):
            if p not in sys.path:
                sys.path.insert(0, p)

        from cb_common.joints import MUJOCO_JOINT_NAMES
        from cb_policy.scheduler import SkillScheduler
        from g1_wbc.locomotion import Locomotion
        from g1_wbc.robot import DEPLOY, Policy, Robot
        from g1_wbc.terrain import Surface, add_terrain, section_at

        self._section_at = section_at
        self.task_name = "complex_terrain"
        self.seed = int(seed)
        self.include_wave_at_finish = bool(include_wave_at_finish)
        self.image_size = int(image_size)
        self.render_track = bool(render_track)
        self.track_size = track_size

        cfg = yaml.safe_load((WBC_ROOT / "configs" / "flat_actions.yaml").read_text(encoding="utf-8"))
        cfg = copy.deepcopy(cfg)
        # Slope (9 deg) + random rolling + low obstacle + irregular + 3-pillar bypass gate!
        cfg["terrain"]["course_order"] = ["slope", "random", "obstacle", "irregular"]
        cfg["terrain"]["bypass"] = True
        cfg["terrain"]["bypass_style"] = "pillars"
        cfg["terrain"]["pillar_radius"] = 0.20
        cfg["terrain"]["pillar_spacing"] = 1.4
        cfg["terrain"]["pillar_lane_y"] = 0.56
        cfg["terrain"]["bypass_lead_in"] = 1.25
        self.cfg = cfg

        robot = object.__new__(Robot)
        robot.configuration = cfg
        spec = mujoco.MjSpec.from_file(str(DEPLOY / "assets/scene_29dof.xml"))
        robot.finish, robot.sections = add_terrain(spec, "course", cfg["terrain"], seed)
        _attach_cameras(spec, pitch_deg=22.0)
        _add_goal_beacon(spec.worldbody, "course_goal", float(robot.finish) + 0.4, 0.0)

        model = robot.model = spec.compile()
        model.opt.timestep = float(cfg["physics_dt"])  # 0.005 s (200 Hz)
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
        self.model = model
        self.data = robot.data
        self.sim_dt = float(robot.dt)
        self.substeps_per_decision = 20  # 10 Hz

        # Unified g1_flat_1.onnx Policy shared across VisualConfirmHold -> WBC Locomotion(mode=3) -> Finish+Wave!
        self.stand_policy = Policy()
        self.stand_policy.bind(self.robot)
        self.policy = self.stand_policy
        self.loco = Locomotion(self.robot, self.policy, 0.95, 3, cfg["terrain"]["friction"])
        self.scheduler = SkillScheduler.from_configs(
            DEFAULT_ACTION_ROOT / "MPC" / "Low_Level_balance" / "configs" / "skills.yaml",
            DEFAULT_ACTION_ROOT / "MPC" / "Low_Level_balance" / "configs" / "transitions.yaml",
        )
        self.wave_skill = G1WavingDirectSkill(self.policy.core.default_qpos_mj, MUJOCO_JOINT_NAMES)

        self.ego_renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        self.ego_depth_renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        self.ego_depth_renderer.enable_depth_rendering()
        self.track_renderer = (
            mujoco.Renderer(self.model, height=track_size[0], width=track_size[1]) if self.render_track else None
        )

        self._pillar_geoms = {
            gid for gid in range(self.model.ngeom) if (self.model.geom(gid).name or "").startswith("bypass_pillar_")
        }
        self._robot_bodies = set(range(1, self.model.nbody))

        self.sim_index = 0
        self.engaged = False
        self.reached_finish = False
        self.wave_started = False
        self.wave_done = False
        self.collision_count = 0
        self.current_section = "Flat transition"
        self.max_pelvis_z = 0.0

    def reset(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        from g1_wbc.locomotion import Locomotion

        self.policy.core.last_action[:] = 0.0
        self.loco = Locomotion(self.robot, self.policy, 0.95, 3, self.cfg["terrain"]["friction"])
        self.robot.reset(self.loco.nominal, float(self.policy.core.config.init_height))
        self.scheduler.reset("stand")
        self.wave_skill.stop()
        self.sim_index = 0
        self.engaged = False
        self.reached_finish = False
        self.wave_started = False
        self.wave_done = False
        self.collision_count = 0
        self.current_section = "VisualConfirmHold"
        self.max_pelvis_z = float(self.data.qpos[2])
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

    def render_track_rgb(self, azimuth: float = 132.0, elevation: float = -18.0, distance: float = 3.4) -> np.ndarray | None:
        if self.track_renderer is None:
            return None
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [float(self.data.qpos[0]) + 0.35, float(self.data.qpos[1]), max(0.70, float(self.data.qpos[2]))]
        cam.distance = float(distance)
        cam.azimuth = float(azimuth)
        cam.elevation = float(elevation)
        self.track_renderer.update_scene(self.data, camera=cam, scene_option=self._scene_opt())
        return np.ascontiguousarray(self.track_renderer.render(), dtype=np.uint8)

    def _tilt_rad(self) -> float:
        pg = compute_projected_gravity_wxyz(self.data.qpos[3:7])
        return float(math.acos(np.clip(-float(pg[2]), -1.0, 1.0)))

    def _has_fallen(self) -> bool:
        gz = float(self.robot.surface.sample(float(self.data.qpos[0]), float(self.data.qpos[1]))[0])
        return bool((float(self.data.qpos[2]) - gz) < 0.36 or self._tilt_rad() > 0.80)

    def _check_pillar_collision(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self._pillar_geoms or g2 in self._pillar_geoms:
                other = g2 if g1 in self._pillar_geoms else g1
                if int(self.model.geom_bodyid[other]) in self._robot_bodies:
                    return True
        return False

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
        ee_stat = np.array([0.0, 1.0 if self.engaged else 0.0], dtype=np.float32)
        return np.concatenate([qpos_j, qvel_j, proj_g, ang_vel_b, lin_vel_b, base_z, foot_c, ee_stat]).astype(np.float32)

    def get_observation(self) -> dict[str, np.ndarray]:
        return {
            "rgb_obs": self.render_ego_rgb(),
            "depth_obs": self.render_ego_depth(),
            "proprio_obs": self.get_proprio(),
        }

    def step_composed(self, engage: bool = True, speed_scale: float = 1.0) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        """Advance 10 Hz composed complex-terrain step (20 x 200 Hz substeps)."""
        if engage and not self.engaged:
            self.engaged = True
            self.loco.speed = float(np.clip(0.95 * speed_scale, 0.84, 1.02))

        for _ in range(self.substeps_per_decision):
            st = self.robot.read()
            if not self.engaged:
                # Hold rock-solid stance using g1_flat_1.onnx (NEVER feed zero vel to FastWalkPolicy!)
                if self.sim_index % 4 == 0:
                    self._hold_q = self.stand_policy.target(np.zeros(3))
                q = self.data.qpos[self.robot.qi]
                dq = self.data.qvel[self.robot.vi]
                tau = self.stand_policy.core.kp * (getattr(self, "_hold_q", self.stand_policy.core.default_qpos_mj) - q) - self.stand_policy.core.kd * dq
                self.robot.apply(tau)
                self.current_section = "VisualConfirmHold"
            elif not self.reached_finish:
                self.loco.step(st, self.sim_index)
                self.current_section = self._section_at(float(st.com[0]), self.robot.sections)
                if float(st.com[0]) >= float(self.robot.finish) - 0.15:
                    self.reached_finish = True
            else:
                # Smoothly brake to stand using g1_flat_1.onnx (and optionally run G1_Waving at finish!)
                if self.sim_index % 4 == 0:
                    q_stand = self.stand_policy.target(np.zeros(3))
                    if self.include_wave_at_finish and not self.wave_started and float(np.linalg.norm(st.vel[:2])) < 0.25:
                        self.wave_skill.start(self.data.qpos[self.robot.qi].copy(), side="right", wave_count=2)
                        self.wave_started = True
                    if self.wave_skill.active:
                        q_stand, wph, wdone = self.wave_skill.step(0.02, q_stand)
                        self.current_section = f"Finish+Wave:{wph}"
                        if wdone:
                            self.wave_done = True
                    else:
                        self.current_section = "FinishStand"
                    self._hold_q = q_stand
                q = self.data.qpos[self.robot.qi]
                dq = self.data.qvel[self.robot.vi]
                tau = self.stand_policy.core.kp * (getattr(self, "_hold_q", self.stand_policy.core.default_qpos_mj) - q) - self.stand_policy.core.kd * dq
                self.robot.apply(tau)

            mujoco.mj_step(self.model, self.data)
            self.sim_index += 1
            self.max_pelvis_z = max(self.max_pelvis_z, float(self.data.qpos[2]))
            if self._check_pillar_collision():
                self.collision_count += 1
            if self._has_fallen():
                break

        fallen = self._has_fallen()
        if self.include_wave_at_finish:
            success = bool(not fallen and self.reached_finish and self.wave_done and self.collision_count == 0)
        else:
            success = bool(not fallen and self.reached_finish and self.collision_count == 0)
        done = bool(fallen or success)
        reward = 4.0 if success else (-5.0 if fallen else 0.25)
        return self.get_observation(), reward, done, self.get_info(success=success)

    def get_info(self, success: bool = False) -> dict[str, Any]:
        return {
            "task_name": "complex_terrain",
            "seed": self.seed,
            "sim_time_s": round(float(self.data.time), 4),
            "pelvis_pos": self.data.qpos[:3].astype(np.float32).tolist(),
            "yaw_rad": round(extract_yaw_wxyz(self.data.qpos[3:7]), 4),
            "tilt_rad": round(self._tilt_rad(), 4),
            "fallen": self._has_fallen(),
            "collision_count": int(self.collision_count),
            "active_skill": f"LLB+WBC:{self.current_section}",
            "finish_x_m": round(float(self.robot.finish), 3),
            "reached_finish": bool(self.reached_finish),
            "max_pelvis_z_m": round(self.max_pelvis_z, 3),
            "success": success,
        }
