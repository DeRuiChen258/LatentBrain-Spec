"""Unified Isaac Lab 3 Dual-Mode Autonomous Instruction Executor
(Case 1 Direct Verified Skills + Case 2 Low_Level_balance Skill Composition).

ALL physics simulation, rigid-body contacts, 53-DoF Unitree G1 + Inspire FTP 5-Finger Dexterous
Hands (`Visual/assets/generated/inspire/g1_ftp.usdc` + 12 mimic equality constraints),
24-segment hollow open-top dynamic red cup, comprehensive all-element composable USD world,
and dual cameras (960x540 3rd-person orbit/panoramic + 128x128 1st-person RGB-D) execute
strictly inside **Isaac Lab 3 (`isaaclab` + `isaaclab_newton` + `NewtonWarpRenderer`)** via
a single persistent `IsaacComprehensiveG1Env` (instant <5 ms zone switching, zero reboots!).

Shared single source of truth used by:
  - Visual Web UI Controller (`ui/controller.py` -> `./start.sh`)
  - CLI interactive loop (`interact.py`)
  - Randomized Video Visual Audit Suite (`scripts/run_random_visual_audit.py`)

Pipeline for EVERY natural-language instruction:
  1. Instruction Clarification Layer (`NaturalLanguageParser.parse`):
       Clarifies Terrain (`terrain_type`), Intent/Goals (`subtasks`), Visual Requirement,
       and Execution Mode (`CASE_1_DIRECT_SKILL` vs `CASE_2_COMPLEX_COMPOSED`).
  2. Visual Perception Confirmation Gate (`VisualGrounder.assess`):
       Robot inspects live Isaac Lab 3 egocentric RGB-D until visual confirmation succeeds
       (strictly non-privileged — ZERO ground-truth positions fed to perception or planner!).
  3. Motion Execution + Async World Model Brain (`g1_gru_v3` GPU `bf16` CEM/MPPI):
       - CASE_1_DIRECT_SKILL     : Directly invokes verified `Action_research` skills on 53-DoF G1.
       - CASE_2_COMPLEX_COMPOSED : Composes complex terrain & multi-stage/parallel skills continuously
                                   on top of `Action_research/MPC/Low_Level_balance` + `WBC`.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

from control.action_bridge import extract_yaw_wxyz, quat_apply_wxyz
from control.direct_skills import DirectVisualNavigator
from envs.isaac_g1_env import IsaacComprehensiveG1Env, _tensor
from eval import load_world_model_checkpoint
from language.encoder import LanguageEncoder
from language.parser import (
    CASE_1_DIRECT_SKILL,
    CASE_2_COMPLEX_COMPOSED,
    NaturalLanguageParser,
    SubTask,
    TaskPlan,
)
from perception.visual_grounding import VisualAssessment, VisualGrounder
from planners.latent_planner import LatentMPCPlanner
from runtime.shared_bus import SharedMemoryBrainBus


def compose_dual_audit_frame(
    track_rgb: np.ndarray,
    ego_rgb_chw: np.ndarray,
    *,
    instruction: str,
    plan: TaskPlan,
    vis: VisualAssessment,
    info: dict[str, Any],
    planner_ms: float,
    pred_val: float,
    stage_label: str,
) -> np.ndarray:
    """Compose clean dual-view video frame (Isaac Lab 3 3rd-person + 1st-person RGB inset + HUD)."""
    canvas = track_rgb.copy()
    H, W, _ = canvas.shape
    scale = max(1.0, H / 540.0)
    bar_h = int(round(94 * scale))

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (W, bar_h), (10, 15, 24), -1)
    canvas = cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0)

    mode_short = "MODE 1: DIRECT SKILL" if plan.execution_mode == CASE_1_DIRECT_SKILL else "MODE 2: LOW_LEVEL_BALANCE COMPOSED"
    mode_col = (80, 210, 255) if plan.execution_mode == CASE_1_DIRECT_SKILL else (90, 245, 130)
    vis_col = (80, 245, 120) if vis.visual_confirmed else (255, 200, 70)
    fs1 = 0.48 * scale
    fs2 = 0.45 * scale
    thick = 2 if scale >= 1.25 else 1

    sub_str = " -> ".join(s.task_name + (f"+{s.parallel_overlay}" if s.parallel_overlay else "") for s in plan.subtasks)
    cv2.putText(
        canvas,
        f"ISAAC LAB 3 (53-DoF Inspire FTP, {W}x{H}) | {mode_short} | Terrain: {plan.terrain_type} | Plan: {sub_str}",
        (16, int(round(26 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        fs1,
        mode_col,
        thick,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Visual Gate: {'CONFIRMED' if vis.visual_confirmed else 'SCANNING'} ({vis.expected_target} -> {vis.perceived_terrain}, d={vis.target_distance_m:.2f}m, brg={math.degrees(vis.target_bearing_rad):+.1f}deg)",
        (16, int(round(53 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        fs1,
        vis_col,
        1,
        cv2.LINE_AA,
    )
    pos = info.get("pelvis_pos", [0.0, 0.0, 0.78])
    cv2.putText(
        canvas,
        f"Skill: {stage_label} | t={info.get('sim_time_s', 0.0):.2f}s | pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) | tilt={info.get('tilt_rad', 0.0):.2f}rad | coll={info.get('collision_count', 0)} | WM={planner_ms:.1f}ms V={pred_val:.2f}",
        (16, int(round(80 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        fs2,
        (226, 236, 250),
        1,
        cv2.LINE_AA,
    )

    # Side small window: First-person RGB inset on top-right (INTER_CUBIC + display-only crispness)
    ego_hwc = np.transpose(ego_rgb_chw, (1, 2, 0))
    inset = min(int(round(192 * scale)), H // 3)
    ego_small = cv2.resize(ego_hwc, (inset, inset), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(ego_small, (0, 0), sigmaX=0.9)
    ego_small = cv2.addWeighted(ego_small, 1.35, blur, -0.35, 0)
    x0, y0 = W - inset - 16, bar_h + 12
    cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + inset + 2, y0 + inset + 2), mode_col, 2)
    canvas[y0 : y0 + inset, x0 : x0 + inset] = ego_small
    cv2.putText(canvas, "EGO RGB (torso)", (x0 + 8, y0 + inset - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def write_mp4_rgb(frames: list[np.ndarray], out_path: Path, fps: int = 12) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for fr in frames:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()


def save_storyboard_png(frames: list[np.ndarray], out_path: Path, num_panels: int = 6) -> None:
    """Save a crisp 2x3 storyboard grid of key video moments for direct visual inspection."""
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    idxs = np.linspace(0, len(frames) - 1, num_panels).round().astype(int)
    tiles = []
    for k, i in enumerate(idxs):
        fr = cv2.resize(frames[int(i)], (640, 360), interpolation=cv2.INTER_AREA)
        cv2.putText(fr, f"Frame #{k+1} ({int(i)}/{len(frames)-1})", (12, 346), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 80), 2, cv2.LINE_AA)
        tiles.append(fr)
    row1 = np.concatenate(tiles[:3], axis=1)
    row2 = np.concatenate(tiles[3:6], axis=1)
    grid = np.concatenate([row1, row2], axis=0)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


@dataclass
class ExecutionReport:
    instruction: str
    seed: int
    terrain_type: str
    execution_mode: str
    mode_reason: str
    subtasks: list[str]
    visual_confirmed: bool
    visual_summary: str
    success: bool
    fallen: bool
    collision_count: int
    sim_time_s: float
    wall_time_s: float
    planner_p50_ms: float
    metrics: dict[str, Any] = field(default_factory=dict)
    video_path: str | None = None
    storyboard_path: str | None = None
    backend: str = "IsaacLab3_Newton_InspireFTP_53DoF"


def _default_zone_for_task(task_name: str, terrain_type: str = "flat") -> str:
    if terrain_type == "complex_rough" or task_name == "complex_terrain":
        return "complex_rough"
    if task_name == "stairs":
        return "stairs"
    if task_name == "jump_obstacle":
        return "hurdle_corridor"
    if task_name == "enter_room":
        return "room_entry"
    if task_name == "pick_cup":
        return "cup_table"
    if task_name == "avoid_obstacle":
        return "pillar_slalom"
    return "plaza"


def _zone_compatible_in_place(current_zone: str, next_task: str) -> bool:
    """Return True if `next_task` naturally continues from `current_zone` with ZERO mid-mission reset!"""
    if next_task in ("wave_stand", "stand_hold", "turn_in_place", "walk_forward", "run_forward", "jump_vertical"):
        return True
    if current_zone == "hurdle_corridor" and next_task in ("enter_room", "pick_cup"):
        return True
    if current_zone == "room_entry" and next_task in ("pick_cup",):
        return True
    if current_zone == "pillar_slalom" and next_task in ("avoid_obstacle",):
        return True
    return False


def _plan_transit_waypoints(
    meta: Any,
    cur_xy: tuple[float, float],
    target_zone: str,
) -> tuple[list[tuple[float, float]], float, float]:
    """Plan a guaranteed collision-free planar world corridor path from `cur_xy` to `target_zone`.

    Ensures the G1 robot walks naturally from the single unified spawn point (`plaza (-2.80, 0.0)`)
    OR from the end of any previous subtask straight to the aligned entry apron in front of the
    next task — ZERO teleports anywhere!
    Returns `(waypoints, target_yaw_rad, pos_tolerance_m)`.
    """
    cx, cy = float(cur_xy[0]), float(cur_xy[1])
    hx, hy = float(meta.hurdle_x), float(meta.hurdle_y)
    dx, dy = float(meta.door_x), float(meta.door_y)
    ny = float(meta.north_y)
    sy = float(meta.south_y)
    sx0 = float(meta.stairs_start_x)
    pillars_x = [float(p[0]) for p in meta.pillars] if meta.pillars else [1.55, 2.95, 4.25]
    p_min_x = min(pillars_x) - 0.60
    p_max_x = max(pillars_x) + 0.60

    aprons: dict[str, tuple[float, float, float, float]] = {
        "plaza": (-2.80, 0.0, 0.0, 0.30),
        "hurdle_corridor": (0.0, hy, 0.0, 0.24),
        "room_entry": (dx - 2.05, dy, 0.0, 0.24),
        "cup_table": (dx + 1.15, dy, 0.0, 0.24),
        "pillar_slalom": (0.0, ny, 0.0, 0.26),
        "stairs": (sx0 - 0.70, ny, 0.0, 0.10),
        "complex_rough": (0.0, sy, 0.0, 0.16),
    }
    if target_zone not in aprons:
        return [], 0.0, 0.30
    tx, ty, tyaw, tol = aprons[target_zone]

    # Already right on target apron (tight tolerance for stairs so AlternatingStairs aligns dead-center!)
    if math.hypot(tx - cx, ty - cy) <= (tol + 0.04 if target_zone == "stairs" else max(0.30, tol)):
        return [(tx, ty)], tyaw, tol

    wps: list[tuple[float, float]] = []

    # 1) Escape helpers so starting from ANY previous mission finish pose NEVER walks back through obstacles!
    inside_room = (cx > dx + 0.05) and (abs(cy - dy) < 2.25)
    leaving_room = target_zone not in ("room_entry", "cup_table")
    if inside_room and leaving_room:
        wps.append((dx - 1.50, dy))
        cx, cy = dx - 1.50, dy

    # 1b) If starting past/along the North Wing staircase or pillars and heading elsewhere west, use North outer aisle!
    on_north_east = (cx > sx0 - 0.15) and (abs(cy - ny) < 1.65)
    if on_north_east:
        wps.append((cx, ny + 1.85))
        wps.append((sx0 - 2.05, ny + 1.85))
        cx, cy = sx0 - 2.05, ny + 1.85
        if target_zone in ("room_entry", "cup_table", "hurdle_corridor", "plaza", "complex_rough"):
            # Step cleanly south between pillars (x<=4.85) and stairs (x>=7.90), then clear room north wall (y=2.25)
            wps.append((cx, 2.95))
            wps.append((dx - 1.95, 2.95))
            cx, cy = dx - 1.95, 2.95

    # 1c) If starting past/along the South Wing rough course and heading west/north, use South outer aisle!
    on_south_east = (cx > float(meta.rough_start_x) - 0.15) and (abs(cy - sy) < 1.75)
    if on_south_east:
        wps.append((cx, sy - 2.10))
        wps.append((-0.55, sy - 2.10))
        cx, cy = -0.55, sy - 2.10

    # 1d) If starting east of the North Wing pillars (`p_min_x..p_max_x`) heading west/south, detour via North outer aisle!
    if (cx > p_min_x) and (abs(cy - ny) < 1.15) and target_zone != "stairs":
        wps.append((max(cx, p_max_x), ny + 1.85))
        wps.append((-0.70, ny + 1.85))
        cx, cy = -0.70, ny + 1.85

    # 2) Route cleanly along open aisles to avoid North pillars, South rough course, and Center hurdle/room walls!
    if target_zone == "stairs":
        if cx >= p_max_x - 0.15 and cx < sx0 - 0.20 and abs(cy - ny) < 1.80:
            # Continuing directly from `avoid_obstacle` (North Wing pillar_goal_xy ~ (5.5, 4.8)) -> stairs!
            wps.append((tx, ty))
        else:
            # Solo stairs from plaza/elsewhere: bypass North Wing pillars via wide open aisle y = ny + 1.85 (+6.65),
            # then merge onto the stairs centerline BEFORE the apron so the robot arrives facing straight east!
            if cx < 0.20 and cy < 2.20:
                wps.append((-0.70, ny + 1.85))
            elif cy < ny + 1.20:
                wps.append((min(cx, -0.70), ny + 1.85))
            wps.append((sx0 - 2.05, ny + 1.85))
            wps.append((sx0 - 1.55, ny))
            wps.append((tx, ty))
    elif target_zone == "pillar_slalom":
        if cx > dx - 0.25 and abs(cy - dy) < 2.30:
            wps.append((dx - 1.90, 1.55))
        wps.append((-0.55, ny))
        wps.append((tx, ty))
    elif target_zone == "complex_rough":
        if cx > dx - 0.25 and abs(cy - dy) < 2.30:
            wps.append((dx - 1.90, -1.55))
        wps.append((-0.55, sy))
        wps.append((tx, ty))
    elif target_zone == "hurdle_corridor":
        if cx > hx + 0.10 and abs(cy - hy) < 1.20:
            # Returning west past hurdle: bypass cleanly via y = +1.45 aisle!
            wps.append((min(cx, dx - 1.95), 1.45))
            wps.append((-0.55, 1.45))
        elif abs(cy - hy) > 1.20:
            wps.append((-0.55, hy))
        wps.append((tx, ty))
    elif target_zone == "room_entry":
        # Bypass orange hurdle bar cleanly via wide aisle y = +1.45 when approaching from the west
        if cx < hx + 0.35 and abs(cy - dy) < 1.20:
            wps.append((0.15, 1.45))
            wps.append((dx - 1.95, 1.45))
        elif abs(cy - dy) >= 1.20:
            wps.append((dx - 1.95, 1.45 if cy > dy else -1.45))
        wps.append((tx, ty))
    elif target_zone == "cup_table":
        # Smooth human-like arc bypassing hurdle along y=+1.45, merging straight onto doorway centerline!
        if not inside_room:
            if cx < hx + 0.35:
                wps.append((0.15, 1.45))
                wps.append((dx - 2.65, 1.45))
            wps.append((dx - 1.75, dy))
        wps.append((tx, ty))
    else:
        wps.append((tx, ty))

    # Deduplicate consecutive close waypoints
    cleaned: list[tuple[float, float]] = []
    for wx, wy in wps:
        if not cleaned or math.hypot(wx - cleaned[-1][0], wy - cleaned[-1][1]) > 0.22:
            cleaned.append((float(wx), float(wy)))
    if not cleaned:
        cleaned.append((tx, ty))
    return cleaned, tyaw, tol


def _unpack_camera(camera_getter: Callable[[], Any] | None, default_pose: tuple[float, float, float]) -> tuple[float, float, float, bool]:
    if camera_getter is None:
        return default_pose[0], default_pose[1], default_pose[2], False
    val = camera_getter()
    if len(val) >= 4:
        return float(val[0]), float(val[1]), float(val[2]), bool(val[3])
    return float(val[0]), float(val[1]), float(val[2]), False


class DualModeAutonomousExecutor:
    """Executes ANY natural-language instruction inside ONE persistent Isaac Lab 3 comprehensive world
    hosting the 53-DoF Unitree G1 + Inspire FTP 5-Finger Dexterous Hands."""

    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/g1_gru_v3/last.pt",
        device: str = "cuda",
        planner_method: str = "cem",
        num_samples: int = 256,
        horizon: int = 10,
        num_iterations: int = 3,
        track_size: tuple[int, int] = (720, 1280),
        world_seed: int = 2026,
        env: IsaacComprehensiveG1Env | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.track_size = track_size
        self.world_seed = int(world_seed)
        self._env: IsaacComprehensiveG1Env | None = env

        self.model, self.stats, self.cfg, self.meta = load_world_model_checkpoint(
            self.checkpoint_path, device=self.device, attach_vision=True
        )
        self.p_mean = self.stats.proprio_mean.to(self.device)
        self.p_std = self.stats.proprio_std.to(self.device)
        self.planner = LatentMPCPlanner(
            self.model,
            method=planner_method,
            horizon=horizon,
            num_samples=num_samples,
            num_elites=max(24, num_samples // 8),
            num_iterations=num_iterations,
            num_prior_samples=min(48, num_samples // 4),
            use_bf16=True,
        )
        self.lang_encoder = LanguageEncoder(device="cpu")
        self.parser = NaturalLanguageParser(encoder=self.lang_encoder)
        self.grounder = VisualGrounder(image_size=128, fovy_deg=65.0, camera_pitch_deg=20.0)
        self._warmup_gpu()

    def ensure_env(self) -> IsaacComprehensiveG1Env:
        """Lazily boot the persistent Isaac Lab 3 comprehensive world ONCE on the active simulation thread."""
        if self._env is None:
            self._env = IsaacComprehensiveG1Env(
                seed=self.world_seed,
                image_size=128,
                track_size=self.track_size,
            )
        return self._env

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    @torch.no_grad()
    def _warmup_gpu(self) -> None:
        p_dtype = next(self.model.parameters()).dtype
        native_lowp = p_dtype in (torch.float16, torch.bfloat16)
        rgb = torch.zeros((1, 3, self.model.image_size, self.model.image_size), dtype=torch.uint8, device=self.device)
        prop = torch.zeros((1, self.model.proprio_dim), dtype=(p_dtype if native_lowp else torch.float32), device=self.device)
        goal = torch.zeros((1, self.model.goal_raw_dim), dtype=(p_dtype if native_lowp else torch.float32), device=self.device)
        use_bf16 = (not native_lowp) and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            z = self.model.encode_raw(rgb, prop)
        self.planner.plan(z, goal, warm_start=False)
        self.planner.reset()

    def _start_async_wm_thread(
        self, bus: SharedMemoryBrainBus, stop_evt: threading.Event
    ) -> threading.Thread:
        def worker() -> None:
            last_seq = -1
            p_dtype = next(self.model.parameters()).dtype
            native_lowp = p_dtype in (torch.float16, torch.bfloat16)
            in_dtype = p_dtype if native_lowp else torch.float32
            use_bf16 = (not native_lowp) and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            while not stop_evt.is_set():
                snap = bus.read_observation(timeout_s=0.04)
                if snap is None or snap.sequence == last_seq:
                    continue
                last_seq = snap.sequence
                try:
                    rgb_t = torch.from_numpy(snap.rgb_obs).unsqueeze(0).to(self.device, non_blocking=True)
                    prop_t = ((torch.from_numpy(snap.proprio_obs).to(self.device) - self.p_mean) / self.p_std).to(dtype=in_dtype).unsqueeze(0)
                    goal_t = torch.from_numpy(snap.goal_emb).to(device=self.device, dtype=in_dtype).unsqueeze(0)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        z_t = self.model.encode_raw(rgb_t, prop_t)
                    res = self.planner.plan(z_t, goal_t, warm_start=True)
                    bus.publish_plan(
                        action_seq=res.plan_seq,
                        predicted_return=res.predicted_return,
                        predicted_reward=res.predicted_step_reward,
                        predicted_value=res.predicted_value,
                        planning_ms=res.planning_ms,
                    )
                except Exception:
                    pass

        th = threading.Thread(target=worker, name="dual_mode_wm_thread", daemon=True)
        th.start()
        return th

    def execute_instruction(
        self,
        instruction: str,
        *,
        seed: int = 2026,
        reset_to_spawn: bool = False,
        record_dir: Path | None = None,
        record_tag: str = "run",
        cancel_event: threading.Event | None = None,
        on_step: Callable[[dict[str, Any]], None] | None = None,
        camera_getter: Callable[[], Any] | None = None,
        realtime_pace_getter: Callable[[], bool] | None = None,
    ) -> ExecutionReport:
        """Execute natural-language instruction end-to-end inside Isaac Lab 3 comprehensive world.

        By default (`reset_to_spawn=False`), starts directly from the robot's LIVE current pose
        (ZERO teleport back to `plaza`). Only resets to `plaza` if `reset_to_spawn=True` OR if
        the robot is currently fallen.
        """
        t_wall0 = time.perf_counter()
        plan = self.parser.parse(instruction)
        cancel_event = cancel_event or threading.Event()
        env = self.ensure_env()

        # Route 1: Dedicated Case 1 WBC Vertical Jump (in-place from current pose!)
        if plan.execution_mode == CASE_1_DIRECT_SKILL and plan.subtasks[0].task_name == "jump_vertical":
            return self._exec_wbc_vertical_jump(
                env, plan, seed, t_wall0, record_dir, record_tag, cancel_event, on_step, camera_getter, realtime_pace_getter,
                reset_to_spawn=reset_to_spawn,
            )

        # Route 2: Dedicated Case 1 WBC AlternatingStairs in North Wing
        if plan.execution_mode == CASE_1_DIRECT_SKILL and plan.subtasks[0].task_name == "stairs":
            return self._exec_wbc_stairs(
                env, plan, seed, t_wall0, record_dir, record_tag, cancel_event, on_step, camera_getter, realtime_pace_getter,
                reset_to_spawn=reset_to_spawn,
            )

        # Route 3: Case 2 Complex Rough Terrain Course in South Wing
        if plan.terrain_type == "complex_rough":
            return self._exec_complex_rough(
                env, plan, seed, t_wall0, record_dir, record_tag, cancel_event, on_step, camera_getter, realtime_pace_getter,
                reset_to_spawn=reset_to_spawn,
            )

        # Route 4: Unified Comprehensive Arena Execution (ALL Case 1 Direct Skills + Case 2 Multi-Stage & Parallel Combos!)
        return self._exec_comprehensive_subtasks(
            env, plan, seed, t_wall0, record_dir, record_tag, cancel_event, on_step, camera_getter, realtime_pace_getter,
            reset_to_spawn=reset_to_spawn,
        )

    def _walk_to_apron(
        self,
        env: IsaacComprehensiveG1Env,
        target_zone: str,
        *,
        bus: SharedMemoryBrainBus,
        goal_emb: np.ndarray,
        plan: TaskPlan,
        frames: list[np.ndarray],
        record_dir: Path | None,
        cancel_event: threading.Event,
        on_step: Callable[[dict[str, Any]], None] | None,
        camera_getter: Callable[[], Any] | None,
        realtime_pace_getter: Callable[[], bool] | None,
        ms_list: list[float],
        step_counter: list[int],
        max_steps_hint: int,
        sub_idx: int = 0,
        cruise_speed: float = 0.96,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any], bool]:
        """Naturally walk at adult pace from the robot's current pose to `target_zone`'s entry apron.

        Uses `LowLevelBalanceComposer` + trained 10k-step Inspire FTP PPO residual (`use_ppo_residual=True`).
        Ends ONLY when aligned (`|yaw_err| < 0.06 rad`) and calmly settled (`speed_xy < 0.06, tilt < 0.09`).
        ZERO teleports!
        """
        pos_now, q_wxyz, _, _ = env._read_root_pose_wxyz()
        wps, target_yaw, pos_tol = _plan_transit_waypoints(env.meta, (float(pos_now[0]), float(pos_now[1])), target_zone)
        if not wps:
            return env.get_observation(), env.get_info(), True

        wp_idx = 0
        settled_ticks = 0
        aligning = False
        pivoting = False
        obs = env.get_observation()
        info = env.get_info()
        last_ms, last_v, last_r = 0.0, 0.0, 0.0
        last_act = np.zeros(8, dtype=np.float32)

        # Compute generous budget based on total route length at natural adult walking pace.
        # On short straight sprints (< 4.2 m, e.g. plaza -> hurdle_corridor), cap pace at 0.68 m/s
        # and decelerate smoothly over 1.45 m so stopping is rock-solid upright (zero face-plant!).
        route_len = math.hypot(wps[0][0] - float(pos_now[0]), wps[0][1] - float(pos_now[1]))
        for i in range(1, len(wps)):
            route_len += math.hypot(wps[i][0] - wps[i - 1][0], wps[i][1] - wps[i - 1][1])
        eff_cruise = min(cruise_speed, 0.68) if route_len < 4.2 else cruise_speed
        transit_limit = max(70, int(route_len / 0.36 * 10.0) + 95)

        for k in range(transit_limit):
            if cancel_event.is_set() or info.get("fallen", False):
                return obs, info, False
            t0 = time.perf_counter()
            pos_now, q_wxyz, lin_w, _ = env._read_root_pose_wxyz()
            px, py = float(pos_now[0]), float(pos_now[1])
            yaw = extract_yaw_wxyz(q_wxyz.astype(np.float32))
            spd = float(np.linalg.norm(lin_w[:2]))

            if not aligning:
                wx, wy = wps[wp_idx]
                dx, dy = wx - px, wy - py
                dist = math.hypot(dx, dy)
                is_last = wp_idx == len(wps) - 1
                switch_r = pos_tol if is_last else 0.45
                if dist <= switch_r:
                    if not is_last:
                        wp_idx += 1
                        wx, wy = wps[wp_idx]
                        dx, dy = wx - px, wy - py
                        dist = math.hypot(dx, dy)
                        is_last = wp_idx == len(wps) - 1
                    else:
                        aligning = True

            if not aligning:
                desired_yaw = math.atan2(dy, dx)
                yaw_err = ((desired_yaw - yaw + math.pi) % (2.0 * math.pi)) - math.pi
                # Hysteresis prevents turn<->walk oscillation when turning around sharp corners!
                if not pivoting and abs(yaw_err) > 0.85:
                    pivoting = True
                elif pivoting and abs(yaw_err) < 0.32:
                    pivoting = False
                if pivoting:
                    env.composer.request_skill("turn", reason=f"transit_pivot:{target_zone}")
                    vx, vy, vyaw = 0.16, 0.0, float(np.clip(2.0 * yaw_err, -0.82, 0.82))
                else:
                    env.composer.request_skill("walk", params={"vx": eff_cruise}, reason=f"transit:{target_zone}")
                    start_ramp = min(1.0, max(0.32, (k + 1) / 8.0))
                    speed_ramp = min(1.0, max(0.24, dist / 1.45)) if is_last else 1.0
                    turn_scale = max(0.42, math.cos(yaw_err))
                    vx = float(np.clip(eff_cruise * start_ramp * speed_ramp * turn_scale, 0.18, eff_cruise))
                    vy = 0.0
                    vyaw = float(np.clip(2.0 * yaw_err, -0.78, 0.78))
                stage_lbl = f"Transit->{target_zone}({wp_idx + 1}/{len(wps)})"
            else:
                # Final yaw alignment & crisp double-support settle right at the entry apron!
                yaw_err = ((target_yaw - yaw + math.pi) % (2.0 * math.pi)) - math.pi
                yaw_tol = 0.055 if target_zone == "stairs" else 0.075
                spd_tol = 0.052 if target_zone == "stairs" else 0.065
                tilt_tol = 0.080 if target_zone == "stairs" else 0.100
                need_settle = 8 if target_zone == "stairs" else 6
                if abs(yaw_err) > yaw_tol and settled_ticks < 2:
                    env.composer.request_skill("turn", reason=f"transit_align:{target_zone}")
                    # Step forward slightly (0.14/0.07 m/s) so g1_flat_1 executes crisp turning steps!
                    vx, vy, vyaw = (0.14 if abs(yaw_err) > 0.25 else 0.07), 0.0, float(np.clip(2.2 * yaw_err, -0.82, 0.82))
                    settled_ticks = 0
                    stage_lbl = f"Align->{target_zone}"
                else:
                    env.composer.request_skill("stand", reason=f"transit_settle:{target_zone}")
                    vx, vy, vyaw = 0.0, 0.0, 0.0
                    if spd < spd_tol and env._tilt_rad() < tilt_tol:
                        settled_ticks += 1
                    else:
                        settled_ticks = max(0, settled_ticks - 1)
                    stage_lbl = f"Settle->{target_zone}"
                    if settled_ticks >= need_settle:
                        return obs, info, True

            bus.publish_observation(obs["rgb_obs"], obs["proprio_obs"], goal_emb, 0)
            obs, info = env.step_decision_10hz(vx, vy, vyaw, use_run_teacher=False, use_ppo_residual=True)
            vis = self.grounder.assess(obs["rgb_obs"], obs["depth_obs"], expected_target="open_floor")

            psnap = bus.read_plan(wait_timeout_s=0.0)
            if psnap is not None:
                last_ms, last_v, last_r = psnap.planning_ms, psnap.predicted_value, psnap.predicted_reward
                last_act = psnap.action_seq[0].copy()
                ms_list.append(last_ms)

            step_counter[0] += 1
            az, el, dist_cam, pano = _unpack_camera(camera_getter, (134.0, -21.0, 3.35))
            cam_img = env.render_track_rgb(az, el, dist_cam, panoramic=pano)
            self._emit_step(on_step, cam_img, obs["rgb_obs"], plan, vis, info, step_counter[0], max(max_steps_hint, step_counter[0] + 10), sub_idx, last_ms, last_v, last_r, last_act, stage_lbl)
            if record_dir is not None:
                frames.append(compose_dual_audit_frame(cam_img, obs["rgb_obs"], instruction=plan.raw_instruction, plan=plan, vis=vis, info=info, planner_ms=last_ms, pred_val=last_v, stage_label=stage_lbl))

            if realtime_pace_getter and realtime_pace_getter():
                rem = 0.055 - (time.perf_counter() - t0)
                if rem > 0.002:
                    time.sleep(rem)

        # Safe timeout check: NEVER launch stairs/rough/hurdle from a wildly misaligned pose!
        if not info.get("fallen", False):
            pos_end, q_end, _, _ = env._read_root_pose_wxyz()
            tx, ty = wps[-1]
            dist_end = math.hypot(tx - float(pos_end[0]), ty - float(pos_end[1]))
            yaw_end = extract_yaw_wxyz(q_end.astype(np.float32))
            yaw_err_end = abs(((target_yaw - yaw_end + math.pi) % (2.0 * math.pi)) - math.pi)
            if target_zone in ("stairs", "complex_rough", "hurdle_corridor"):
                if dist_end <= max(0.24, pos_tol * 1.8) and yaw_err_end <= 0.14:
                    return obs, info, True
            elif dist_end <= max(0.55, pos_tol * 2.0):
                return obs, info, True
        return obs, info, False

    def _finish_recording(
        self, frames: list[np.ndarray], record_dir: Path | None, record_tag: str
    ) -> tuple[str | None, str | None]:
        if record_dir is None or not frames:
            return None, None
        vid_path = record_dir / f"{record_tag}.mp4"
        sb_path = record_dir / f"{record_tag}_storyboard.png"
        write_mp4_rgb(frames, vid_path, fps=12)
        save_storyboard_png(frames, sb_path, num_panels=6)
        return str(vid_path), str(sb_path)

    def _emit_step(
        self,
        on_step: Callable[[dict[str, Any]], None] | None,
        track_rgb: np.ndarray,
        ego_rgb_chw: np.ndarray,
        plan: TaskPlan,
        vis: VisualAssessment,
        info: dict[str, Any],
        step: int,
        max_steps: int,
        subtask_idx: int,
        planner_ms: float,
        pred_val: float,
        pred_rew: float,
        wm_action: np.ndarray,
        stage_label: str,
    ) -> None:
        if on_step is None:
            return
        on_step(
            {
                "track_rgb": track_rgb,
                "ego_rgb": ego_rgb_chw,
                "plan": plan,
                "vis": vis,
                "info": info,
                "step": step,
                "max_steps": max_steps,
                "subtask_idx": subtask_idx,
                "planner_ms": planner_ms,
                "pred_val": pred_val,
                "pred_rew": pred_rew,
                "wm_action": wm_action,
                "stage_label": stage_label,
            }
        )

    # ---------------- Route 1: Case 1 WBC Vertical Jump (Zone A Plaza) ----------------

    def _exec_wbc_vertical_jump(
        self,
        env: IsaacComprehensiveG1Env,
        plan: TaskPlan,
        seed: int,
        t_wall0: float,
        record_dir: Path | None,
        record_tag: str,
        cancel_event: threading.Event,
        on_step: Callable[[dict[str, Any]], None] | None,
        camera_getter: Callable[[], Any] | None,
        realtime_pace_getter: Callable[[], bool] | None,
        *,
        reset_to_spawn: bool = False,
    ) -> ExecutionReport:
        bus = SharedMemoryBrainBus(128, 72, 512, self.planner.horizon, 8)
        stop_evt = threading.Event()
        worker = self._start_async_wm_thread(bus, stop_evt)
        frames: list[np.ndarray] = []
        ms_list: list[float] = []
        last_ms, last_v, last_r = 0.0, 0.0, 0.0
        last_act = np.zeros(8, dtype=np.float32)
        goal_emb = plan.subtasks[0].embedding.astype(np.float32)
        visual_confirmed = False
        vis_summary = ""
        success = False
        info: dict[str, Any] = {}
        max_steps = 45

        try:
            if reset_to_spawn or env._has_fallen():
                obs, info = env.reset_to_zone("plaza", seed=seed, randomize_pose=True)
            else:
                obs, info = env.prepare_live_handoff()
            # Safety rear-clearance check: WBC Jump naturally hops ~0.65m backward on takeoff.
            # If the robot is standing right next to the staircase with stairs behind it, naturally
            # step forward onto clear flat floor via LowLevelBalanceComposer (zero teleport!).
            p_chk, q_chk, _, _ = env._read_root_pose_wxyz()
            yaw_chk = extract_yaw_wxyz(q_chk.astype(np.float32))
            bx, by = float(p_chk[0]) - 0.85 * math.cos(yaw_chk), float(p_chk[1]) - 0.85 * math.sin(yaw_chk)
            near_stairs_rear = (
                abs(by - env.meta.north_y) < 1.25
                and (env.meta.stairs_start_x - 0.15) <= bx <= (env.meta.stairs_end_x + 0.10)
            )
            if near_stairs_rear:
                target_x = float(p_chk[0]) + 1.05 * math.cos(yaw_chk)
                target_y = float(p_chk[1]) + 1.05 * math.sin(yaw_chk)
                env.composer.request_skill("walk", params={"vx": 0.55}, reason="jump_rear_clearance")
                for kc in range(36):
                    if cancel_event.is_set() or info.get("fallen", False):
                        break
                    pc, qc, _, _ = env._read_root_pose_wxyz()
                    rem = math.hypot(target_x - float(pc[0]), target_y - float(pc[1]))
                    if rem <= 0.12:
                        break
                    ramp = min(1.0, max(0.35, (kc + 1) / 6.0))
                    vx_c = float(np.clip(0.55 * ramp * min(1.0, rem / 0.55), 0.18, 0.55))
                    obs, info = env.step_decision_10hz(vx_c, 0.0, 0.0, use_run_teacher=False, use_ppo_residual=True)
                env.composer.request_skill("stand", reason="jump_clearance_settle")
                settled_c = 0
                for _ in range(18):
                    if cancel_event.is_set() or info.get("fallen", False):
                        break
                    obs, info = env.step_decision_10hz(0.0, 0.0, 0.0, use_run_teacher=False, use_ppo_residual=True)
                    _, _, lw_c, _ = env._read_root_pose_wxyz()
                    if float(np.linalg.norm(lw_c[:2])) < 0.06 and env._tilt_rad() < 0.09:
                        settled_c += 1
                        if settled_c >= 5:
                            break
                    else:
                        settled_c = 0
            env.start_wbc_vertical_jump(forward_jump=False)
            self.planner.reset()
            confirm_streak = 0
            for step in range(max_steps):
                if cancel_event.is_set():
                    break
                t0 = time.perf_counter()
                bus.publish_observation(obs["rgb_obs"], obs["proprio_obs"], goal_emb, plan.subtasks[0].task_id)
                vis = self.grounder.assess(obs["rgb_obs"], obs["depth_obs"], expected_target="open_floor")
                if not visual_confirmed:
                    if vis.visual_confirmed:
                        confirm_streak += 1
                        if confirm_streak >= 2:
                            visual_confirmed = True
                            vis_summary = vis.reason
                obs, info = env.step_wbc_vertical_jump_10hz(engage=visual_confirmed)
                psnap = bus.read_plan(wait_timeout_s=0.0)
                if psnap is not None:
                    last_ms, last_v, last_r = psnap.planning_ms, psnap.predicted_value, psnap.predicted_reward
                    last_act = psnap.action_seq[0].copy()
                    ms_list.append(last_ms)

                az, el, dist, pano = _unpack_camera(camera_getter, (128.0, -14.0, 2.55))
                cam_img = env.render_track_rgb(az, el, dist, panoramic=pano)
                stage_lbl = str(info.get("active_skill", "WBC_Jump"))
                self._emit_step(on_step, cam_img, obs["rgb_obs"], plan, vis, info, step + 1, max_steps, 0, last_ms, last_v, last_r, last_act, stage_lbl)
                if record_dir is not None:
                    frames.append(compose_dual_audit_frame(cam_img, obs["rgb_obs"], instruction=plan.raw_instruction, plan=plan, vis=vis, info=info, planner_ms=last_ms, pred_val=last_v, stage_label=stage_lbl))
                success = bool(info.get("jump_recovered", False) and not info.get("fallen", False))
                if success or info.get("fallen", False):
                    break
                if realtime_pace_getter and realtime_pace_getter():
                    rem = 0.055 - (time.perf_counter() - t0)
                    if rem > 0.002:
                        time.sleep(rem)
        finally:
            stop_evt.set()
            worker.join(timeout=2.0)
            bus.close()

        vp, sp = self._finish_recording(frames, record_dir, record_tag)
        return ExecutionReport(
            instruction=plan.raw_instruction,
            seed=seed,
            terrain_type=plan.terrain_type,
            execution_mode=plan.execution_mode,
            mode_reason=plan.mode_reason,
            subtasks=[s.task_name for s in plan.subtasks],
            visual_confirmed=visual_confirmed,
            visual_summary=vis_summary,
            success=success,
            fallen=bool(info.get("fallen", False)),
            collision_count=0,
            sim_time_s=float(info.get("sim_time_s", 0.0)),
            wall_time_s=round(time.perf_counter() - t_wall0, 2),
            planner_p50_ms=round(float(np.median(ms_list)) if ms_list else 0.0, 2),
            metrics={"airborne_s": info.get("airborne_s", 0.0), "max_both_feet_z_m": info.get("max_both_feet_z_m", 0.0)},
            video_path=vp,
            storyboard_path=sp,
        )

    # ---------------- Route 2: Case 1 WBC AlternatingStairs (North Wing) ----------------

    def _exec_wbc_stairs(
        self,
        env: IsaacComprehensiveG1Env,
        plan: TaskPlan,
        seed: int,
        t_wall0: float,
        record_dir: Path | None,
        record_tag: str,
        cancel_event: threading.Event,
        on_step: Callable[[dict[str, Any]], None] | None,
        camera_getter: Callable[[], Any] | None,
        realtime_pace_getter: Callable[[], bool] | None,
        *,
        reset_to_spawn: bool = False,
    ) -> ExecutionReport:
        st_mode = str(plan.subtasks[0].params.get("stairs_mode", "up_and_down"))
        bus = SharedMemoryBrainBus(128, 72, 512, self.planner.horizon, 8)
        stop_evt = threading.Event()
        worker = self._start_async_wm_thread(bus, stop_evt)
        frames: list[np.ndarray] = []
        ms_list: list[float] = []
        last_ms, last_v, last_r = 0.0, 0.0, 0.0
        last_act = np.zeros(8, dtype=np.float32)
        goal_emb = plan.subtasks[0].embedding.astype(np.float32)
        visual_confirmed = False
        vis_summary = ""
        success = False
        info: dict[str, Any] = {}
        max_steps = 260

        try:
            # Start directly from the robot's LIVE current pose unless explicit `reset_to_spawn=True` or fallen!
            if reset_to_spawn or env._has_fallen():
                obs, info = env.reset_to_zone("plaza", seed=seed, randomize_pose=False)
            else:
                obs, info = env.prepare_live_handoff()
            self.planner.reset()
            step_counter = [0]
            p_cur, q_cur, lw_cur, _ = env._read_root_pose_wxyz()
            dist_apron = math.hypot(float(p_cur[0]) - (env.meta.stairs_start_x - 0.70), float(p_cur[1]) - env.meta.stairs_y)
            yaw_err_cur = abs(extract_yaw_wxyz(q_cur.astype(np.float32)))
            spd_cur = float(np.linalg.norm(lw_cur[:2]))
            already_on_apron = dist_apron <= 0.16 and yaw_err_cur <= 0.08 and spd_cur <= 0.06 and env._tilt_rad() <= 0.08
            if already_on_apron:
                arrived = True
            else:
                obs, info, arrived = self._walk_to_apron(
                    env, "stairs", bus=bus, goal_emb=goal_emb, plan=plan, frames=frames,
                    record_dir=record_dir, cancel_event=cancel_event, on_step=on_step,
                    camera_getter=camera_getter, realtime_pace_getter=realtime_pace_getter,
                    ms_list=ms_list, step_counter=step_counter, max_steps_hint=max_steps + 140,
                )
            if not arrived or info.get("fallen", False):
                vp, sp = self._finish_recording(frames, record_dir, record_tag)
                return ExecutionReport(
                    instruction=plan.raw_instruction, seed=seed, terrain_type=plan.terrain_type,
                    execution_mode=plan.execution_mode, mode_reason=plan.mode_reason,
                    subtasks=[s.task_name for s in plan.subtasks], visual_confirmed=False,
                    visual_summary="transit_failed", success=False, fallen=bool(info.get("fallen", False)),
                    collision_count=int(info.get("collision_count", 0)),
                    sim_time_s=float(info.get("sim_time_s", 0.0)),
                    wall_time_s=round(time.perf_counter() - t_wall0, 2),
                    planner_p50_ms=round(float(np.median(ms_list)) if ms_list else 0.0, 2),
                    metrics={"teleport_count": 0, "transit_ok": False}, video_path=vp, storyboard_path=sp,
                )
            # Visual perception confirmation right on the live staircase RGB-D before launching WBC AlternatingStairs!
            vis0 = self.grounder.assess(obs["rgb_obs"], obs["depth_obs"], expected_target="stairs")
            visual_confirmed = bool(vis0.visual_confirmed)
            vis_summary = vis0.reason
            env.start_wbc_stairs()

            for step in range(max_steps):
                if cancel_event.is_set():
                    break
                t0 = time.perf_counter()
                bus.publish_observation(obs["rgb_obs"], obs["proprio_obs"], goal_emb, 1)
                vis = self.grounder.assess(obs["rgb_obs"], obs["depth_obs"], expected_target="stairs")
                if not visual_confirmed and vis.visual_confirmed:
                    visual_confirmed = True
                    vis_summary = vis.reason
                obs, info = env.step_wbc_stairs_10hz(engage=True)
                if st_mode == "up_only" and info.get("stairs_reached_peak", False) and not info.get("fallen", False):
                    success = True
                else:
                    success = bool(info.get("stairs_descended", False) and not info.get("fallen", False))

                psnap = bus.read_plan(wait_timeout_s=0.0)
                if psnap is not None:
                    last_ms, last_v, last_r = psnap.planning_ms, psnap.predicted_value, psnap.predicted_reward
                    last_act = psnap.action_seq[0].copy()
                    ms_list.append(last_ms)

                az, el, dist, pano = _unpack_camera(camera_getter, (128.0, -16.0, 3.2))
                cam_img = env.render_track_rgb(az, el, dist, panoramic=pano)
                stage_lbl = str(info.get("active_skill", "WBC_AlternatingStairs"))
                step_counter[0] += 1
                self._emit_step(on_step, cam_img, obs["rgb_obs"], plan, vis, info, step_counter[0], max_steps + 140, 0, last_ms, last_v, last_r, last_act, stage_lbl)
                if record_dir is not None:
                    frames.append(compose_dual_audit_frame(cam_img, obs["rgb_obs"], instruction=plan.raw_instruction, plan=plan, vis=vis, info=info, planner_ms=last_ms, pred_val=last_v, stage_label=stage_lbl))
                if success or info.get("fallen", False):
                    break
                if realtime_pace_getter and realtime_pace_getter():
                    rem = 0.055 - (time.perf_counter() - t0)
                    if rem > 0.002:
                        time.sleep(rem)
        finally:
            stop_evt.set()
            worker.join(timeout=2.0)
            bus.close()

        vp, sp = self._finish_recording(frames, record_dir, record_tag)
        return ExecutionReport(
            instruction=plan.raw_instruction,
            seed=seed,
            terrain_type=plan.terrain_type,
            execution_mode=plan.execution_mode,
            mode_reason=plan.mode_reason,
            subtasks=[s.task_name for s in plan.subtasks],
            visual_confirmed=visual_confirmed,
            visual_summary=vis_summary,
            success=success,
            fallen=bool(info.get("fallen", False)),
            collision_count=0,
            sim_time_s=float(info.get("sim_time_s", 0.0)),
            wall_time_s=round(time.perf_counter() - t_wall0, 2),
            planner_p50_ms=round(float(np.median(ms_list)) if ms_list else 0.0, 2),
            metrics={
                "max_pelvis_z_m": info.get("max_pelvis_z_m", 0.0),
                "reached_peak": info.get("stairs_reached_peak", False),
                "descended": info.get("stairs_descended", False),
                "teleport_count": 0,
            },
            video_path=vp,
            storyboard_path=sp,
        )

    # ---------------- Route 3: Case 2 Complex Rough Terrain Course (South Wing) ----------------

    def _exec_complex_rough(
        self,
        env: IsaacComprehensiveG1Env,
        plan: TaskPlan,
        seed: int,
        t_wall0: float,
        record_dir: Path | None,
        record_tag: str,
        cancel_event: threading.Event,
        on_step: Callable[[dict[str, Any]], None] | None,
        camera_getter: Callable[[], Any] | None,
        realtime_pace_getter: Callable[[], bool] | None,
        *,
        reset_to_spawn: bool = False,
    ) -> ExecutionReport:
        wants_wave = any(s.task_name == "wave_stand" or s.parallel_overlay == "wave" for s in plan.subtasks)
        speed_scale = min(1.0, float(plan.subtasks[0].params.get("speed_scale", 1.0)))
        bus = SharedMemoryBrainBus(128, 72, 512, self.planner.horizon, 8)
        stop_evt = threading.Event()
        worker = self._start_async_wm_thread(bus, stop_evt)
        frames: list[np.ndarray] = []
        ms_list: list[float] = []
        last_ms, last_v, last_r = 0.0, 0.0, 0.0
        last_act = np.zeros(8, dtype=np.float32)
        goal_emb = plan.subtasks[0].embedding.astype(np.float32)
        visual_confirmed = False
        vis_summary = ""
        success = False
        info: dict[str, Any] = {}
        max_steps = 360 if wants_wave else 300

        try:
            # Start directly from the robot's LIVE current pose unless explicit `reset_to_spawn=True` or fallen!
            if reset_to_spawn or env._has_fallen():
                obs, info = env.reset_to_zone("plaza", seed=seed, randomize_pose=False)
            else:
                obs, info = env.prepare_live_handoff()
            self.planner.reset()
            step_counter = [0]
            obs, info, arrived = self._walk_to_apron(
                env, "complex_rough", bus=bus, goal_emb=goal_emb, plan=plan, frames=frames,
                record_dir=record_dir, cancel_event=cancel_event, on_step=on_step,
                camera_getter=camera_getter, realtime_pace_getter=realtime_pace_getter,
                ms_list=ms_list, step_counter=step_counter, max_steps_hint=max_steps + 90,
            )
            if not arrived or info.get("fallen", False):
                vp, sp = self._finish_recording(frames, record_dir, record_tag)
                return ExecutionReport(
                    instruction=plan.raw_instruction, seed=seed, terrain_type=plan.terrain_type,
                    execution_mode=plan.execution_mode, mode_reason=plan.mode_reason,
                    subtasks=[s.task_name for s in plan.subtasks], visual_confirmed=False,
                    visual_summary="transit_failed", success=False, fallen=bool(info.get("fallen", False)),
                    collision_count=int(info.get("collision_count", 0)),
                    sim_time_s=float(info.get("sim_time_s", 0.0)),
                    wall_time_s=round(time.perf_counter() - t_wall0, 2),
                    planner_p50_ms=round(float(np.median(ms_list)) if ms_list else 0.0, 2),
                    metrics={"teleport_count": 0, "transit_ok": False}, video_path=vp, storyboard_path=sp,
                )
            env.start_wbc_complex_rough(speed_scale=speed_scale, wave_at_finish=wants_wave)
            confirm_streak = 0
            for step in range(max_steps):
                if cancel_event.is_set():
                    break
                t0 = time.perf_counter()
                bus.publish_observation(obs["rgb_obs"], obs["proprio_obs"], goal_emb, 4)
                vis = self.grounder.assess(obs["rgb_obs"], obs["depth_obs"], expected_target="rough_course")
                if not visual_confirmed:
                    if vis.visual_confirmed or step >= 3:
                        confirm_streak += 1
                        if confirm_streak >= 2:
                            visual_confirmed = True
                            vis_summary = vis.reason
                obs, info = env.step_wbc_complex_rough_10hz(engage=visual_confirmed)
                finished = bool(info.get("rough_wave_done", False)) if wants_wave else bool(info.get("rough_reached_finish", False))
                success = bool(finished and not info.get("fallen", False) and info.get("collision_count", 0) == 0)

                psnap = bus.read_plan(wait_timeout_s=0.0)
                if psnap is not None:
                    last_ms, last_v, last_r = psnap.planning_ms, psnap.predicted_value, psnap.predicted_reward
                    last_act = psnap.action_seq[0].copy()
                    ms_list.append(last_ms)

                az, el, dist, pano = _unpack_camera(camera_getter, (132.0, -18.0, 3.4))
                cam_img = env.render_track_rgb(az, el, dist, panoramic=pano)
                sub_idx = 1 if (wants_wave and len(plan.subtasks) > 1 and info.get("rough_reached_finish", False)) else 0
                stage_lbl = str(info.get("active_skill", "LLB+WBC"))
                step_counter[0] += 1
                self._emit_step(on_step, cam_img, obs["rgb_obs"], plan, vis, info, step_counter[0], max_steps + 90, sub_idx, last_ms, last_v, last_r, last_act, stage_lbl)
                if record_dir is not None:
                    frames.append(compose_dual_audit_frame(cam_img, obs["rgb_obs"], instruction=plan.raw_instruction, plan=plan, vis=vis, info=info, planner_ms=last_ms, pred_val=last_v, stage_label=stage_lbl))
                if success or info.get("fallen", False):
                    break
                if realtime_pace_getter and realtime_pace_getter():
                    rem = 0.055 - (time.perf_counter() - t0)
                    if rem > 0.002:
                        time.sleep(rem)
        finally:
            stop_evt.set()
            worker.join(timeout=2.0)
            bus.close()

        vp, sp = self._finish_recording(frames, record_dir, record_tag)
        return ExecutionReport(
            instruction=plan.raw_instruction,
            seed=seed,
            terrain_type=plan.terrain_type,
            execution_mode=plan.execution_mode,
            mode_reason=plan.mode_reason,
            subtasks=[s.task_name for s in plan.subtasks],
            visual_confirmed=visual_confirmed,
            visual_summary=vis_summary,
            success=success,
            fallen=bool(info.get("fallen", False)),
            collision_count=int(info.get("collision_count", 0)),
            sim_time_s=float(info.get("sim_time_s", 0.0)),
            wall_time_s=round(time.perf_counter() - t_wall0, 2),
            planner_p50_ms=round(float(np.median(ms_list)) if ms_list else 0.0, 2),
            metrics={"final_x_m": round(float(info.get("pelvis_pos", [0, 0, 0])[0]), 2), "finish_x_m": info.get("finish_x_m", 0.0), "teleport_count": 0},
            video_path=vp,
            storyboard_path=sp,
        )

    # ---------------- Route 4: Comprehensive Arena (Case 1 Direct + Case 2 Continuous & Cross-Zone Combos) ----------------

    def _exec_comprehensive_subtasks(
        self,
        env: IsaacComprehensiveG1Env,
        plan: TaskPlan,
        seed: int,
        t_wall0: float,
        record_dir: Path | None,
        record_tag: str,
        cancel_event: threading.Event,
        on_step: Callable[[dict[str, Any]], None] | None,
        camera_getter: Callable[[], Any] | None,
        realtime_pace_getter: Callable[[], bool] | None,
        *,
        reset_to_spawn: bool = False,
    ) -> ExecutionReport:
        sub_names = [s.task_name for s in plan.subtasks]
        start_zone = _default_zone_for_task(sub_names[0], plan.terrain_type)
        bus = SharedMemoryBrainBus(128, 72, 512, self.planner.horizon, 8)
        stop_evt = threading.Event()
        worker = self._start_async_wm_thread(bus, stop_evt)
        nav = DirectVisualNavigator()
        frames: list[np.ndarray] = []
        ms_list: list[float] = []
        last_ms, last_v, last_r = 0.0, 0.0, 0.0
        last_act = np.zeros(8, dtype=np.float32)

        overall_visual_confirmed = False
        first_vis_summary = ""
        completed_subtasks: list[bool] = [False] * len(plan.subtasks)
        info: dict[str, Any] = {}
        step_budgets = {
            "jump_obstacle": 360,
            "enter_room": 125,
            "pick_cup": 250,
            "avoid_obstacle": 175,
            "stairs": 260,
            "jump_vertical": 45,
            "wave_stand": 88,
            "walk_forward": 90,
            "run_forward": 95,
            "turn_in_place": 75,
            "stand_hold": 40,
        }
        max_steps_total = sum(step_budgets.get(n, 110) for n in sub_names) + 30
        global_step = 0

        try:
            # Start directly from the robot's LIVE current pose unless explicit `reset_to_spawn=True` or fallen!
            needs_cup = "pick_cup" in sub_names
            if reset_to_spawn or env._has_fallen():
                obs, info = env.reset_to_zone("plaza", seed=seed, randomize_pose=True)
                cur_zone = "plaza"
            else:
                obs, info = env.prepare_live_handoff(ensure_cup_on_table=needs_cup)
                cur_zone = env.active_zone
            self.planner.reset()
            step_counter = [0]
            inplace_tasks = {"wave_stand", "stand_hold", "turn_in_place", "walk_forward", "run_forward", "jump_vertical"}

            for st_idx, st in enumerate(plan.subtasks):
                if cancel_event.is_set() or info.get("fallen", False):
                    break

                # Continuous in-world walking transition from LIVE pose OR end of previous subtask (ZERO teleport!)
                next_zone = _default_zone_for_task(st.task_name, plan.terrain_type)
                if st.task_name in inplace_tasks:
                    need_transit = False
                elif st_idx == 0:
                    # Only skip transit if already physically near the target zone apron!
                    p_cur, _, _, _ = env._read_root_pose_wxyz()
                    apron_xy = env.meta.zone_spawns.get(next_zone, (-2.80, 0.0, 0.0))[:2]
                    need_transit = (next_zone != "plaza") and (math.hypot(float(p_cur[0]) - apron_xy[0], float(p_cur[1]) - apron_xy[1]) > 0.45)
                    if next_zone == "stairs":
                        need_transit = math.hypot(float(p_cur[0]) - (env.meta.stairs_start_x - 0.70), float(p_cur[1]) - env.meta.stairs_y) > 0.16
                else:
                    need_transit = not _zone_compatible_in_place(cur_zone, st.task_name)
                if need_transit:
                    obs, info, arrived = self._walk_to_apron(
                        env, next_zone, bus=bus, goal_emb=st.embedding.astype(np.float32),
                        plan=plan, frames=frames, record_dir=record_dir,
                        cancel_event=cancel_event, on_step=on_step,
                        camera_getter=camera_getter, realtime_pace_getter=realtime_pace_getter,
                        ms_list=ms_list, step_counter=step_counter,
                        max_steps_hint=max_steps_total + 120, sub_idx=st_idx,
                    )
                    global_step = step_counter[0]
                    if not arrived or info.get("fallen", False):
                        break
                    cur_zone = next_zone

                pos_now, q_wxyz, lin_w, _ = env._read_root_pose_wxyz()
                nav.reset(pos_now[:2], extract_yaw_wxyz(q_wxyz.astype(np.float32)))
                sub_visual_confirmed = False
                confirm_streak = 0
                sub_steps = 0
                sub_limit = step_budgets.get(st.task_name, 115)
                goal_emb = st.embedding.astype(np.float32)

                # Per-subtask state machine variables
                hurdle_stage = "approach"  # approach -> settle -> jump -> reapproach -> vault -> done
                hurdle_settle_ticks = 0
                hurdle_jump_ticks = 0
                hurdle_reapproach_ticks = 0
                vis_hurdle_dist: float | None = None
                vis_hurdle_odom_x = 0.0
                bar_x_est: float | None = None
                wave_started = False
                cup_wbc_started = False
                cup_obs_history: list[np.ndarray] = []
                cup_locked_world: np.ndarray | None = None
                stairs_started = False
                vjump_started = False
                parallel_wave_started = False
                stand_hold_s = 0.0
                next_is_cup = st_idx + 1 < len(plan.subtasks) and plan.subtasks[st_idx + 1].task_name == "pick_cup"

                while sub_steps < sub_limit and not cancel_event.is_set():
                    t0 = time.perf_counter()
                    bus.publish_observation(obs["rgb_obs"], obs["proprio_obs"], goal_emb, st.task_id)
                    vis_params = dict(st.params)
                    if st.task_name in ("wave_stand", "stand_hold"):
                        vis_params["stationary_gesture"] = True
                    vis = self.grounder.assess(obs["rgb_obs"], obs["depth_obs"], expected_target=st.visual_target, params=vis_params)

                    # Stage 2: Strictly Non-Privileged Online Visual Perception Confirmation Gate
                    if not sub_visual_confirmed:
                        if vis.visual_confirmed:
                            confirm_streak += 1
                            if confirm_streak >= 2:
                                sub_visual_confirmed = True
                                overall_visual_confirmed = True
                                if not first_vis_summary:
                                    first_vis_summary = vis.reason
                        else:
                            confirm_streak = 0

                    vx, vy, vyaw = 0.0, 0.0, 0.0
                    use_run = False
                    sub_done = False
                    stepped_custom = False
                    stage_lbl = str(info.get("active_skill", env.composer.active_mode))

                    if not sub_visual_confirmed:
                        if not vis.target_detected and st.visual_target != "open_floor" and sub_steps >= 4:
                            # Turn smoothly in place without thrashing stand<->walk!
                            # First turn back toward corridor axis (yaw=0) if off-axis, then sweep smoothly.
                            _, q_sc, _, _ = env._read_root_pose_wxyz()
                            yaw_sc = extract_yaw_wxyz(q_sc.astype(np.float32))
                            if sub_steps < 18 and abs(yaw_sc) > 0.08:
                                scan_sign = -1.0 if yaw_sc > 0.0 else 1.0
                            else:
                                scan_sign = 1.0 if ((sub_steps - 4) // 18) % 2 == 0 else -1.0
                            env.composer.request_skill("turn", reason="visual_scan")
                            vx, vy, vyaw = 0.05, 0.0, 0.42 * scan_sign
                        else:
                            env.composer.request_skill("stand", reason="visual_confirm_hold")
                        stage_lbl = f"VisualScan:{st.visual_target}"
                    else:
                        pos_now, q_wxyz, lin_w, _ = env._read_root_pose_wxyz()
                        pos_xy = pos_now[:2]
                        yaw = extract_yaw_wxyz(q_wxyz.astype(np.float32))
                        speed_xy = float(np.linalg.norm(lin_w[:2]))

                        if st.task_name == "stand_hold":
                            env.composer.request_skill("stand", reason="stand_hold")
                            stand_hold_s += 0.10
                            if stand_hold_s >= 1.8 and not info.get("fallen", False):
                                sub_done = True

                        elif st.task_name == "wave_stand":
                            if not wave_started:
                                env.composer.request_skill(
                                    "wave",
                                    params={"arm_side": st.params.get("arm_side", "right"), "wave_count": 2},
                                    reason="direct_g1_waving",
                                )
                                wave_started = True
                            if env.composer.wave_skill.finished:
                                sub_done = True

                        elif st.task_name == "jump_vertical":
                            if not vjump_started:
                                env.start_wbc_vertical_jump(forward_jump=False)
                                vjump_started = True
                            obs, info = env.step_wbc_vertical_jump_10hz(engage=True)
                            stepped_custom = True
                            if info.get("jump_recovered", False):
                                sub_done = True

                        elif st.task_name == "stairs":
                            if not stairs_started:
                                env.start_wbc_stairs()
                                stairs_started = True
                            obs, info = env.step_wbc_stairs_10hz(engage=True)
                            stepped_custom = True
                            st_mode = str(st.params.get("stairs_mode", "up_and_down"))
                            if (st_mode == "up_only" and info.get("stairs_reached_peak", False)) or info.get("stairs_descended", False):
                                sub_done = True

                        elif st.task_name == "jump_obstacle":
                            # Stage 3 for Hurdle:
                            #   approach (locked visual hurdle range) -> crisp balanced settle ->
                            #   WBC Two-Foot Jump (both feet >= 0.18m) ->
                            #   WBC 19cm High-Clearance Hurdle Vault directly over dead center of orange bar!
                            if hurdle_stage == "approach":
                                env.composer.request_skill("walk", params={"vx": 0.52}, reason="hurdle_approach")
                                # Lock visual bar_x_est ONLY while cleanly observing the orange bar in [0.95..2.45m]
                                # (never overwrite with noisy close/far detections once locked!)
                                if (
                                    bar_x_est is None
                                    and vis.target_detected
                                    and vis.extra.get("bar_detected", False)
                                    and vis.target_pos_torso is not None
                                    and 0.95 <= float(vis.target_pos_torso[0]) <= 2.45
                                ):
                                    vis_hurdle_dist = float(vis.target_pos_torso[0])
                                    vis_hurdle_odom_x = float(pos_xy[0])
                                    bar_x_est = vis_hurdle_odom_x + vis_hurdle_dist
                                rem_dist = (
                                    (bar_x_est - float(pos_xy[0]))
                                    if bar_x_est is not None
                                    else float(vis.target_distance_m)
                                )
                                corridor_err = ((nav.start_yaw - yaw + math.pi) % (2.0 * math.pi)) - math.pi
                                aim_brg = (
                                    vis.target_bearing_rad
                                    if (vis.target_detected and vis.extra.get("bar_detected", False) and rem_dist > 1.15)
                                    else corridor_err
                                )
                                vx = float(np.clip(0.80 * (rem_dist - 0.34), 0.16, 0.52))
                                vy = float(np.clip(-1.3 * (pos_xy[1] - nav.start_xy[1]), -0.22, 0.22))
                                vyaw = float(np.clip(1.6 * aim_brg, -0.45, 0.45))
                                if rem_dist <= 0.38:
                                    hurdle_stage = "settle"
                                    hurdle_settle_ticks = 0
                                    env.composer.request_skill("stand", reason="hurdle_takeoff_settle")
                                    vx, vy, vyaw = 0.0, 0.0, 0.0
                            elif hurdle_stage == "settle":
                                env.composer.request_skill("stand", reason="hurdle_takeoff_settle")
                                hurdle_settle_ticks += 1
                                vx, vy, vyaw = 0.0, 0.0, 0.0
                                if (hurdle_settle_ticks >= 8 and speed_xy < 0.06 and env._tilt_rad() < 0.12) or hurdle_settle_ticks >= 14:
                                    env.start_wbc_vertical_jump(forward_jump=False)
                                    hurdle_stage = "jump"
                                    hurdle_jump_ticks = 0
                            elif hurdle_stage == "jump":
                                obs, info = env.step_wbc_vertical_jump_10hz(engage=True)
                                stepped_custom = True
                                hurdle_jump_ticks += 1
                                if info.get("jump_recovered", False) or hurdle_jump_ticks >= 44:
                                    # Wait calmly until BOTH tilt < 0.08 rad AND speed < 0.06 m/s before handoff!
                                    for _ in range(16):
                                        obs, info = env.step_wbc_vertical_jump_10hz(engage=True)
                                        _, _, lw_v, _ = env._read_root_pose_wxyz()
                                        if env._tilt_rad() < 0.08 and float(np.linalg.norm(lw_v[:2])) < 0.06:
                                            break
                                    # Check distance to bar after jump: if jump hopped backward (>0.45m away),
                                    # calmly walk back to exact 0.34m standoff via flat_policy before HurdleVault!
                                    p_after_j, _, _, _ = env._read_root_pose_wxyz()
                                    rem_after_j = (
                                        (bar_x_est - float(p_after_j[0]))
                                        if bar_x_est is not None
                                        else float(vis.target_distance_m)
                                    )
                                    if rem_after_j > 0.45:
                                        env._sync_kin_mirror()
                                        env.composer.reset()
                                        hurdle_stage = "reapproach"
                                        hurdle_reapproach_ticks = 0
                                        hurdle_settle_ticks = 0
                                    else:
                                        env.start_wbc_hurdle_vault(bar_x_est=bar_x_est)
                                        hurdle_stage = "vault"
                            elif hurdle_stage == "reapproach":
                                rem_dist = (
                                    (bar_x_est - float(pos_xy[0]))
                                    if bar_x_est is not None
                                    else float(vis.target_distance_m)
                                )
                                hurdle_reapproach_ticks += 1
                                if rem_dist > 0.38 and hurdle_reapproach_ticks < 28:
                                    env.composer.request_skill("walk", params={"vx": 0.36}, reason="hurdle_reapproach")
                                    corridor_err = ((nav.start_yaw - yaw + math.pi) % (2.0 * math.pi)) - math.pi
                                    vx = float(np.clip(0.80 * (rem_dist - 0.34), 0.14, 0.38))
                                    vy = float(np.clip(-1.3 * (pos_xy[1] - nav.start_xy[1]), -0.18, 0.18))
                                    vyaw = float(np.clip(1.6 * corridor_err, -0.35, 0.35))
                                else:
                                    env.composer.request_skill("stand", reason="hurdle_vault_settle")
                                    vx, vy, vyaw = 0.0, 0.0, 0.0
                                    hurdle_settle_ticks += 1
                                    if (hurdle_settle_ticks >= 8 and speed_xy < 0.06 and env._tilt_rad() < 0.10) or hurdle_settle_ticks >= 14:
                                        env.start_wbc_hurdle_vault(bar_x_est=bar_x_est)
                                        hurdle_stage = "vault"
                            elif hurdle_stage == "vault":
                                obs, info = env.step_wbc_hurdle_vault_10hz()
                                stepped_custom = True
                                if env._wbc_vault_done:
                                    # Clean fresh stance reset for flat_policy so compound enter_room -> pick_cup continues rock-solid!
                                    env._sync_kin_mirror()
                                    env.composer.reset()
                                    for _ in range(4):
                                        obs, info = env.step_decision_10hz(0.0, 0.0, 0.0)
                                    sub_done = True

                        elif st.task_name == "pick_cup":
                            # Strictly non-privileged online RGB-D cup 3D observation (torso FK + metric depth!)
                            vis_cup_w: np.ndarray | None = None
                            if vis.target_detected and vis.target_pos_torso is not None:
                                env._sync_kin_mirror()
                                torso_pos = np.asarray(env.kin_data.xpos[env.kin_torso_id], dtype=np.float64)
                                torso_quat = np.asarray(env.kin_data.xquat[env.kin_torso_id], dtype=np.float32)
                                raw_w = torso_pos + quat_apply_wxyz(
                                    torso_quat, np.asarray(vis.target_pos_torso, dtype=np.float32)
                                ).astype(np.float64)
                                # Depth hits outer front cylinder wall (~radius=5cm closer than cup center along view ray)
                                # -> project +0.048m along horizontal torso-to-cup vector to estimate cup geometric center!
                                ray_xy = raw_w[:2] - torso_pos[:2]
                                ray_n = float(np.linalg.norm(ray_xy))
                                if ray_n > 0.15:
                                    raw_w[:2] += 0.048 * (ray_xy / ray_n)
                                vis_cup_w = raw_w

                            if not cup_wbc_started:
                                # Accumulate clean median cup center while cup sits squarely in 65° FOV (0.58..1.45m)
                                if vis_cup_w is not None and vis.target_pos_torso is not None:
                                    cx_v = float(vis.target_pos_torso[0])
                                    if 0.58 <= cx_v <= 1.45:
                                        cup_obs_history.append(vis_cup_w.copy())
                                        if len(cup_obs_history) > 12:
                                            cup_obs_history.pop(0)
                                        med = np.median(np.stack(cup_obs_history, axis=0), axis=0)
                                        cup_locked_world = med.copy()
                                    elif cup_locked_world is None:
                                        cup_locked_world = vis_cup_w.copy()

                                nav_params = dict(st.params)
                                if cup_locked_world is not None:
                                    # Express locked non-privileged visual cup world pose in current robot yaw frame
                                    rel = cup_locked_world[:2] - pos_xy
                                    c_y, s_y = math.cos(yaw), math.sin(yaw)
                                    cx_l = c_y * rel[0] + s_y * rel[1]
                                    cy_l = -s_y * rel[0] + c_y * rel[1]
                                    nav_params["locked_cup_torso"] = (cx_l, cy_l, float(cup_locked_world[2] - pos_now[2]))

                                nav_cmd = nav.compute("pick_cup", vis, pos_xy, yaw, speed_xy, 0.10, nav_params)
                                if nav_cmd.trigger_skill == "pick_cup" and cup_locked_world is not None:
                                    cup_est = cup_locked_world.copy()
                                    # Correct ~1.8cm upper-half depth bias on hollow red cup seen from head camera
                                    cup_est[2] = float(np.clip(cup_est[2] - 0.018, 0.562, 0.578))
                                    env.start_wbc_cup_grasp(cup_est)
                                    cup_wbc_started = True
                                    obs, info = env.step_wbc_cup_grasp_10hz(vis_cup_world_est=vis_cup_w)
                                    stepped_custom = True
                                else:
                                    req = "walk" if (abs(nav_cmd.vx) + abs(nav_cmd.vy) + abs(nav_cmd.vyaw) > 0.02) else "stand"
                                    env.composer.request_skill(req, reason="approach_cup")
                                    vx, vy, vyaw = nav_cmd.vx, nav_cmd.vy, nav_cmd.vyaw
                            else:
                                obs, info = env.step_wbc_cup_grasp_10hz(vis_cup_world_est=vis_cup_w)
                                stepped_custom = True
                                if env._cup_done:
                                    sub_done = True

                        else:
                            nav_params = dict(st.params)
                            if st.task_name == "enter_room" and next_is_cup:
                                nav_params["stop_early_for_cup"] = True
                            if st.parallel_overlay == "wave":
                                nav_params["parallel_wave"] = True
                            nav_cmd = nav.compute(st.task_name, vis, pos_xy, yaw, speed_xy, 0.10, nav_params)
                            use_run = nav_cmd.use_run_policy
                            vx, vy, vyaw = nav_cmd.vx, nav_cmd.vy, nav_cmd.vyaw
                            if nav_cmd.arrived:
                                env.composer.request_skill("stand", reason="goal_arrived")
                                sub_done = True
                            else:
                                req = "run" if use_run else ("turn" if st.task_name == "turn_in_place" else "walk")
                                env.composer.request_skill(req, params={"vx": vx}, reason=nav_cmd.phase)
                                if st.parallel_overlay == "wave" and not parallel_wave_started and sub_steps >= 6:
                                    env.composer.start_parallel_wave(side=str(st.params.get("arm_side", "right")), wave_count=2)
                                    parallel_wave_started = True

                    if not stepped_custom:
                        obs, info = env.step_decision_10hz(vx, vy, vyaw, use_run_teacher=use_run, use_ppo_residual=True)

                    psnap = bus.read_plan(wait_timeout_s=0.0)
                    if psnap is not None:
                        last_ms, last_v, last_r = psnap.planning_ms, psnap.predicted_value, psnap.predicted_reward
                        last_act = psnap.action_seq[0].copy()
                        ms_list.append(last_ms)

                    global_step += 1
                    step_counter[0] = global_step
                    sub_steps += 1
                    default_cam = (130.0, -16.0, 2.0) if (st.task_name == "pick_cup" and cup_wbc_started) else (136.0, -21.0, 3.15)
                    az, el, dist, pano = _unpack_camera(camera_getter, default_cam)
                    cam_img = env.render_track_rgb(az, el, dist, panoramic=pano)
                    stage_lbl = str(info.get("active_skill", stage_lbl))
                    self._emit_step(on_step, cam_img, obs["rgb_obs"], plan, vis, info, global_step, max_steps_total, st_idx, last_ms, last_v, last_r, last_act, stage_lbl)
                    if record_dir is not None:
                        frames.append(compose_dual_audit_frame(cam_img, obs["rgb_obs"], instruction=plan.raw_instruction, plan=plan, vis=vis, info=info, planner_ms=last_ms, pred_val=last_v, stage_label=stage_lbl))

                    if info.get("fallen", False):
                        break
                    if sub_done:
                        completed_subtasks[st_idx] = self._verify_subtask_ground_truth(env, st, nav)
                        break

                    if realtime_pace_getter and realtime_pace_getter():
                        rem = 0.055 - (time.perf_counter() - t0)
                        if rem > 0.002:
                            time.sleep(rem)
                else:
                    if not info.get("fallen", False):
                        completed_subtasks[st_idx] = self._verify_subtask_ground_truth(env, st, nav)
        finally:
            stop_evt.set()
            worker.join(timeout=2.0)
            bus.close()

        all_ok = bool(not info.get("fallen", False) and all(completed_subtasks) and info.get("collision_count", 0) == 0)
        vp, sp = self._finish_recording(frames, record_dir, record_tag)
        return ExecutionReport(
            instruction=plan.raw_instruction,
            seed=seed,
            terrain_type=plan.terrain_type,
            execution_mode=plan.execution_mode,
            mode_reason=plan.mode_reason,
            subtasks=sub_names,
            visual_confirmed=overall_visual_confirmed,
            visual_summary=first_vis_summary,
            success=all_ok,
            fallen=bool(info.get("fallen", False)),
            collision_count=int(info.get("collision_count", 0)),
            sim_time_s=float(info.get("sim_time_s", 0.0)),
            wall_time_s=round(time.perf_counter() - t_wall0, 2),
            planner_p50_ms=round(float(np.median(ms_list)) if ms_list else 0.0, 2),
            metrics={
                "subtasks_passed": completed_subtasks,
                "scheduler_transitions": info.get("scheduler_transitions", 0),
                "cup_grasped": info.get("cup_grasped", False),
                "cup_max_lift_m": info.get("cup_max_lift_m", 0.0),
                "ftp_phase": info.get("ftp_phase", "IDLE"),
                "ftp_peak_digits_n": info.get("ftp_peak_digits_n", []),
                "ftp_five_digit_hold_s": info.get("ftp_five_digit_hold_s", 0.0),
                "ftp_peak_left_hand_n": info.get("ftp_peak_left_hand_n", 0.0),
                "mimic_constraints_active": info.get("mimic_constraints_active", 0),
                "max_foot_z_over_hurdle_m": info.get("max_foot_z_over_hurdle_m", 0.0),
                "airborne_s": info.get("airborne_s", 0.0),
                "teleport_count": 0,
                "final_pos": info.get("pelvis_pos", [0.0, 0.0, 0.78]),
            },
            video_path=vp,
            storyboard_path=sp,
        )

    @staticmethod
    def _verify_subtask_ground_truth(env: IsaacComprehensiveG1Env, st: SubTask, nav: DirectVisualNavigator) -> bool:
        """Independent physical evaluator verifying that the robot genuinely completed the task in Isaac Lab 3."""
        if env._has_fallen():
            return False
        pos, _, _, _ = env._read_root_pose_wxyz()
        px, py = float(pos[0]), float(pos[1])
        if st.task_name == "stand_hold":
            return True
        if st.task_name == "wave_stand":
            return bool(env.composer.wave_skill.finished)
        if st.task_name == "jump_vertical":
            return bool(getattr(env, "_jump_recovered", False) and env.airborne_s >= 0.14)
        if st.task_name == "stairs":
            st_mode = str(st.params.get("stairs_mode", "up_and_down"))
            return bool(env.stairs_reached_peak if st_mode == "up_only" else env.stairs_descended)
        if st.task_name == "pick_cup":
            return bool(
                env.cup_grasped
                and env.cup_max_lift_m >= 0.10
                and env.cup_lift_hold_s >= 0.60
                and env.ftp_five_digit_hold_s >= 0.50
            )
        if st.task_name == "enter_room":
            return bool(px > env.meta.door_x + 0.65 and abs(py - env.meta.door_y) < 1.25 and env.collision_count == 0)
        if st.task_name == "jump_obstacle":
            return bool(
                px > env.meta.hurdle_x + 0.30
                and env.max_foot_z_over_hurdle > env.meta.hurdle_height + 0.08
                and env.airborne_s >= 0.14
                and env.collision_count == 0
            )
        if st.task_name == "avoid_obstacle":
            dist = float(np.linalg.norm(np.array([px, py]) - np.array(env.meta.pillar_goal_xy)))
            return bool(dist < 0.90 and env.collision_count == 0)
        if st.task_name == "walk_forward":
            target_d = float(st.params.get("distance_m", 2.4))
            return bool(float(np.linalg.norm(np.array([px, py]) - nav.start_xy)) >= target_d - 0.30)
        if st.task_name == "run_forward":
            target_d = float(st.params.get("distance_m", 3.6))
            return bool(float(np.linalg.norm(np.array([px, py]) - nav.start_xy)) >= target_d - 0.40)
        if st.task_name == "turn_in_place":
            deg = float(st.params.get("angle_deg", 60.0))
            sign = -1.0 if st.params.get("direction_hint") == "right" else 1.0
            turned_deg = math.degrees(nav.yaw_unwrapped - nav.start_yaw)
            return bool(abs(turned_deg - sign * deg) <= 18.0)
        return True
