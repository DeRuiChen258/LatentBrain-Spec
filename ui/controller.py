"""Live thread-safe Isaac Lab 3 + Dual-Mode Autonomous Brain controller for the visual Web UI.

Architecture:
  - SimWorkerThread (single dedicated Isaac Lab 3 / Warp / CUDA thread):
      Owns ONE persistent `IsaacComprehensiveG1Env` (53-DoF G1 + Inspire FTP 5-Finger Hands
      in the comprehensive all-element USD world), booted ONCE (~3s) with instant <5 ms zone
      resets and live panoramic/follow 3rd-person + 1st-person RGB-D rendering!
      Runs `DualModeAutonomousExecutor`:
        1) Instruction Layer clarifies Terrain + Intent/Goals + Case 1 vs Case 2 mode
        2) Visual Perception Confirmation Gate (`VisualGrounder` on live ego RGB-D)
        3) Mode 1: Direct call to verified Action_research controllers
           Mode 2: Complex terrain / compound skill composition on Low_Level_balance + WBC
           (+ Async Small-Scale World Model Brain GPU bf16 CEM/MPPI via SharedMemoryBrainBus)
  - Double-buffered JPEG streams:
      * Center main viewport : Third-person Isaac Lab 3 orbit/panoramic RGB camera
      * Side small viewport  : First-person egocentric 128x128 RGB head camera
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from language.parser import CASE_1_DIRECT_SKILL
from runtime.dual_mode_executor import DualModeAutonomousExecutor, _default_zone_for_task


def _encode_jpeg(rgb_hwc: np.ndarray, quality: int = 92) -> bytes:
    bgr = cv2.cvtColor(rgb_hwc, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else b""


def _sharpen_display(rgb_hwc: np.ndarray, amount: float = 0.45) -> np.ndarray:
    """Gentle display-only unsharp mask to crisp up upscaled ego frames without touching sensor tensors."""
    blur = cv2.GaussianBlur(rgb_hwc, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(rgb_hwc, 1.0 + amount, blur, -amount, 0)


def _upscale_ego_for_display(ego_chw: np.ndarray, show_grid: bool = True) -> np.ndarray:
    hwc = np.transpose(ego_chw, (1, 2, 0))
    vis = cv2.resize(hwc, (384, 384), interpolation=cv2.INTER_CUBIC)
    vis = _sharpen_display(vis, amount=0.45)
    if show_grid:
        c_line = (90, 210, 255)
        cv2.line(vis, (128, 0), (128, 384), c_line, 1, cv2.LINE_AA)
        cv2.line(vis, (256, 0), (256, 384), c_line, 1, cv2.LINE_AA)
        cv2.line(vis, (0, 192), (384, 192), (255, 190, 80), 1, cv2.LINE_AA)
        cv2.putText(vis, "L", (56, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, c_line, 2, cv2.LINE_AA)
        cv2.putText(vis, "C", (184, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, c_line, 2, cv2.LINE_AA)
        cv2.putText(vis, "R", (312, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, c_line, 2, cv2.LINE_AA)
        cv2.putText(vis, "NEAR", (12, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 190, 80), 1, cv2.LINE_AA)
    return vis


ZONE_ALIAS = {
    "plaza": "plaza",
    "wave_stand": "plaza",
    "stand_hold": "plaza",
    "jump_vertical": "plaza",
    "hurdle_corridor": "hurdle_corridor",
    "jump_obstacle": "hurdle_corridor",
    "room_entry": "room_entry",
    "enter_room": "room_entry",
    "cup_table": "cup_table",
    "pick_cup": "cup_table",
    "pillar_slalom": "pillar_slalom",
    "avoid_obstacle": "pillar_slalom",
    "stairs": "stairs",
    "complex_rough": "complex_rough",
    "complex_terrain": "complex_rough",
}


class LiveBrainUIController:
    """Owns the persistent Isaac Lab 3 + Dual-Mode World Model Brain runtime and serves live streams."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "cuda",
        planner_method: str = "cem",
        num_samples: int = 256,
        horizon: int = 10,
        num_iterations: int = 3,
        track_size: tuple[int, int] = (720, 1280),
        record_root: Path | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.track_size = track_size
        self.record_root = record_root or Path("results/runs/ui_sessions")

        self.executor = DualModeAutonomousExecutor(
            checkpoint_path=self.checkpoint_path,
            device=device,
            planner_method=planner_method,
            num_samples=num_samples,
            horizon=horizon,
            num_iterations=num_iterations,
            track_size=track_size,
        )
        self.parser = self.executor.parser
        self.model = self.executor.model
        self.device = self.executor.device

        self._frame_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._track_jpeg: bytes = b""
        self._ego_jpeg: bytes = b""
        self._frame_seq: int = 0
        self._frame_cond = threading.Condition(self._frame_lock)

        self._cam_azimuth = 132.0
        self._cam_elevation = -18.0
        self._cam_distance = 3.15
        self._cam_panoramic = False
        self._show_ego_grid = True
        self._realtime_pace = True

        self._cmd_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._cancel_event = threading.Event()
        self._shutdown_event = threading.Event()

        self._logs: deque[dict[str, str]] = deque(maxlen=50)
        self._telemetry: dict[str, Any] = {
            "status": "BOOTING_ISAAC_LAB",
            "backend": "Isaac Lab 3 (Newton) · 53-DoF G1 Inspire FTP 五指灵巧手",
            "instruction": "",
            "terrain_type": "comprehensive",
            "terrain_zh": "全要素综合场景",
            "execution_mode": CASE_1_DIRECT_SKILL,
            "mode_zh": "模式 1：视觉确认后直接调用既有动作",
            "mode_reason": "Isaac Lab 3 全要素场景启动中（含广场/障碍栏/房间/水杯/柱阵/楼梯/复杂地形）...",
            "visual_confirmed": False,
            "visual_reason": "就绪，待指令触发第一视角确认",
            "perceived_terrain": "flat",
            "active_task": "plaza",
            "active_skill": "stand",
            "subtasks": [],
            "active_subtask_idx": -1,
            "sim_time_s": 0.0,
            "step": 0,
            "max_steps": 0,
            "planner_ms": 0.0,
            "planner_hz": 0.0,
            "predicted_value": 0.0,
            "predicted_reward": 0.0,
            "total_reward": 0.0,
            "action": [0.0] * 8,
            "pelvis_pos": [0.0, 0.0, 0.78],
            "tilt_rad": 0.0,
            "collisions": 0,
            "fallen": False,
            "gate_status": "READY",
            "scheduler_transitions": 0,
            "cup_lift_m": 0.0,
            "max_pelvis_z_m": 0.0,
            "jump_foot_z_m": 0.0,
            "last_video": None,
            "param_summary": self.model.parameter_summary(),
            "language_backend": self.executor.lang_encoder.backend,
            "device": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            "show_ego_grid": True,
            "realtime_pace": True,
            "panoramic": False,
            "logs": [],
        }

        self._push_log(
            "正在启动 Isaac Lab 3 (Newton/MJWarp) 全要素综合场景 + 53-DoF G1 Inspire FTP 五指灵巧手..."
        )
        self._sim_thread = threading.Thread(target=self._sim_loop, name="ui_isaac_lab_thread", daemon=True)
        self._sim_thread.start()

    def _push_log(self, msg: str, level: str = "info") -> None:
        entry = {"ts": time.strftime("%H:%M:%S"), "level": level, "msg": msg}
        with self._state_lock:
            self._logs.append(entry)
            self._telemetry["logs"] = list(self._logs)

    def _update_frames(self, track_rgb: np.ndarray, ego_chw: np.ndarray) -> None:
        with self._state_lock:
            grid = self._show_ego_grid
        ego_vis = _upscale_ego_for_display(ego_chw, show_grid=grid)
        t_jpg = _encode_jpeg(track_rgb, quality=92)
        e_jpg = _encode_jpeg(ego_vis, quality=94)
        with self._frame_cond:
            self._track_jpeg = t_jpg
            self._ego_jpeg = e_jpg
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def get_latest_frame(self, stream: str, last_seq: int = -1, timeout_s: float = 0.5) -> tuple[bytes, int]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout_s)
            buf = self._track_jpeg if stream == "track" else self._ego_jpeg
            return buf, self._frame_seq

    def get_telemetry(self) -> dict[str, Any]:
        with self._state_lock:
            return dict(self._telemetry)

    def submit_instruction(
        self,
        instruction: str,
        seed: int = 2026,
        record: bool = False,
        method: str = "cem",
    ) -> dict[str, Any]:
        text = instruction.strip()
        if not text:
            return {"accepted": False, "error": "指令不能为空"}
        plan = self.parser.parse(text)
        self._cancel_event.set()
        while not self._cmd_queue.empty():
            try:
                self._cmd_queue.get_nowait()
            except queue.Empty:
                break
        self._cmd_queue.put(
            {
                "type": "execute",
                "instruction": text,
                "plan": plan,
                "seed": int(seed),
                "record": bool(record),
                "method": method if method in ("cem", "mppi") else "cem",
            }
        )
        self._push_log(
            f"指令解析：「{text}」 → 地形={plan.terrain_zh} | {plan.mode_zh} | 序列={[s.task_name for s in plan.subtasks]}",
            level="cmd",
        )
        return {"accepted": True, "plan": plan.summary()}

    def emergency_stop(self) -> dict[str, Any]:
        self._cancel_event.set()
        while not self._cmd_queue.empty():
            try:
                self._cmd_queue.get_nowait()
            except queue.Empty:
                break
        self._cmd_queue.put({"type": "estop"})
        self._push_log("触发急停（E-STOP）：立即中断当前任务并切回安全站立状态。", level="warn")
        return {"ok": True}

    def reset_scene(self, task_name: str = "plaza", seed: int = 2026) -> dict[str, Any]:
        self._cancel_event.set()
        zone = ZONE_ALIAS.get(task_name, _default_zone_for_task(task_name))
        self._cmd_queue.put({"type": "preview", "zone": zone, "task_name": task_name, "seed": int(seed)})
        self._push_log(f"已瞬时切换至综合场景区域：{zone} (Isaac Lab 3, <5 ms)。", level="info")
        return {"ok": True, "zone": zone}

    def update_camera(
        self,
        d_azimuth: float = 0.0,
        d_elevation: float = 0.0,
        d_distance: float = 0.0,
        reset: bool = False,
        show_ego_grid: bool | None = None,
        realtime_pace: bool | None = None,
        panoramic: bool | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            if reset:
                self._cam_azimuth = 132.0
                self._cam_elevation = -18.0
                self._cam_distance = 3.15
                self._cam_panoramic = False
            else:
                self._cam_azimuth = (self._cam_azimuth + float(d_azimuth)) % 360.0
                self._cam_elevation = float(np.clip(self._cam_elevation + float(d_elevation), -65.0, 5.0))
                self._cam_distance = float(np.clip(self._cam_distance + float(d_distance), 1.4, 14.0))
            if show_ego_grid is not None:
                self._show_ego_grid = bool(show_ego_grid)
                self._telemetry["show_ego_grid"] = self._show_ego_grid
            if realtime_pace is not None:
                self._realtime_pace = bool(realtime_pace)
                self._telemetry["realtime_pace"] = self._realtime_pace
            if panoramic is not None:
                self._cam_panoramic = bool(panoramic)
            self._telemetry["panoramic"] = self._cam_panoramic
            return {
                "azimuth": round(self._cam_azimuth, 1),
                "elevation": round(self._cam_elevation, 1),
                "distance": round(self._cam_distance, 2),
                "show_ego_grid": self._show_ego_grid,
                "realtime_pace": self._realtime_pace,
                "panoramic": self._cam_panoramic,
            }

    def shutdown(self) -> None:
        self._cancel_event.set()
        self._shutdown_event.set()
        self._sim_thread.join(timeout=3.0)

    def _get_camera_params(self) -> tuple[float, float, float, bool]:
        with self._state_lock:
            return self._cam_azimuth, self._cam_elevation, self._cam_distance, self._cam_panoramic

    def _get_realtime_pace(self) -> bool:
        with self._state_lock:
            return self._realtime_pace

    def _render_idle(self, env: Any, ego_chw: np.ndarray) -> None:
        az, el, dist, pano = self._get_camera_params()
        track_rgb = env.render_track_rgb(az, el, dist, panoramic=pano)
        self._update_frames(track_rgb, ego_chw)

    def _sim_loop(self) -> None:
        # Boot persistent Isaac Lab 3 comprehensive world ONCE on this dedicated CUDA/Warp thread!
        env = self.executor.ensure_env()
        current_zone = "plaza"
        obs, info = env.reset_to_zone(current_zone, randomize_pose=False)
        self._render_idle(env, obs["rgb_obs"])
        with self._state_lock:
            self._telemetry["status"] = "IDLE"
            self._telemetry["mode_reason"] = "Isaac Lab 3 全要素综合场景已就绪（53-DoF G1 Inspire FTP 五指灵巧手）"
        self._push_log(
            "Isaac Lab 3 (Newton) + 53-DoF G1 Inspire FTP 五指灵巧手 + 全要素综合场景就绪！可切换「全景视角」总览全图或输入自然语言指令。",
            level="ok",
        )

        try:
            while not self._shutdown_event.is_set():
                try:
                    cmd = self._cmd_queue.get(timeout=0.05)
                except queue.Empty:
                    obs, info = env.step_decision_10hz(0.0, 0.0, 0.0)
                    if info.get("fallen", False):
                        self._push_log("IDLE 期间检测到失稳，已在当前区域安全复位站立。", level="warn")
                        obs, info = env.reset_to_zone(current_zone, randomize_pose=False)
                    self._render_idle(env, obs["rgb_obs"])
                    with self._state_lock:
                        self._telemetry["pelvis_pos"] = [round(float(x), 3) for x in info.get("pelvis_pos", [0, 0, 0.78])]
                        self._telemetry["tilt_rad"] = round(float(info.get("tilt_rad", 0.0)), 3)
                    continue

                ctype = cmd["type"]
                if ctype == "estop":
                    self._cancel_event.clear()
                    obs, info = env.reset_to_zone(current_zone, randomize_pose=False)
                    self._render_idle(env, obs["rgb_obs"])
                    with self._state_lock:
                        self._telemetry["status"] = "STOPPED"
                        self._telemetry["gate_status"] = "E_STOP_HOLD"
                        self._telemetry["action"] = [0.0] * 8
                    continue

                if ctype == "preview":
                    self._cancel_event.clear()
                    current_zone = str(cmd["zone"])
                    obs, info = env.reset_to_zone(current_zone, seed=int(cmd["seed"]), randomize_pose=False)
                    self._render_idle(env, obs["rgb_obs"])
                    with self._state_lock:
                        self._telemetry["status"] = "IDLE"
                        self._telemetry["active_task"] = current_zone
                        self._telemetry["gate_status"] = "READY"
                        self._telemetry["sim_time_s"] = 0.0
                    continue

                if ctype == "execute":
                    self._cancel_event.clear()
                    plan = cmd["plan"]
                    self.executor.planner.method = cmd["method"]
                    subtask_views = [
                        {
                            "index": s.index,
                            "task_name": s.task_name + (f"+{s.parallel_overlay}" if s.parallel_overlay else ""),
                            "clause": s.clause,
                            "confidence": round(s.confidence, 3),
                            "state": "pending",
                        }
                        for s in plan.subtasks
                    ]
                    with self._state_lock:
                        self._telemetry.update(
                            status="RUNNING",
                            instruction=cmd["instruction"],
                            terrain_type=plan.terrain_type,
                            terrain_zh=plan.terrain_zh,
                            execution_mode=plan.execution_mode,
                            mode_zh=plan.mode_zh,
                            mode_reason=plan.mode_reason,
                            visual_confirmed=False,
                            visual_reason="正在执行第一视角视觉确认...",
                            subtasks=subtask_views,
                            active_subtask_idx=0,
                            last_video=None,
                        )

                    visual_logged = [False]

                    def on_step_cb(ev: dict[str, Any]) -> None:
                        self._update_frames(ev["track_rgb"], ev["ego_rgb"])
                        vis = ev["vis"]
                        inf = ev["info"]
                        st_idx = int(ev["subtask_idx"])
                        if vis.visual_confirmed and not visual_logged[0]:
                            visual_logged[0] = True
                            self._push_log(f"视觉确认通过：{vis.reason}", level="ok")
                        for i, sv in enumerate(subtask_views):
                            sv["state"] = "done" if i < st_idx else ("running" if i == st_idx else "pending")
                        p_ms = float(ev["planner_ms"])
                        with self._state_lock:
                            self._telemetry.update(
                                active_task=plan.subtasks[min(st_idx, len(plan.subtasks) - 1)].task_name,
                                active_skill=ev["stage_label"],
                                active_subtask_idx=st_idx,
                                subtasks=[dict(x) for x in subtask_views],
                                visual_confirmed=bool(vis.visual_confirmed),
                                visual_reason=vis.reason,
                                perceived_terrain=vis.perceived_terrain,
                                gate_status="VISUAL_OK" if vis.visual_confirmed else "VISUAL_SCAN",
                                sim_time_s=round(float(inf.get("sim_time_s", 0.0)), 2),
                                step=int(ev["step"]),
                                max_steps=int(ev["max_steps"]),
                                planner_ms=round(p_ms, 1),
                                planner_hz=round(1000.0 / max(1.0, p_ms), 1) if p_ms > 0 else 0.0,
                                predicted_value=round(float(ev["pred_val"]), 2),
                                predicted_reward=round(float(ev["pred_rew"]), 3),
                                action=[round(float(x), 3) for x in ev["wm_action"]],
                                pelvis_pos=[round(float(x), 3) for x in inf.get("pelvis_pos", [0, 0, 0.78])],
                                tilt_rad=round(float(inf.get("tilt_rad", 0.0)), 3),
                                collisions=int(inf.get("collision_count", 0)),
                                fallen=bool(inf.get("fallen", False)),
                                scheduler_transitions=int(inf.get("scheduler_transitions", 0)),
                                cup_lift_m=round(float(inf.get("cup_max_lift_m", 0.0)), 3),
                                max_pelvis_z_m=round(float(inf.get("max_pelvis_z_m", 0.0)), 3),
                                jump_foot_z_m=round(float(inf.get("max_foot_z_over_hurdle_m", 0.0)), 3),
                            )

                    rec_dir = (self.record_root / f"session_{time.strftime('%Y%m%d_%H%M%S')}") if cmd["record"] else None
                    report = self.executor.execute_instruction(
                        cmd["instruction"],
                        seed=cmd["seed"],
                        reset_to_spawn=False,
                        record_dir=rec_dir,
                        record_tag=f"{plan.terrain_type}_seed{cmd['seed']}",
                        cancel_event=self._cancel_event,
                        on_step=on_step_cb,
                        camera_getter=self._get_camera_params,
                        realtime_pace_getter=self._get_realtime_pace,
                    )

                    final_status = "STOPPED" if self._cancel_event.is_set() else ("SUCCESS" if report.success else "FINISHED_PARTIAL")
                    for sv in subtask_views:
                        sv["state"] = "done" if report.success else ("failed" if sv["state"] != "done" else "done")
                    with self._state_lock:
                        self._telemetry["status"] = final_status
                        self._telemetry["subtasks"] = [dict(x) for x in subtask_views]
                        if report.video_path:
                            self._telemetry["last_video"] = report.video_path
                    self._push_log(
                        f"任务结束：{final_status} | Isaac Lab 3 | 模式={report.execution_mode} | 地形={report.terrain_type} | "
                        f"t={report.sim_time_s:.1f}s | fallen={report.fallen} | coll={report.collision_count}",
                        level="ok" if report.success else "warn",
                    )
                    # Smoothly stand up in-place (ZERO teleport!) before returning to IDLE loop
                    if not env._has_fallen():
                        env.transition_to_safe_stand()
                    else:
                        self._push_log("检测到任务后失稳跌倒，已在当前区域安全复位站立。", level="warn")
                        env.reset_to_zone(env.active_zone, randomize_pose=False)
                    current_zone = env.active_zone
                    obs = env.get_observation()
                    self._render_idle(env, obs["rgb_obs"])
        finally:
            self.executor.close()
