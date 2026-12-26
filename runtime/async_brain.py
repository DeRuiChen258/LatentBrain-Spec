"""Stage 4 Asynchronous Dual-Thread World-Model Closed-Loop Runtime.

Architecture (strictly matching Prompt Section III Stage 4 & ARCHITECTURE.md):
  - Planner Thread (5~10 Hz async):
      Reads (rgb_obs, proprio_obs, goal_emb) from POSIX SharedMemory -> Frozen DINOv2-small
      -> MultimodalEncoder -> GPU-parallel bf16 CEM/MPPI LatentMPCPlanner -> writes optimal
      action sequence & latent value estimates into POSIX SharedMemory.
  - Control Thread (50 Hz control / 200 Hz physics):
      Never blocks on GPU planning; validates plans through CommandSafetyGate (single owner,
      TTL watchdog, tilt/fall latch); executes real MuJoCo physics via Action_research
      ONNX/WBC bridges; records independent metrics & dual-view HUD video (ego + track).

Strictly privilege-isolated: the World Model Planner receives ONLY egocentric RGB (128x128),
72-D proprioception, and the natural-language goal embedding — never scene layout truth!
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from control.action_bridge import ActionResearchBridge
from control.visual_bridge import CommandSafetyGate, VisualSystemBridge
from envs.g1_stairs_bridge import G1StairsWorldEnv
from envs.g1_world_env import ACTION_DIM, G1WorldEnv
from eval import load_world_model_checkpoint
from language.encoder import LanguageEncoder
from language.parser import NaturalLanguageParser, SubTask, TaskPlan
from planners.latent_planner import LatentMPCPlanner
from runtime.shared_bus import SharedMemoryBrainBus


def _compose_dual_hud_frame(
    track_rgb: np.ndarray,
    ego_chw: np.ndarray,
    instruction: str,
    task_name: str,
    sim_time_s: float,
    action: np.ndarray,
    plan_ms: float,
    pred_val: float,
    gate_status: str,
    success: bool,
) -> np.ndarray:
    """Render side-by-side dual-view evidence frame (3rd-person track + 1st-person ego + HUD)."""
    H, W, _ = track_rgb.shape
    canvas = track_rgb.copy()

    # Inset egocentric 128x128 RGB in top-right corner with border
    ego_hwc = np.transpose(ego_chw, (1, 2, 0))
    inset = cv2.resize(ego_hwc, (176, 176), interpolation=cv2.INTER_NEAREST)
    x0, y0 = W - 188, 12
    cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + 178, y0 + 178), (240, 240, 240), 2)
    canvas[y0 : y0 + 176, x0 : x0 + 176] = inset
    cv2.putText(canvas, "Ego RGB (128x128)", (x0 + 6, y0 + 168), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Bottom translucent telemetry strip
    strip_h = 84
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, H - strip_h), (W, H), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, canvas)

    status_tag = "SUCCESS" if success else gate_status.upper()
    color = (60, 230, 110) if success else (240, 210, 80)
    line1 = f"Task: {task_name} | t={sim_time_s:.2f}s | WM-CEM: {plan_ms:.1f}ms | V_hat={pred_val:+.2f} | {status_tag}"
    line2 = (
        f"Action: vx={action[0]:+.2f} vy={action[1]:+.2f} vyaw={action[2]:+.2f} "
        f"| jump={action[4]:+.2f} stair={action[5]:+.2f} grasp={action[6]:+.2f} wave={action[7]:+.2f}"
    )
    cv2.putText(canvas, line1, (12, H - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (12, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 232, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Small-Scale Latent World Model Brain (DINOv2 + Mamba-2 + GPU bf16 CEM)", (12, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 185, 220), 1, cv2.LINE_AA)
    return canvas


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 20) -> None:
    if not frames:
        return
    h, w, _ = frames[0].shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    proc.wait(timeout=60)


class AsyncWorldModelBrainRuntime:
    """Natural-language autonomous World Model Brain runtime executing real G1 tasks."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "cuda",
        planner_method: str = "cem",
        planner_hz: float = 10.0,
        num_samples: int = 384,
        horizon: int = 10,
        num_iterations: int = 4,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.planner_hz = float(planner_hz)

        self.model, self.stats, self.cfg, self.meta = load_world_model_checkpoint(
            checkpoint_path, device=self.device, attach_vision=True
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
        self.action_bridge = ActionResearchBridge()
        self.visual_bridge = VisualSystemBridge()

        # Warm up GPU vision + Mamba-2 + CEM graph once so first control tick is fast
        self._warmup_gpu()

    @torch.no_grad()
    def _warmup_gpu(self) -> None:
        dummy_rgb = torch.zeros((1, 3, self.model.image_size, self.model.image_size), dtype=torch.uint8, device=self.device)
        dummy_s = torch.zeros((1, self.model.proprio_dim), dtype=torch.float32, device=self.device)
        dummy_g = torch.zeros((1, self.model.goal_raw_dim), dtype=torch.float32, device=self.device)
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            z0 = self.model.encode_raw(dummy_rgb, dummy_s)
        self.planner.plan(z0, dummy_g, warm_start=False)
        self.planner.reset()

    def execute_subtask(
        self,
        subtask: SubTask,
        seed: int = 2026,
        record_dir: Path | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Execute a single grounded SubTask via the Asynchronous Dual-Thread SHM loop."""
        task_name = subtask.task_name
        record = record_dir is not None

        if task_name == "stairs":
            env: Any = G1StairsWorldEnv(
                seed=seed,
                stair_levels=(1, 2, 3, 4, 4, 3, 2, 1),
                render_track=record,
            )
            step_limit = max_steps or 220
        else:
            env = G1WorldEnv(
                task_name=task_name,
                seed=seed,
                bridge=self.action_bridge,
                render_track=record,
            )
            step_limit = max_steps or {
                "enter_room": 110,
                "jump_obstacle": 95,
                "pick_cup": 120,
                "avoid_obstacle": 165,
                "wave_stand": 50,
            }.get(task_name, 120)

        obs, info = env.reset()
        self.planner.reset()

        bus = SharedMemoryBrainBus(
            image_size=self.model.image_size,
            proprio_dim=self.model.proprio_dim,
            goal_dim=self.model.goal_raw_dim,
            horizon=self.planner.horizon,
            action_dim=ACTION_DIM,
        )
        gate = CommandSafetyGate(owner="world_model_brain", ttl_s=0.60)
        gate.arm(now_s=time.monotonic())

        stop_evt = threading.Event()
        planner_stats = {"plans_computed": 0, "latencies_ms": [], "errors": []}
        goal_emb = subtask.embedding.astype(np.float32)
        speed_scale = float(subtask.params.get("speed_scale", 1.0))

        # --- Asynchronous World Model Planning Thread (5~10 Hz sim-paced / zero blind lag) ---
        def planner_worker() -> None:
            last_obs_seq = -1
            use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            while not stop_evt.is_set():
                snap = bus.read_observation(timeout_s=0.05)
                if snap is None or snap.sequence == last_obs_seq:
                    continue
                last_obs_seq = snap.sequence
                try:
                    rgb_t = torch.from_numpy(snap.rgb_obs).unsqueeze(0).to(self.device, non_blocking=True)
                    prop_t = (torch.from_numpy(snap.proprio_obs).to(self.device) - self.p_mean) / self.p_std
                    prop_t = prop_t.unsqueeze(0)
                    goal_t = torch.from_numpy(snap.goal_emb).unsqueeze(0).to(self.device)

                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        z_t = self.model.encode_raw(rgb_t, prop_t)
                    plan_res = self.planner.plan(z_t, goal_t, warm_start=True)

                    bus.publish_plan(
                        action_seq=plan_res.plan_seq,
                        predicted_return=plan_res.predicted_return,
                        predicted_reward=plan_res.predicted_step_reward,
                        predicted_value=plan_res.predicted_value,
                        planning_ms=plan_res.planning_ms,
                    )
                    planner_stats["plans_computed"] += 1
                    planner_stats["latencies_ms"].append(plan_res.planning_ms)
                except Exception as exc:
                    planner_stats["errors"].append(f"{type(exc).__name__}: {exc}")

        worker = threading.Thread(target=planner_worker, name="wm_planner_thread", daemon=True)
        worker.start()

        # --- High-Frequency Control / Execution Loop ---
        frames: list[np.ndarray] = []
        total_reward = 0.0
        success = False
        stale_ticks = 0
        last_plan_ms = 0.0
        last_pred_val = 0.0
        last_gate_status = "ok"
        last_seen_plan_seq = 0
        t_ep0 = time.perf_counter()

        try:
            for step in range(step_limit):
                bus.publish_observation(obs["rgb_obs"], obs["proprio_obs"], goal_emb, subtask.task_id)
                # Wait boundedly (<=80ms) for fresh async plan so fast headless sim stays aligned
                # with 10Hz simulated decision cadence while never deadlocking if GPU stalls.
                deadline = time.perf_counter() + 0.08
                plan_snap = bus.read_plan(wait_timeout_s=0.0)
                while (plan_snap is None or plan_snap.sequence <= last_seen_plan_seq) and time.perf_counter() < deadline:
                    time.sleep(0.002)
                    plan_snap = bus.read_plan(wait_timeout_s=0.0)
                if plan_snap is not None:
                    last_seen_plan_seq = plan_snap.sequence

                now_mono = time.monotonic()
                if plan_snap is not None:
                    raw_action = plan_snap.action_seq[0].copy()
                    # Apply user's natural-language speed modifier cleanly inside safe bounds
                    raw_action[0] = float(np.clip(raw_action[0] * speed_scale, -1.0, 1.0))
                    safe_action, is_fresh, last_gate_status = gate.accept(
                        owner="world_model_brain",
                        sequence=plan_snap.sequence,
                        timestamp_s=plan_snap.timestamp_s,
                        now_s=now_mono,
                        action=raw_action,
                    )
                    if not is_fresh:
                        stale_ticks += 1
                    last_plan_ms = plan_snap.planning_ms
                    last_pred_val = plan_snap.predicted_value
                else:
                    safe_action = np.zeros(ACTION_DIM, dtype=np.float32)
                    stale_ticks += 1
                    last_gate_status = "waiting_plan"

                # Step real MuJoCo 200Hz physics (50Hz low-level ONNX/WBC control)
                obs, reward, done, info = env.step(safe_action)
                total_reward += reward
                success = bool(info.get("success", False))

                if record:
                    tr = env.render_track_rgb()
                    if tr is not None:
                        frames.append(
                            _compose_dual_hud_frame(
                                tr,
                                obs["rgb_obs"],
                                subtask.clause,
                                task_name,
                                float(info.get("sim_time_s", 0.0)),
                                safe_action,
                                last_plan_ms,
                                last_pred_val,
                                last_gate_status,
                                success,
                            )
                        )

                if done:
                    break
        finally:
            stop_evt.set()
            worker.join(timeout=2.0)
            bus.close()
            env.close()

        wall_s = time.perf_counter() - t_ep0
        lats = np.asarray(planner_stats["latencies_ms"], dtype=np.float64)
        video_path = None
        if record and frames and record_dir is not None:
            video_path = record_dir / f"{subtask.index:02d}_{task_name}_seed{seed}.mp4"
            _write_mp4(frames, video_path, fps=15)

        return {
            "subtask_index": subtask.index,
            "task_name": task_name,
            "clause": subtask.clause,
            "seed": seed,
            "success": success,
            "fallen": bool(info.get("fallen", False)),
            "collision_count": int(info.get("collision_count", 0)),
            "steps": step + 1,
            "sim_time_s": float(info.get("sim_time_s", 0.0)),
            "wall_time_s": round(wall_s, 2),
            "total_reward": round(total_reward, 3),
            "plans_computed": planner_stats["plans_computed"],
            "planner_p50_ms": round(float(np.percentile(lats, 50)), 2) if len(lats) else 0.0,
            "planner_p95_ms": round(float(np.percentile(lats, 95)), 2) if len(lats) else 0.0,
            "stale_watchdog_ticks": stale_ticks,
            "planner_errors": planner_stats["errors"],
            "final_info": info,
            "video_path": str(video_path) if video_path is not None else None,
        }

    def execute_instruction(
        self,
        instruction: str,
        seed: int = 2026,
        record_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Parse a natural language instruction and autonomously execute every subtask."""
        plan: TaskPlan = self.parser.parse(instruction)
        results: list[dict[str, Any]] = []
        all_ok = True
        for st in plan.subtasks:
            res = self.execute_subtask(st, seed=seed + st.index, record_dir=record_dir)
            results.append(res)
            if not res["success"]:
                all_ok = False
        report = {
            "instruction": instruction,
            "plan": plan.summary(),
            "all_subtasks_succeeded": all_ok,
            "subtask_results": results,
            "model_params": self.model.parameter_summary(),
            "visual_bridge": self.visual_bridge.summary(),
            "action_bridge": self.action_bridge.summary(),
        }
        if record_dir is not None:
            record_dir.mkdir(parents=True, exist_ok=True)
            (record_dir / "execution_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return report
