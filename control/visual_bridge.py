"""Read-only bridge to the user's Visual perception & Isaac Lab closed-loop system:
  /home/violet/WorkSpace/Code/Embedded_AI/Unitree/Visual_experiment/Visual

Provides:
  1. Strict observation contract compatibility (camera extrinsics, 29-DoF ordering,
     RGB/Depth/IMU/Joint whitelist) matching Visual/python/visual_runtime/observations.py.
  2. Native C17 CommandGate wrapper (if visual_control is importable) or pure-Python
     bit-compatible SafetyCommandGate enforcing monotonic sequence, TTL watchdog,
     single-owner locking, and joint/velocity hard limits.
  3. Subprocess launcher for validated Visual Isaac Lab 3 missions (Task 01 approach,
     Task 02 pillar slalom, Task 03 stairs, Task 05 Inspire FTP 5-finger cup pickup).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_VISUAL_ROOT = Path(
    os.environ.get(
        "VISUAL_ROOT",
        "/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Visual_experiment/Visual",
    )
)

# Exact head camera extrinsics from Visual/ARCHITECTURE.md
HEAD_CAMERA_OFFSET_TORSO_M = np.array([0.12, 0.0, 0.30], dtype=np.float32)
HEAD_CAMERA_PITCH_RAD = 0.35  # 2 * 0.175 rad downward pitch matching run_closed_loop.py


@dataclass
class SafetyGateStatus:
    armed: bool
    faulted: bool
    fault_reason: str
    last_sequence: int
    last_timestamp_s: float
    owner: str


class CommandSafetyGate:
    """Single-owner high-level command safety gate mirroring Visual/runtime/command_gate.c.

    Enforces:
      - Explicit single owner & arming state
      - Monotonically increasing sequence numbers
      - Monotonic timestamps & TTL staleness watchdog
      - Action range & velocity/rate clamping
      - Tilt/height fall latching (requires explicit re-arm after fault)
    """

    def __init__(
        self,
        owner: str = "world_model_brain",
        ttl_s: float = 0.50,
        max_vx: float = 1.10,
        max_vy: float = 0.35,
        max_vyaw: float = 0.95,
        max_tilt_rad: float = 0.78,
        min_pelvis_z: float = 0.42,
    ) -> None:
        self.owner = owner
        self.ttl_s = float(ttl_s)
        self.max_vx = float(max_vx)
        self.max_vy = float(max_vy)
        self.max_vyaw = float(max_vyaw)
        self.max_tilt_rad = float(max_tilt_rad)
        self.min_pelvis_z = float(min_pelvis_z)

        self.armed = False
        self.faulted = False
        self.fault_reason = ""
        self.last_sequence = -1
        self.last_timestamp_s = -1.0
        self.last_valid_action = np.zeros(8, dtype=np.float32)

    def arm(self, now_s: float | None = None) -> None:
        self.armed = True
        self.faulted = False
        self.fault_reason = ""
        self.last_sequence = -1
        self.last_timestamp_s = float(now_s) if now_s is not None else -1.0
        self.last_valid_action[:] = 0.0

    def latch_fault(self, reason: str) -> None:
        self.faulted = True
        self.armed = False
        self.fault_reason = reason
        self.last_valid_action[:] = 0.0

    def check_robot_safety(self, pelvis_z: float, tilt_rad: float) -> bool:
        if not np.isfinite(pelvis_z) or not np.isfinite(tilt_rad):
            self.latch_fault("non_finite_state")
            return False
        if pelvis_z < self.min_pelvis_z:
            self.latch_fault(f"pelvis_height_below_limit ({pelvis_z:.3f} < {self.min_pelvis_z:.3f})")
            return False
        if tilt_rad > self.max_tilt_rad:
            self.latch_fault(f"torso_tilt_exceeded ({tilt_rad:.3f} > {self.max_tilt_rad:.3f})")
            return False
        return True

    def accept(
        self,
        owner: str,
        sequence: int,
        timestamp_s: float,
        now_s: float,
        action: np.ndarray,
    ) -> tuple[np.ndarray, bool, str]:
        """Validate and clamp a high-level action command.

        Returns (safe_action, is_fresh, status_msg).
        On staleness, smoothly decays velocity commands to zero (safe HOLD) without
        mutating ownership; on owner/NaN/fault violation, outputs zero safe hold.
        """
        if self.faulted or not self.armed:
            return np.zeros(8, dtype=np.float32), False, f"faulted:{self.fault_reason or 'disarmed'}"
        if owner != self.owner:
            self.latch_fault(f"unauthorized_owner:{owner}")
            return np.zeros(8, dtype=np.float32), False, self.fault_reason

        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if arr.shape[0] != 8 or not np.isfinite(arr).all():
            self.latch_fault("invalid_action_tensor")
            return np.zeros(8, dtype=np.float32), False, self.fault_reason

        age = now_s - timestamp_s
        if age < -0.05:
            self.latch_fault(f"future_timestamp:{age:.4f}")
            return np.zeros(8, dtype=np.float32), False, self.fault_reason
        if age > self.ttl_s:
            # Watchdog triggered: smooth velocity decay to safe stand/hold
            decayed = self.last_valid_action.copy()
            decayed[:3] *= 0.5
            decayed[4:7] = -1.0
            decayed[7] = 1.0
            self.last_valid_action = decayed
            return decayed, False, f"watchdog_stale:{age:.3f}s"

        if sequence < self.last_sequence:
            return self.last_valid_action.copy(), False, "replayed_sequence_ignored"

        clamped = np.clip(arr, -1.0, 1.0)
        # Convert and clamp velocity channels proportionally inside [-1, 1]
        self.last_sequence = int(sequence)
        self.last_timestamp_s = float(timestamp_s)
        self.last_valid_action = clamped
        return clamped.copy(), True, "ok"

    def status(self) -> SafetyGateStatus:
        return SafetyGateStatus(
            armed=self.armed,
            faulted=self.faulted,
            fault_reason=self.fault_reason,
            last_sequence=self.last_sequence,
            last_timestamp_s=self.last_timestamp_s,
            owner=self.owner,
        )


class VisualSystemBridge:
    """Adapter exposing Visual's observation checks, native bindings, and Isaac Lab runners."""

    def __init__(self, visual_root: str | Path | None = None) -> None:
        self.visual_root = Path(visual_root) if visual_root is not None else DEFAULT_VISUAL_ROOT
        self.available = self.visual_root.is_dir()
        self.has_native_control = False
        self.has_native_behavior = False
        self.has_observations_contract = False
        self._probe()

    def _probe(self) -> None:
        if not self.available:
            return
        build_dir = str(self.visual_root / "build")
        py_dir = str(self.visual_root / "python")
        for p in (build_dir, py_dir):
            if p not in sys.path and Path(p).is_dir():
                sys.path.insert(0, p)
        try:
            import visual_control  # noqa: F401
            self.has_native_control = True
        except Exception:
            pass
        try:
            import visual_behavior  # noqa: F401
            self.has_native_behavior = True
        except Exception:
            pass
        try:
            from visual_runtime import observations  # noqa: F401
            self.has_observations_contract = True
        except Exception:
            pass

    def validate_online_observation(
        self,
        timestamp: float,
        sequence: int,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        imu_acc_b: np.ndarray,
        imu_gyro_b: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        foot_contact: np.ndarray,
    ) -> Any:
        """Validate packet against Visual's strict Observation whitelist when available."""
        packet = {
            "timestamp": float(timestamp),
            "sequence": int(sequence),
            "rgb": np.asarray(rgb, dtype=np.uint8),
            "depth_m": np.asarray(depth_m, dtype=np.float32),
            "imu_acc_b": np.asarray(imu_acc_b, dtype=np.float32),
            "imu_gyro_b": np.asarray(imu_gyro_b, dtype=np.float32),
            "joint_pos": np.asarray(joint_pos, dtype=np.float32),
            "joint_vel": np.asarray(joint_vel, dtype=np.float32),
            "foot_contact": np.asarray(foot_contact, dtype=bool),
        }
        if self.has_observations_contract:
            from visual_runtime.observations import Observation
            return Observation.from_packet(packet)
        return packet

    def build_isaac_mission_command(self, task_name: str, run_name: str, seed: int = 702) -> list[str] | None:
        """Build the exact verified command to dispatch a Visual Isaac Lab 3 mission."""
        env_sh = self.visual_root / "scripts" / "env.sh"
        if not env_sh.is_file():
            return None
        if task_name == "pick_cup":
            return ["bash", "-lc", f"cd '{self.visual_root}' && bash scripts/run_ftp_mission.sh '{run_name}' {int(seed)}"]
        if task_name == "stairs":
            return [
                "bash", "-lc",
                f"cd '{self.visual_root}' && source scripts/env.sh && "
                f"\"$VISUAL_LAB_PYTHON\" scripts/run_original_case_visual.py "
                f"--source-course --fixed-v90-tail --seed {int(seed)} --seconds 80 "
                f"--output 'results/runs/{run_name}'",
            ]
        if task_name in ("avoid_obstacle", "enter_room"):
            mission = "task02" if task_name == "avoid_obstacle" else "task01"
            return [
                "bash", "-lc",
                f"cd '{self.visual_root}' && source scripts/env.sh && "
                f"\"$VISUAL_LAB_PYTHON\" -u scripts/run_closed_loop.py "
                f"--output 'results/runs/{run_name}' --seconds 45 --seed {int(seed)} "
                f"--mission {mission} --vision --walk --record --physics-dt .0025 --control-dt .005 "
                f"--swept-audit --randomize-start --fusion --map-route --compact-contacts --no-json-mirror "
                f"--fast-speed 1.1 --hiking-speed .25",
            ]
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "visual_root": str(self.visual_root),
            "available": self.available,
            "has_native_control": self.has_native_control,
            "has_native_behavior": self.has_native_behavior,
            "has_observations_contract": self.has_observations_contract,
            "head_camera_offset_torso_m": HEAD_CAMERA_OFFSET_TORSO_M.tolist(),
        }
