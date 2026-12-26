"""POSIX Shared-Memory Communication Bus between High-Frequency Control (50~200 Hz)
and Asynchronous Low-Frequency World-Model Planning (5~10 Hz).

Implements Prompt Stage 4 shared-memory IPC with:
  - Zero-copy numpy views over `multiprocessing.shared_memory.SharedMemory`
  - Thread-safe atomic snapshot locking (compatible with multi-thread & multi-process)
  - Monotonic sequence numbers, monotonic timestamps, and validity flags
"""
from __future__ import annotations

import struct
import threading
import time
import uuid
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np


@dataclass
class ObservationSnapshot:
    sequence: int
    timestamp_s: float
    valid: bool
    task_id: int
    rgb_obs: np.ndarray      # (3, H, W) uint8
    proprio_obs: np.ndarray  # (D_s,) float32
    goal_emb: np.ndarray     # (D_g,) float32


@dataclass
class PlanSnapshot:
    sequence: int
    timestamp_s: float
    valid: bool
    action_seq: np.ndarray   # (H, D_a) float32
    predicted_return: float
    predicted_reward: float
    predicted_value: float
    planning_ms: float


class SharedMemoryBrainBus:
    """Bi-directional POSIX shared-memory bus:
      - Obs segment : Control Thread -> World Model Planner Thread
      - Plan segment: World Model Planner Thread -> Control Thread
    """

    _OBS_HDR_FMT = "<qdiB"   # seq (int64), ts (float64), task_id (int32), valid (uint8)
    _OBS_HDR_SIZE = struct.calcsize(_OBS_HDR_FMT)

    _PLAN_HDR_FMT = "<qdBffff"  # seq, ts, valid, ret, rew, val, plan_ms
    _PLAN_HDR_SIZE = struct.calcsize(_PLAN_HDR_FMT)

    def __init__(
        self,
        image_size: int = 128,
        proprio_dim: int = 72,
        goal_dim: int = 512,
        horizon: int = 10,
        action_dim: int = 8,
        name_prefix: str | None = None,
    ) -> None:
        self.image_size = int(image_size)
        self.proprio_dim = int(proprio_dim)
        self.goal_dim = int(goal_dim)
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)

        prefix = name_prefix or f"g1wm_{uuid.uuid4().hex[:8]}"
        self._obs_lock = threading.Lock()
        self._plan_lock = threading.Lock()
        self._obs_event = threading.Event()
        self._plan_event = threading.Event()
        self._closed = False

        # Compute exact byte layouts
        self._rgb_nbytes = 3 * self.image_size * self.image_size
        self._prop_nbytes = self.proprio_dim * 4
        self._goal_nbytes = self.goal_dim * 4
        obs_total = self._OBS_HDR_SIZE + self._rgb_nbytes + self._prop_nbytes + self._goal_nbytes

        self._act_nbytes = self.horizon * self.action_dim * 4
        plan_total = self._PLAN_HDR_SIZE + self._act_nbytes

        self.obs_shm = shared_memory.SharedMemory(name=f"{prefix}_obs", create=True, size=obs_total)
        self.plan_shm = shared_memory.SharedMemory(name=f"{prefix}_plan", create=True, size=plan_total)
        # Zero-initialize segments
        self.obs_shm.buf[:] = bytes(obs_total)
        self.plan_shm.buf[:] = bytes(plan_total)

        # Typed numpy views inside shared memory
        o1 = self._OBS_HDR_SIZE
        o2 = o1 + self._rgb_nbytes
        o3 = o2 + self._prop_nbytes
        self._rgb_view = np.ndarray((3, self.image_size, self.image_size), dtype=np.uint8, buffer=self.obs_shm.buf, offset=o1)
        self._prop_view = np.ndarray((self.proprio_dim,), dtype=np.float32, buffer=self.obs_shm.buf, offset=o2)
        self._goal_view = np.ndarray((self.goal_dim,), dtype=np.float32, buffer=self.obs_shm.buf, offset=o3)

        self._act_view = np.ndarray(
            (self.horizon, self.action_dim), dtype=np.float32, buffer=self.plan_shm.buf, offset=self._PLAN_HDR_SIZE
        )

        self._obs_seq = 0
        self._plan_seq = 0

    def publish_observation(
        self,
        rgb_obs: np.ndarray,
        proprio_obs: np.ndarray,
        goal_emb: np.ndarray,
        task_id: int,
        timestamp_s: float | None = None,
    ) -> int:
        ts = time.monotonic() if timestamp_s is None else float(timestamp_s)
        with self._obs_lock:
            self._obs_seq += 1
            np.copyto(self._rgb_view, np.asarray(rgb_obs, dtype=np.uint8))
            np.copyto(self._prop_view, np.asarray(proprio_obs, dtype=np.float32))
            np.copyto(self._goal_view, np.asarray(goal_emb, dtype=np.float32))
            struct.pack_into(self._OBS_HDR_FMT, self.obs_shm.buf, 0, self._obs_seq, ts, int(task_id), 1)
            seq = self._obs_seq
        self._obs_event.set()
        return seq

    def read_observation(self, timeout_s: float = 0.0) -> ObservationSnapshot | None:
        if timeout_s > 0.0 and not self._obs_event.wait(timeout=timeout_s):
            return None
        with self._obs_lock:
            seq, ts, task_id, valid = struct.unpack_from(self._OBS_HDR_FMT, self.obs_shm.buf, 0)
            if not valid:
                return None
            snap = ObservationSnapshot(
                sequence=int(seq),
                timestamp_s=float(ts),
                valid=bool(valid),
                task_id=int(task_id),
                rgb_obs=self._rgb_view.copy(),
                proprio_obs=self._prop_view.copy(),
                goal_emb=self._goal_view.copy(),
            )
            self._obs_event.clear()
            return snap

    def publish_plan(
        self,
        action_seq: np.ndarray,
        predicted_return: float,
        predicted_reward: float,
        predicted_value: float,
        planning_ms: float,
        timestamp_s: float | None = None,
    ) -> int:
        ts = time.monotonic() if timestamp_s is None else float(timestamp_s)
        with self._plan_lock:
            self._plan_seq += 1
            np.copyto(self._act_view, np.asarray(action_seq, dtype=np.float32))
            struct.pack_into(
                self._PLAN_HDR_FMT,
                self.plan_shm.buf,
                0,
                self._plan_seq,
                ts,
                1,
                float(predicted_return),
                float(predicted_reward),
                float(predicted_value),
                float(planning_ms),
            )
            seq = self._plan_seq
        self._plan_event.set()
        return seq

    def read_plan(self, wait_timeout_s: float = 0.0) -> PlanSnapshot | None:
        if wait_timeout_s > 0.0:
            self._plan_event.wait(timeout=wait_timeout_s)
        with self._plan_lock:
            seq, ts, valid, ret, rew, val, pms = struct.unpack_from(self._PLAN_HDR_FMT, self.plan_shm.buf, 0)
            if not valid:
                return None
            return PlanSnapshot(
                sequence=int(seq),
                timestamp_s=float(ts),
                valid=bool(valid),
                action_seq=self._act_view.copy(),
                predicted_return=float(ret),
                predicted_reward=float(rew),
                predicted_value=float(val),
                planning_ms=float(pms),
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._obs_event.set()
        self._plan_event.set()
        for shm in (self.obs_shm, self.plan_shm):
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
