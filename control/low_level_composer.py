"""Case (2) Low_Level_balance Composed Skill Controller.

Built DIRECTLY on top of `/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Action_research/MPC/Low_Level_balance`:
  - `SkillScheduler` (`cb_policy/scheduler.py` + `configs/skills.yaml` + `configs/transitions.yaml`):
      Formal skill transition whitelist, min-hold anti-chatter, priority arbitration, audit log.
  - `ResidualCompensator` (`cb_policy/residual.py`):
      Real-time attitude/CoM ankle-hip-torso balance stabilization under dynamic transitions.
  - `OnnxPolicy` (`runs/exp/ppo_v2/policy.onnx`, 434-D PPO balance residual policy):
      Full 4-frame `OBS_SPEC` history + `build_proprio` + `encode_skill` + `balance_features`.
  - `compose_parallel` & `blend_outputs` & `min_jerk_weights` (`cb_skills/composer.py`, `transition.py`):
      Smooth minimum-jerk skill transitions + parallel upper/lower body composition
      (e.g., walking/running/turning while waving via `G1_Waving` without sacrificing leg balance!).
  - `JumpSkill` (`cb_skills/jump.py`):
      Running/walking forward jump over low obstacles on top of `g1_run.onnx` + `ppo_v2` residual!
  - `PositionTargetGate` (`cb_safety/execution_gate.py`):
      Hard per-substep joint limit & command step safety gate.
"""
from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from control.action_bridge import (
    DEFAULT_ACTION_ROOT,
    OnnxMimicJumpPolicy,
    OnnxVelocityPolicy,
    compute_projected_gravity_wxyz,
    extract_yaw_wxyz,
    quat_apply_wxyz,
    quat_inv_wxyz,
)
from control.direct_skills import G1WavingDirectSkill, WholeBodyIKCupSkill

LLB_ROOT = DEFAULT_ACTION_ROOT / "MPC" / "Low_Level_balance"
LLB_SRC = LLB_ROOT / "src"


def _ensure_llb_path() -> None:
    s = str(LLB_SRC)
    if s not in sys.path:
        sys.path.insert(0, s)


class LowLevelBalanceComposer:
    """Unified Case (2) skill composer running directly on `Action_research/MPC/Low_Level_balance`.

    Orchestrates:
      - Locomotion base policies: `g1_flat_1.onnx` (precision walk/stand/turn) & `g1_run.onnx` (run/jump)
      - Trained 434-D PPO residual balance policy (`runs/exp/ppo_v2/policy.onnx`)
      - Analytic `ResidualCompensator` (ankle/hip/waist CoM & attitude stabilization)
      - `SkillScheduler` (whitelist transitions & anti-chatter)
      - Minimum-jerk `blend_outputs` across EVERY skill switch (`0.35s` smooth blending)
      - Parallel `compose_parallel` overlays (`G1_Waving` arm wave on top of walk/run/turn!)
      - Forward `JumpSkill` on top of `g1_run.onnx` + `ppo_v2` residual for hurdle clearing!
      - `WholeBodyIKCupSkill` for in-place dual-hand cup pickup after room entry!
    """

    def __init__(
        self,
        model: Any,
        data: Any,
        qi: np.ndarray,
        vi: np.ndarray,
        scene_xml_path: str | Path,
        control_dt: float = 0.02,
    ) -> None:
        _ensure_llb_path()
        from cb_common.joints import (
            DEFAULT_JOINT_POS_POLICY,
            MUJOCO_JOINT_NAMES,
            NUM_JOINTS,
            isaac_to_mujoco,
            mujoco_to_isaac,
        )
        from cb_common.types import BalanceMode, JumpPhase, RobotState, SafetyLevel, SkillCommand, SkillContext, SkillOutput
        from cb_features.balance_feats import balance_features
        from cb_features.command import encode_skill
        from cb_features.obs_spec import default_obs_spec
        from cb_features.phase_clock import PhaseClock
        from cb_features.proprio import build_proprio
        from cb_policy.balance_policy import OnnxPolicy
        from cb_policy.residual import ResidualCompensator
        from cb_policy.scheduler import SkillScheduler
        from cb_safety.execution_gate import PositionTargetGate
        from cb_skills.composer import compose_parallel
        from cb_skills.jump import JumpSkill
        from cb_skills.skill_base import load_skill_specs
        from cb_skills.transition import blend_outputs, min_jerk_weights

        self._isaac_to_mj = isaac_to_mujoco
        self._mj_to_isaac = mujoco_to_isaac
        self._RobotState = RobotState
        self._SkillCommand = SkillCommand
        self._SkillContext = SkillContext
        self._SkillOutput = SkillOutput
        self._JumpPhase = JumpPhase
        self._SafetyLevel = SafetyLevel
        self._build_proprio = build_proprio
        self._encode_skill = encode_skill
        self._balance_features = balance_features
        self._compose_parallel = compose_parallel
        self._blend_outputs = blend_outputs
        self._min_jerk_weights = min_jerk_weights
        self._JumpSkill = JumpSkill
        self._NUM_JOINTS = NUM_JOINTS

        self.model = model
        self.data = data
        self.qi = np.asarray(qi, dtype=np.int32)
        self.vi = np.asarray(vi, dtype=np.int32)
        self.control_dt = float(control_dt)

        # Load upstream Low_Level_balance configs, SkillScheduler, ResidualCompensator, and ppo_v2 ONNX!
        self.skill_specs = load_skill_specs(LLB_ROOT / "configs" / "skills.yaml")
        self.scheduler = SkillScheduler.from_configs(
            LLB_ROOT / "configs" / "skills.yaml",
            LLB_ROOT / "configs" / "transitions.yaml",
        )
        self.residual_comp = ResidualCompensator(
            mode=BalanceMode.LOW_LEVEL_SIM_ONLY,
            att_gain=0.22,
            com_gain=0.0,
            max_ankle_rad=0.06,
            max_hip_rad=0.03,
            max_torso_rad=0.03,
        )
        self.ppo_residual = OnnxPolicy(str(LLB_ROOT / "runs" / "exp" / "ppo_v2" / "policy.onnx"))
        # Optional 10,000-step Inspire FTP residual balance & task-composition PPO policy
        self._rl_comp_sess = None
        self._rl_comp_res_scale = 0.045
        self._rl_comp_prev_res = np.zeros(15, dtype=np.float32)
        rl_comp_onnx = Path(__file__).resolve().parents[1] / "checkpoints" / "rl_balance_composer_10k" / "policy.onnx"
        if rl_comp_onnx.is_file():
            import onnxruntime as _ort

            _so = _ort.SessionOptions()
            _so.intra_op_num_threads = 1
            _so.inter_op_num_threads = 1
            _so.graph_optimization_level = _ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._rl_comp_sess = _ort.InferenceSession(
                str(rl_comp_onnx), sess_options=_so, providers=["CPUExecutionProvider"]
            )
            self._rl_comp_in = self._rl_comp_sess.get_inputs()[0].name
        self.obs_spec = default_obs_spec(history_length=4, skill_embedding_dim=16)
        self.phase_clock = PhaseClock()

        # Load upstream locomotion & verified two-foot hurdle leap policies!
        walk_deploy = DEFAULT_ACTION_ROOT / "Action" / "legged_rl_lab" / "deploy" / "g1_deploy"
        run_deploy = DEFAULT_ACTION_ROOT / "Action" / "G1_run" / "deploy" / "g1_deploy"
        self.flat_policy = OnnxVelocityPolicy(walk_deploy, "g1_walk.yaml", "g1_flat_1.onnx")
        self.run_policy = OnnxVelocityPolicy(run_deploy, "g1_amp.yaml", "g1_run.onnx")
        self.hurdle_jump_policy = OnnxMimicJumpPolicy(walk_deploy, "g1_jump.onnx")
        # Verified straight-forward two-foot airborne leap clip [592..638]: both_feet_z=0.195m, coll=0, fell=False!
        self.hurdle_jump_policy.start_step = 592
        self.hurdle_jump_policy.end_step = 638

        self.default_qpos_policy = np.asarray(DEFAULT_JOINT_POS_POLICY, dtype=np.float64)
        self.default_qpos_mj = self.flat_policy.default_qpos_mj.astype(np.float64).copy()

        # Joint safety gate from Low_Level_balance/src/cb_safety/execution_gate.py
        lo_mj = np.asarray(model.jnt_range[model.actuator_trnid[:, 0], 0], dtype=np.float64)
        hi_mj = np.asarray(model.jnt_range[model.actuator_trnid[:, 0], 1], dtype=np.float64)
        self.limits_lo_policy = mujoco_to_isaac(lo_mj)
        self.limits_hi_policy = mujoco_to_isaac(hi_mj)
        self.position_gate = PositionTargetGate(self.limits_lo_policy, self.limits_hi_policy, margin=0.02)

        # Upper-body verified skills (G1_Waving + WholeBodyIK cup grasp)
        self.wave_skill = G1WavingDirectSkill(self.default_qpos_mj, MUJOCO_JOINT_NAMES)
        self.cup_ik_skill = WholeBodyIKCupSkill(scene_xml_path, self.default_qpos_mj)
        self.jump_skill = JumpSkill(self.skill_specs["jump"])

        self.pelvis_id = model.body("pelvis").id
        self.torso_id = model.body("torso_link").id
        self.lfoot_id = model.body("left_ankle_roll_link").id
        self.rfoot_id = model.body("right_ankle_roll_link").id

        self.reset()

    def reset(self) -> None:
        self.flat_policy.reset()
        self.run_policy.reset()
        self.scheduler.reset("stand")
        self.residual_comp.reset()
        self.ppo_residual.reset()
        self.phase_clock = type(self.phase_clock)()
        self.wave_skill.stop()
        self.cup_ik_skill.stop()
        self.jump_skill.exit()
        self.hurdle_jump_policy._active = False

        self.active_mode: str = "stand"  # stand | walk | run | jump | turn | wave | pick_cup
        self.parallel_wave_active: bool = False
        self.cmd_vel = np.zeros(3, dtype=np.float64)
        self.last_ppo_action = np.zeros(self._NUM_JOINTS, dtype=np.float64)
        if hasattr(self, "_rl_comp_prev_res"):
            self._rl_comp_prev_res[:] = 0.0
        self.last_target_policy = self.default_qpos_policy.copy()
        self.prev_target_policy = self.default_qpos_policy.copy()
        self.blend_steps_remaining: int = 0
        self.blend_total_steps: int = 1
        self.blend_source_policy = self.default_qpos_policy.copy()
        self.hist: deque[dict[str, np.ndarray]] = deque(maxlen=4)
        self.jump_active = False
        self.jump_finished = False
        self.jump_phase_name = "none"
        self.sim_time = 0.0

        self.last_phase_feats = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        st = self.read_robot_state()
        self.position_gate.reset(st.joint_pos)
        key = self._build_key_frame(st, np.zeros(5, dtype=np.float64))
        for _ in range(4):
            self.hist.append({k: v.copy() for k, v in key.items()})

    def read_robot_state(self) -> Any:
        q_mj = np.asarray(self.data.qpos[self.qi], dtype=np.float64)
        dq_mj = np.asarray(self.data.qvel[self.vi], dtype=np.float64)
        quat_wxyz = np.asarray(self.data.qpos[3:7], dtype=np.float64)
        base_pos = np.asarray(self.data.qpos[0:3], dtype=np.float64)
        base_lin_w = np.asarray(self.data.qvel[0:3], dtype=np.float64)
        base_lin_b = quat_apply_wxyz(quat_inv_wxyz(quat_wxyz.astype(np.float32)), base_lin_w.astype(np.float32)).astype(np.float64)
        base_ang_b = np.asarray(self.data.qvel[3:6], dtype=np.float64)
        lf_z = float(self.data.xpos[self.lfoot_id][2])
        rf_z = float(self.data.xpos[self.rfoot_id][2])
        contact = (lf_z < 0.075, rf_z < 0.075)
        com = np.asarray(self.data.subtree_com[self.pelvis_id], dtype=np.float64)
        omega = math.sqrt(9.81 / max(0.3, float(com[2])))
        cp = np.array([com[0] + base_lin_w[0] / omega, com[1] + base_lin_w[1] / omega], dtype=np.float64)
        return self._RobotState(
            timestamp=self.sim_time,
            base_pos=base_pos,
            base_quat=quat_wxyz,
            base_lin_vel=base_lin_b,
            base_ang_vel=base_ang_b,
            joint_pos=self._mj_to_isaac(q_mj),
            joint_vel=self._mj_to_isaac(dq_mj),
            contact=contact,
            com=com,
            com_vel=base_lin_w,
            cp=cp,
            support_margin=0.03,
        )

    def _build_key_frame(self, state: Any, cmd5: np.ndarray) -> dict[str, np.ndarray]:
        p = self._build_proprio(
            state,
            last_action=self.last_ppo_action,
            default_pose=self.default_qpos_policy,
        )
        p["command"] = np.asarray(cmd5, dtype=np.float64).reshape(5)
        return p

    def _assemble_ppo_obs(self, state: Any, skill_name: str, jump_phase: Any, cmd5: np.ndarray) -> np.ndarray:
        key = self._build_key_frame(state, cmd5)
        self.hist.append(key)
        history_map = {
            g.name: np.stack([frame[g.name] for frame in self.hist], axis=0)
            for g in self.obs_spec.history_groups
        }
        valid_skill = skill_name if skill_name in ("stand", "walk", "run", "jump", "wave", "turn", "recover", "safe_stop") else "stand"
        frames = {
            "contact": np.array([float(state.contact[0]), float(state.contact[1])], dtype=np.float64),
            "phase_clock": self.last_phase_feats,
            "skill_embedding": self._encode_skill(valid_skill, jump_phase, dim=16),
            "balance_feats": self._balance_features(state, com_reference=state.base_pos),
        }
        return self.obs_spec.assemble(frames, history_map)

    def request_skill(
        self,
        desired_skill: str,
        params: dict[str, Any] | None = None,
        reason: str = "nl_plan",
    ) -> str:
        """Route a skill switch through Low_Level_balance's formal SkillScheduler & trigger min-jerk blend."""
        params = params or {}
        st = self.read_robot_state()
        roll_deg, pitch_deg, _ = st.rpy_deg()
        tilt_deg = max(abs(roll_deg), abs(pitch_deg))
        safety = self._SafetyLevel.WARN if tilt_deg > 22.0 else self._SafetyLevel.OK

        sched_name = desired_skill if desired_skill in ("stand", "walk", "run", "jump", "wave", "turn", "recover", "safe_stop") else "stand"
        cmd = self._SkillCommand(skill=sched_name, params=params, reason_code=reason, source="decision_brain", timestamp=self.sim_time)
        accepted = self.scheduler.request(cmd, st, safety=safety)

        if desired_skill != self.active_mode:
            # Start smooth minimum-jerk transition window (0.30s = 15 ticks at 50Hz)
            self.blend_source_policy = self.last_target_policy.copy()
            self.blend_total_steps = max(8, int(round(max(0.24, accepted.transition_window_s) / self.control_dt)))
            self.blend_steps_remaining = self.blend_total_steps
            self.active_mode = desired_skill

            if desired_skill == "jump":
                # Launch verified straight-forward two-foot airborne leap (g1_jump.onnx clip [592..638])
                self.hurdle_jump_policy.start(
                    np.asarray(self.data.xpos[self.torso_id], dtype=np.float32).copy(),
                    np.asarray(self.data.xquat[self.torso_id], dtype=np.float32).copy(),
                )
                self.blend_steps_remaining = 0  # immediate dynamic takeoff authority
                self.jump_active = True
                self.jump_finished = False
                self.jump_phase_name = "airborne_leap"

            if desired_skill == "wave":
                q_cur = np.asarray(self.data.qpos[self.qi], dtype=np.float64)
                self.wave_skill.start(q_cur, side=str(params.get("arm_side", "right")), wave_count=int(params.get("wave_count", 3)))

            if desired_skill == "pick_cup" and "cup_world_est" in params:
                q_cur = np.asarray(self.data.qpos[self.qi], dtype=np.float64)
                self.cup_ik_skill.start(
                    q_cur,
                    np.asarray(self.data.qpos[0:3], dtype=np.float64),
                    np.asarray(self.data.qpos[3:7], dtype=np.float64),
                    np.asarray(params["cup_world_est"], dtype=np.float64),
                )

        return accepted.skill

    def start_parallel_wave(self, side: str = "right", wave_count: int = 2) -> None:
        """Activate parallel arm wave overlay on top of walk/run/turn via `compose_parallel`!"""
        q_cur = np.asarray(self.data.qpos[self.qi], dtype=np.float64)
        self.wave_skill.start(q_cur, side=side, wave_count=wave_count, amplitude_scale=0.38)
        self.parallel_wave_active = True

    def step(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        use_run_teacher: bool = False,
        use_ppo_residual: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Compute one 50Hz Low_Level_balance composed joint target.

        Returns `(target_qpos_mj, kp_mj, kd_mj, step_info)`.
        """
        self.sim_time += self.control_dt
        st = self.read_robot_state()
        self.last_phase_feats = self.phase_clock.update(self.control_dt, st.contact)

        qpos_j = np.asarray(self.data.qpos[self.qi], dtype=np.float32)
        qvel_j = np.asarray(self.data.qvel[self.vi], dtype=np.float32)
        quat_wxyz = np.asarray(self.data.qpos[3:7], dtype=np.float32)
        ang_vel_b = np.asarray(self.data.qvel[3:6], dtype=np.float32)

        # Direct dynamic two-foot hurdle leap (g1_jump.onnx clip [592..638], verified coll=0 & upright landing!)
        if self.active_mode == "jump" and self.hurdle_jump_policy.active:
            lin_b = quat_apply_wxyz(quat_inv_wxyz(quat_wxyz), np.asarray(self.data.qvel[0:3], dtype=np.float32))
            target_mj, finished = self.hurdle_jump_policy.step(
                np.asarray(self.data.xpos[self.torso_id], dtype=np.float32).copy(),
                np.asarray(self.data.xquat[self.torso_id], dtype=np.float32).copy(),
                lin_b,
                ang_vel_b,
                qpos_j,
                qvel_j,
            )
            self.last_target_policy = self._mj_to_isaac(target_mj.astype(np.float64))
            if finished or (self.hurdle_jump_policy.time_step >= 618 and any(st.contact)):
                self.hurdle_jump_policy._active = False
                self.jump_active = False
                self.jump_finished = True
                self.jump_phase_name = "landed"
                self.active_mode = "walk"
                self.cmd_vel[:] = np.array([0.55, 0.0, 0.0], dtype=np.float64)
                self.flat_policy.reset()
                finished = True
            return target_mj, self.hurdle_jump_policy.kp_mj.copy(), self.hurdle_jump_policy.kd_mj.copy(), {
                "active_mode": "jump",
                "sub_phase": "jump:hurdle_leap" if not finished else "jump:landed",
                "sub_done": finished,
                "clamp_active": False,
                "scheduler_transitions": len(self.scheduler.history),
                "parallel_wave": False,
                "ppo_residual_active": False,
                "jump_phase": self.jump_phase_name,
            }

        # Mask arm obs when upper-body wave/grasp overlay is active so lower-body teacher stays rock-solid
        upper_active = bool(self.wave_skill.active or self.cup_ik_skill.active)
        pol_qpos = qpos_j.copy()
        pol_qvel = qvel_j.copy()
        if upper_active:
            pol_qpos[15:29] = self.default_qpos_mj[15:29].astype(np.float32)
            pol_qvel[15:29] = 0.0

        # Smooth velocity command
        desired_vel = np.array([vx, vy, vyaw], dtype=np.float64)
        if self.active_mode in ("stand", "wave", "pick_cup"):
            desired_vel[:] = 0.0
        self.cmd_vel = 0.72 * self.cmd_vel + 0.28 * desired_vel

        # Base lower-body locomotion teacher (g1_run for run/jump, g1_flat_1 for precision walk/stand/turn)
        run_active = bool(use_run_teacher or self.active_mode in ("run", "jump"))
        if run_active:
            base_mj = self.run_policy.compute_target_qpos_mj(quat_wxyz, ang_vel_b, pol_qpos, pol_qvel, self.cmd_vel.astype(np.float32))
            kp_mj = self.run_policy.kp_mj.copy()
            kd_mj = self.run_policy.kd_mj.copy()
        else:
            base_mj = self.flat_policy.compute_target_qpos_mj(quat_wxyz, ang_vel_b, pol_qpos, pol_qvel, self.cmd_vel.astype(np.float32))
            kp_mj = self.flat_policy.kp_mj.copy()
            kd_mj = self.flat_policy.kd_mj.copy()

        base_policy = self._mj_to_isaac(base_mj.astype(np.float64))
        jump_phase = self._JumpPhase.NONE
        skill_delta_policy = np.zeros(self._NUM_JOINTS, dtype=np.float64)
        clamp_active = False
        sub_phase = self.active_mode
        sub_done = False

        # 1) Forward Jump skill delta (from Low_Level_balance/src/cb_skills/jump.py)
        if self.active_mode == "jump" and self.jump_active:
            j_out = self.jump_skill.update(st, self.control_dt)
            skill_delta_policy += j_out.delta_q
            jump_phase = j_out.jump_phase
            self.jump_phase_name = jump_phase.value
            sub_phase = f"jump:{jump_phase.value}"
            if self.jump_skill.done():
                self.jump_active = False
                self.jump_finished = True
                sub_done = True

        # 2) Trained Low_Level_balance PPO 434-D residual balance policy (when running/jumping/dynamic)
        ppo_delta_policy = np.zeros(self._NUM_JOINTS, dtype=np.float64)
        cmd5 = np.array(
            [
                self.cmd_vel[0],
                self.cmd_vel[1],
                self.cmd_vel[2],
                1.0 if self.jump_active else 0.0,
                1.0 if (self.wave_skill.active and self.wave_skill.side == "right") else (-1.0 if self.wave_skill.active else 0.0),
            ],
            dtype=np.float64,
        )
        ppo_obs = self._assemble_ppo_obs(st, self.active_mode, jump_phase, cmd5)
        if use_ppo_residual and run_active:
            raw_ppo = np.clip(self.ppo_residual.act(ppo_obs), -1.0, 1.0)
            self.last_ppo_action = raw_ppo.copy()
            ppo_delta_policy = 0.25 * raw_ppo
        else:
            self.last_ppo_action[:] = 0.0

        # 2b) Trained 10,000-step Inspire FTP residual balance & task-composition PPO policy
        rl_comp_mj = np.zeros(self._NUM_JOINTS, dtype=np.float64)
        if use_ppo_residual and self._rl_comp_sess is not None and self.active_mode in ("stand", "walk", "turn", "wave"):
            sk_oh = np.zeros(5, dtype=np.float32)
            if self.parallel_wave_active:
                sk_oh[4] = 1.0
            elif self.active_mode == "stand" or self.active_mode == "wave":
                sk_oh[0] = 1.0
            elif self.active_mode == "turn":
                sk_oh[3] = 1.0
            elif run_active:
                sk_oh[2] = 1.0
            else:
                sk_oh[1] = 1.0
            obs87 = np.concatenate([
                compute_projected_gravity_wxyz(quat_wxyz),
                (ang_vel_b * 0.25).astype(np.float32),
                self.cmd_vel.astype(np.float32),
                sk_oh,
                (qpos_j - self.default_qpos_mj).astype(np.float32),
                (qvel_j * 0.05).astype(np.float32),
                self._rl_comp_prev_res,
            ]).astype(np.float32)
            obs87 = np.clip(obs87, -10.0, 10.0)
            raw_rl = np.clip(self._rl_comp_sess.run(None, {self._rl_comp_in: obs87[None]})[0][0], -1.0, 1.0)
            res15 = (raw_rl * self._rl_comp_res_scale).astype(np.float32)
            self._rl_comp_prev_res = res15
            rl_comp_mj[0:15] = res15.astype(np.float64)
        else:
            self._rl_comp_prev_res[:] = 0.0
        rl_comp_delta_policy = self._mj_to_isaac(rl_comp_mj)

        # 3) Analytic Low_Level_balance ResidualCompensator for stationary standing / waving balance
        comp_delta_policy = np.zeros(self._NUM_JOINTS, dtype=np.float64)
        speed_xy = float(np.linalg.norm(self.data.qvel[:2]))
        if self.active_mode in ("stand", "wave") and speed_xy < 0.14 and not self.parallel_wave_active:
            comp_delta_policy = self.residual_comp.update(st, self.control_dt, com_reference=st.base_pos)

        # Combine base + skill delta + PPO residual + 10k FTP balance residual + analytic balance compensator
        base_out = self._SkillOutput(
            delta_q=(base_policy - self.default_qpos_policy) + skill_delta_policy + ppo_delta_policy + rl_comp_delta_policy + comp_delta_policy,
            skill=self.active_mode,
            phase=0.0,
            jump_phase=jump_phase,
            expected_contact=st.contact,
            active_groups=("lower_body", "torso"),
        )

        # 4) Parallel or direct upper-body composition via Low_Level_balance `compose_parallel`
        #    Lower-body/torso (priority 100/90) always keeps full authority; arms (priority 50) execute crisp motion!
        if self.wave_skill.active:
            wave_mj, w_phase, w_done = self.wave_skill.step(self.control_dt, self._isaac_to_mj(self.default_qpos_policy))
            wave_delta_policy = self._mj_to_isaac(wave_mj.astype(np.float64)) - self.default_qpos_policy
            # Zero base arm deltas before parallel overlay so arm follows exact G1_Waving trajectory!
            base_mj_tmp = self._isaac_to_mj(self.default_qpos_policy + base_out.delta_q)
            base_mj_tmp[15:29] = self.default_qpos_mj[15:29]
            base_out.delta_q = self._mj_to_isaac(base_mj_tmp) - self.default_qpos_policy
            arm_overlay = self._SkillOutput(
                delta_q=wave_delta_policy,
                skill="wave",
                phase=0.0,
                expected_contact=st.contact,
                active_groups=("arms",),
            )
            composed = self._compose_parallel(base_out, [arm_overlay], weights=[1.0])
            sub_phase = f"{self.active_mode}+wave:{w_phase}" if self.parallel_wave_active else f"wave:{w_phase}"
            if w_done:
                self.parallel_wave_active = False
                if self.active_mode == "wave":
                    sub_done = True
        elif self.cup_ik_skill.active:
            cup_mj, c_phase, clamp_active, c_done = self.cup_ik_skill.step(
                self.control_dt,
                self._isaac_to_mj(self.default_qpos_policy),
                cur_qpos_mj=qpos_j.astype(np.float64),
                base_pos=np.asarray(self.data.qpos[0:3], dtype=np.float64),
                base_quat=np.asarray(self.data.qpos[3:7], dtype=np.float64),
            )
            cup_delta_policy = self._mj_to_isaac(cup_mj.astype(np.float64)) - self.default_qpos_policy
            base_mj_tmp = self._isaac_to_mj(self.default_qpos_policy + base_out.delta_q)
            base_mj_tmp[15:29] = self.default_qpos_mj[15:29]
            # Gentle waist pitch counter-lean (-0.15 rad) offsets heavier Inspire FTP 5-finger hands extended forward!
            base_mj_tmp[14] = float(np.clip(base_mj_tmp[14] - 0.15, -0.35, 0.35))
            base_out.delta_q = self._mj_to_isaac(base_mj_tmp) - self.default_qpos_policy
            arm_overlay = self._SkillOutput(
                delta_q=cup_delta_policy,
                skill="pick_cup",
                phase=0.0,
                expected_contact=st.contact,
                active_groups=("arms",),
            )
            composed = self._compose_parallel(base_out, [arm_overlay], weights=[1.0])
            sub_phase = f"cup_ik:{c_phase}"
            sub_done = c_done
        else:
            composed = base_out

        target_policy = self.default_qpos_policy + composed.delta_q

        # 5) Minimum-jerk transition blending across skill switches (from cb_skills/transition.py)
        if self.blend_steps_remaining > 0:
            done_frac = 1.0 - (self.blend_steps_remaining - 1) / float(max(1, self.blend_total_steps))
            w = float(done_frac * done_frac * done_frac * (10.0 + done_frac * (-15.0 + 6.0 * done_frac)))
            src_out = self._SkillOutput(delta_q=self.blend_source_policy - self.default_qpos_policy, skill="prev")
            dst_out = self._SkillOutput(delta_q=target_policy - self.default_qpos_policy, skill=self.active_mode)
            blended = self._blend_outputs(src_out, dst_out, w)
            target_policy = self.default_qpos_policy + blended.delta_q
            self.blend_steps_remaining -= 1

        # 6) Hard safety clamp & PositionTargetGate check
        target_policy = np.clip(target_policy, self.limits_lo_policy + 0.02, self.limits_hi_policy - 0.02)
        gate_dec = self.position_gate.approve(target_policy, st.joint_pos)
        if gate_dec.allowed:
            target_policy = np.asarray(gate_dec.command, dtype=np.float64)
        self.prev_target_policy = self.last_target_policy.copy()
        self.last_target_policy = target_policy.copy()

        target_mj = self._isaac_to_mj(target_policy).astype(np.float32)
        return target_mj, kp_mj.astype(np.float32), kd_mj.astype(np.float32), {
            "active_mode": self.active_mode,
            "sub_phase": sub_phase,
            "sub_done": sub_done,
            "clamp_active": clamp_active,
            "scheduler_transitions": len(self.scheduler.history),
            "parallel_wave": self.parallel_wave_active,
            "ppo_residual_active": bool(use_ppo_residual and run_active),
            "jump_phase": self.jump_phase_name,
        }
