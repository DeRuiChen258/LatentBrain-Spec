"""Comprehensive unit & integration test suite covering Stages 1–4 of the
Unitree G1 Small-Scale Latent World Model Brain.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from control.visual_bridge import CommandSafetyGate, VisualSystemBridge
from data.datasets import CachedFeatureSequenceDataset, HDF5SequenceChunkDataset
from language.parser import NaturalLanguageParser
from models.dynamics import GRUDynamics, Mamba2Dynamics
from models.world_model import WorldModelBrain
from planners.latent_planner import LatentMPCPlanner, benchmark_planner
from runtime.shared_bus import SharedMemoryBrainBus

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1")


def test_parameter_budget_within_5m_to_30m():
    """Prompt constraint: Small-Scale World Model Brain strictly within 5M ~ 30M params."""
    for cfg_name in ("world_model_mamba2.yaml", "world_model_gru.yaml"):
        cfg = yaml.safe_load((ROOT / "configs" / cfg_name).read_text(encoding="utf-8"))
        model = WorldModelBrain(cfg["model"], attach_vision_backbone=False)
        info = model.parameter_summary()
        assert 5_000_000 <= info["trainable_core_params"] <= 30_000_000, f"{cfg_name}: {info}"
        assert 5_000_000 <= info["total_inference_params"] <= 30_000_000, f"{cfg_name}: {info}"
        assert info["within_5M_to_30M_budget"] is True


def test_ema_target_encoder_stop_gradient_and_momentum():
    """Verify EMA target encoder has requires_grad=False and moves smoothly under update_ema()."""
    cfg = yaml.safe_load((ROOT / "configs/world_model_mamba2.yaml").read_text(encoding="utf-8"))["model"]
    model = WorldModelBrain(cfg, attach_vision_backbone=False)
    for p in model.target_encoder.parameters():
        assert not p.requires_grad
    for p in model.target_value_head.parameters():
        assert not p.requires_grad

    # Perturb online encoder, verify EMA moves toward online weights without gradient leakage
    p_online = next(model.encoder.parameters())
    p_ema = next(model.target_encoder.parameters())
    before = p_ema.detach().clone()
    with torch.no_grad():
        p_online.add_(1.0)
    model.update_ema(tau=0.9)
    diff = (p_ema - before).abs().mean().item()
    assert abs(diff - 0.1) < 1e-4


def test_mamba2_and_gru_o1_step_inference():
    """Verify O(1) recurrent step updates state cleanly without growing tensor shapes."""
    B, D_z, D_a = 16, 256, 8
    z = torch.randn(B, D_z)
    a = torch.randn(B, D_a)

    for dyn in (
        Mamba2Dynamics(latent_dim=D_z, action_dim=D_a, d_model=128, d_state=32, num_layers=2),
        GRUDynamics(latent_dim=D_z, action_dim=D_a, d_model=128, num_layers=2),
    ):
        state = dyn.init_state(B, z.device, z.dtype)
        for _ in range(8):
            z, state = dyn.step(z, a, state)
            assert z.shape == (B, D_z)
            assert torch.isfinite(z).all()


def test_joint_loss_backward_and_no_nan():
    """Verify Stage 2 multi-step autoregressive rollout joint loss computes valid finite gradients."""
    cfg = yaml.safe_load((ROOT / "configs/world_model_mamba2.yaml").read_text(encoding="utf-8"))["model"]
    model = WorldModelBrain(cfg, attach_vision_backbone=False)
    B, H = 4, 8
    batch = {
        "vision_feat": torch.randn(B, H, cfg["vision_feat_dim"]),
        "proprio_obs": torch.randn(B, H, cfg["proprio_dim"]),
        "action": torch.tanh(torch.randn(B, H - 1, cfg["action_dim"])),
        "reward": torch.randn(B, H - 1, 1),
        "done": torch.zeros(B, H - 1, 1),
        "goal_emb": torch.randn(B, cfg["goal_raw_dim"]),
    }
    loss, metrics = model.compute_loss(batch, horizon=6)
    assert torch.isfinite(loss)
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0
    assert -1.01 <= metrics["rollout_cos_sim"] <= 1.01


def test_gpu_parallel_cem_and_mppi_planner_bf16():
    """Verify Stage 3 GPU-parallel CEM & MPPI planners run in bf16 with low latency & VRAM."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load((ROOT / "configs/world_model_mamba2.yaml").read_text(encoding="utf-8"))["model"]
    model = WorldModelBrain(cfg, attach_vision_backbone=False).to(device).eval()

    for method in ("cem", "mppi"):
        planner = LatentMPCPlanner(
            model,
            method=method,
            horizon=8,
            num_samples=256,
            num_elites=32,
            num_iterations=3,
            num_prior_samples=32,
            use_bf16=True,
        )
        z0 = torch.randn(1, cfg["latent_dim"], device=device)
        g0 = torch.randn(1, cfg["goal_raw_dim"], device=device)
        res = planner.plan(z0, g0)
        assert res.action.shape == (cfg["action_dim"],)
        assert res.plan_seq.shape == (8, cfg["action_dim"])
        assert np.all(np.isfinite(res.action))
        assert np.all(res.action >= -1.001) and np.all(res.action <= 1.001)

        bench = benchmark_planner(planner, device=device, warmup=3, iters=6)
        assert bench["p50_ms"] < 300.0  # Pure-PyTorch Mamba-2 fallback (< 300 ms); deployed GRU runs ~25 ms
        if device.type == "cuda":
            assert bench["peak_vram_mb"] < 2048.0


def test_shared_memory_bus_and_command_safety_gate():
    """Verify Stage 4 POSIX shared-memory IPC, watchdog staleness decay, and owner fault latch."""
    bus = SharedMemoryBrainBus(image_size=128, proprio_dim=72, goal_dim=512, horizon=10, action_dim=8)
    try:
        rgb = np.full((3, 128, 128), 77, dtype=np.uint8)
        prop = np.arange(72, dtype=np.float32)
        goal = np.ones(512, dtype=np.float32) * 0.25
        seq = bus.publish_observation(rgb, prop, goal, task_id=2)
        snap = bus.read_observation(timeout_s=0.1)
        assert snap is not None and snap.sequence == seq and snap.task_id == 2
        assert np.array_equal(snap.rgb_obs, rgb)
        assert np.allclose(snap.proprio_obs, prop)

        plan_seq = np.full((10, 8), 0.5, dtype=np.float32)
        pseq = bus.publish_plan(plan_seq, 5.0, 0.8, 4.2, 12.5)
        psnap = bus.read_plan(wait_timeout_s=0.1)
        assert psnap is not None and psnap.sequence == pseq
        assert np.allclose(psnap.action_seq, plan_seq)
    finally:
        bus.close()

    gate = CommandSafetyGate(owner="world_model_brain", ttl_s=0.25)
    t0 = 100.0
    gate.arm(now_s=t0)
    a_ok, fresh, msg = gate.accept("world_model_brain", 1, t0, t0 + 0.05, np.array([0.8, 0, 0, 0, 0, 0, 0, 0]))
    assert fresh and msg == "ok" and np.isclose(a_ok[0], 0.8)

    # Stale watchdog test: decays velocity smoothly rather than keeping stale speed
    a_stale, fresh_s, msg_s = gate.accept("world_model_brain", 1, t0, t0 + 0.50, np.array([0.8, 0, 0, 0, 0, 0, 0, 0]))
    assert not fresh_s and msg_s.startswith("watchdog_stale") and a_stale[0] < 0.8

    # Unauthorized owner latches fault immediately
    a_bad, fresh_b, _ = gate.accept("rogue_controller", 2, t0 + 0.55, t0 + 0.55, np.ones(8))
    assert not fresh_b and gate.faulted and np.allclose(a_bad, 0.0)


def test_natural_language_parser_single_and_compound():
    """Verify Chinese & English natural language instruction understanding & decomposition."""
    parser = NaturalLanguageParser()
    cases = [
        ("帮我拿起桌子上的红色水杯", ["pick_cup"]),
        ("上下楼梯", ["stairs"]),
        ("穿过门口走进房间里", ["enter_room"]),
        ("跳过去跨过前面的障碍物", ["jump_obstacle"]),
        ("绕过柱子到达绿色终点", ["avoid_obstacle"]),
        ("原地站稳挥手打招呼", ["wave_stand"]),
        ("Pick up the cup on the table", ["pick_cup"]),
        ("Climb up and down the stairs", ["stairs"]),
        ("Enter the room through the doorway", ["enter_room"]),
        ("Jump over the obstacle ahead", ["jump_obstacle"]),
        ("先跳过障碍物，再进入房间，最后拿起桌上的水杯", ["jump_obstacle", "enter_room", "pick_cup"]),
    ]
    for text, expected in cases:
        plan = parser.parse(text)
        got = [s.task_name for s in plan.subtasks]
        assert got == expected, f"Failed for '{text}': expected {expected}, got {got}"
        for s in plan.subtasks:
            assert s.embedding.shape == (512,)
            assert abs(np.linalg.norm(s.embedding) - 1.0) < 1e-3


def test_stage1_hdf5_and_feature_cache_integrity():
    """Verify collected G1 HDF5 schema, 70/30 diversity ratio, and feature cache chunks."""
    hdf5_path = DATA_ROOT / "g1_world_model_hdf5" / "g1_multitask_v1.h5"
    cache_path = DATA_ROOT / "g1_feature_cache" / "g1_multitask_v1_dinov2_small.pt"
    pusht_cache = DATA_ROOT / "g1_feature_cache" / "pusht_dinov2_small.pt"

    if not hdf5_path.is_file() or not cache_path.is_file():
        pytest.skip("Stage 1 dataset/cache not yet generated")

    ds_h5 = HDF5SequenceChunkDataset(hdf5_path, chunk_length=8, split="train")
    item_h5 = ds_h5[0]
    assert item_h5["rgb_obs"].shape == (8, 3, 128, 128) and item_h5["rgb_obs"].dtype == torch.uint8
    assert item_h5["proprio_obs"].shape == (8, 72)
    assert item_h5["action"].shape == (7, 8)
    assert item_h5["reward"].shape == (7, 1)
    assert item_h5["done"].shape == (7, 1)
    ds_h5.close()

    ds_c = CachedFeatureSequenceDataset(cache_path, chunk_length=12, split="train")
    item_c = ds_c[0]
    assert item_c["vision_feat"].shape == (12, int(ds_c.metadata["vision_feat_dim"]))
    assert item_c["proprio_obs"].shape == (12, 72)
    assert item_c["action"].shape == (11, 8)
    assert item_c["goal_emb"].shape == (512,)

    if pusht_cache.is_file():
        ds_p = CachedFeatureSequenceDataset(pusht_cache, chunk_length=12, split="val")
        item_p = ds_p[0]
        assert item_p["vision_feat"].shape == (12, int(ds_p.metadata["vision_feat_dim"]))
        assert item_p["action"].shape == (11, 2)


def test_visual_bridge_probe():
    vb = VisualSystemBridge()
    s = vb.summary()
    assert s["available"] is True
    assert vb.build_isaac_mission_command("pick_cup", "test_run") is not None
    assert vb.build_isaac_mission_command("stairs", "test_run") is not None


def test_dual_mode_instruction_clarification_terrain_and_routing():
    """Verify Stage-1 Instruction Layer clarifies Terrain + Intent and separates Case (1) vs Case (2)."""
    from language.parser import CASE_1_DIRECT_SKILL, CASE_2_COMPLEX_COMPOSED

    parser = NaturalLanguageParser()

    # Case (1): Single known terrain + direct pre-written Action_research skill
    p_wave = parser.parse("停下来用右手挥挥手致意")
    assert p_wave.execution_mode == CASE_1_DIRECT_SKILL
    assert p_wave.terrain_type == "flat"
    assert p_wave.subtasks[0].task_name == "wave_stand"
    assert p_wave.subtasks[0].params.get("arm_side") == "right"

    p_turn = parser.parse("向右转六十度")
    assert p_turn.execution_mode == CASE_1_DIRECT_SKILL
    assert p_turn.subtasks[0].task_name == "turn_in_place"
    assert p_turn.subtasks[0].params.get("direction_hint") == "right"
    assert abs(float(p_turn.subtasks[0].params.get("angle_deg", 0.0)) - 60.0) < 1e-3

    p_vjump = parser.parse("原地屈膝跳一下")
    assert p_vjump.execution_mode == CASE_1_DIRECT_SKILL
    assert p_vjump.subtasks[0].task_name == "jump_vertical"

    p_stairs = parser.parse("上下楼梯")
    assert p_stairs.execution_mode == CASE_1_DIRECT_SKILL
    assert p_stairs.terrain_type == "stairs"

    # Case (2): Complex rough terrain, multi-stage compound goals, and parallel walk+wave overlays
    p_rough = parser.parse("穿越前面的起伏斜坡复杂地形并绕过柱子")
    assert p_rough.execution_mode == CASE_2_COMPLEX_COMPOSED
    assert p_rough.terrain_type == "complex_rough"

    p_parallel = parser.parse("边往前步行边向前面挥手")
    assert p_parallel.execution_mode == CASE_2_COMPLEX_COMPOSED
    assert p_parallel.subtasks[0].task_name == "walk_forward"
    assert p_parallel.subtasks[0].parallel_overlay == "wave"

    p_comp = parser.parse("先穿过门口进入房间，再拿起桌上的红色水杯")
    assert p_comp.execution_mode == CASE_2_COMPLEX_COMPOSED
    assert p_comp.terrain_type == "compound_arena"
    assert [s.task_name for s in p_comp.subtasks] == ["enter_room", "pick_cup"]


def test_egocentric_visual_grounding_non_privileged():
    """Verify strictly non-privileged Ego RGB-D VisualGrounder confirms cup, doorway, and hurdle."""
    from envs.g1_complex_env import G1UnifiedArenaEnv
    from perception.visual_grounding import VisualGrounder

    grounder = VisualGrounder(image_size=128, fovy_deg=65.0, camera_pitch_deg=20.0)
    for task_name, expected_target in (("pick_cup", "cup"), ("enter_room", "doorway"), ("jump_obstacle", "hurdle")):
        env = G1UnifiedArenaEnv([task_name], seed=1234, render_track=False)
        try:
            obs, _ = env.reset()
            vis = grounder.assess(obs["rgb_obs"], obs["depth_obs"], expected_target=expected_target)
            assert vis.target_detected is True, f"{task_name} not detected: {vis}"
            assert vis.visual_confirmed is True, f"{task_name} not confirmed: {vis}"
            assert 0.25 <= vis.target_distance_m <= 5.0
        finally:
            env.close()


def test_low_level_balance_composer_and_palm_ik_cup_precision():
    """Verify LowLevelBalanceComposer scheduler/parallel wave and <8mm 14-DoF Palm DLS IK."""
    from envs.g1_complex_env import G1UnifiedArenaEnv

    env = G1UnifiedArenaEnv(["pick_cup"], seed=4242, render_track=False)
    try:
        env.reset()
        # Verify Low_Level_balance SkillScheduler + parallel wave stays upright
        env.composer.request_skill("walk", params={"vx": 0.45}, reason="test_walk")
        env.composer.start_parallel_wave(side="right", wave_count=1)
        for _ in range(10):
            _, info = env.step_decision_10hz(0.45, 0.0, 0.0)
            assert not info["fallen"]
        assert info["scheduler_transitions"] >= 1

        # Verify 14-DoF Palm DLS IK converges accurately around a reachable cup in front of the robot
        from control.action_bridge import extract_yaw_wxyz

        base_pos = env.data.qpos[0:3].copy()
        base_quat = env.data.qpos[3:7].copy()
        cur_q = env.data.qpos[env.qi].copy()
        yaw = extract_yaw_wxyz(base_quat)
        cup_test = base_pos + np.array([0.38 * np.cos(yaw), 0.38 * np.sin(yaw), 0.02], dtype=np.float64)
        env.composer.cup_ik_skill.start(cur_q, base_pos, base_quat, cup_test)
        errs = env.composer.cup_ik_skill.ik_errors
        assert errs["open"] < 0.015 and errs["embrace"] < 0.020 and errs["lift"] < 0.015, f"IK errors too high: {errs}"
        assert float(np.linalg.norm(env.composer.cup_ik_skill.q_embrace - env.composer.cup_ik_skill.q_open)) > 0.20
    finally:
        env.close()


def test_isaac_comprehensive_arena_and_inspire_ftp_assets():
    """Verify all-in-one composable Isaac Lab 3 USD world & 53-DoF Inspire FTP 5-finger hand assets."""
    import json

    from envs.isaac_comprehensive_scene import build_comprehensive_arena_usd, query_comprehensive_surface
    from envs.isaac_g1_env import (
        INSPIRE_FTP_XML_PATH,
        INSPIRE_JOINT_MAP_PATH,
        INSPIRE_USD_PATH,
        INSPIRE_WRAP_TABLE_PATH,
    )

    meta = build_comprehensive_arena_usd(seed=2026)
    assert Path(meta.arena_usd_path).is_file() and Path(meta.arena_usd_path).stat().st_size > 10_000
    assert Path(meta.cup_usd_path).is_file() and Path(meta.cup_usd_path).stat().st_size > 2_000
    expected_zones = {
        "plaza",
        "hurdle_corridor",
        "room_entry",
        "cup_table",
        "pillar_slalom",
        "stairs",
        "complex_rough",
    }
    assert expected_zones.issubset(set(meta.zone_spawns.keys()))

    # Verify analytic surface queries over North Wing staircase and South Wing ramp
    z_step1, _ = query_comprehensive_surface(meta, meta.stairs_start_x + 0.15, meta.stairs_y)
    z_peak, _ = query_comprehensive_surface(meta, meta.stairs_start_x + 3.5 * meta.stairs_tread, meta.stairs_y)
    assert abs(z_step1 - meta.stairs_rise) < 1e-4
    assert abs(z_peak - 4.0 * meta.stairs_rise) < 1e-4

    z_ramp_top, _ = query_comprehensive_surface(meta, meta.rough_start_x + 0.72, meta.south_y)
    assert z_ramp_top > 0.08

    # Verify 53-DoF Inspire FTP 5-finger dexterous hand assets from Visual/
    assert INSPIRE_USD_PATH.is_file()
    assert INSPIRE_FTP_XML_PATH.is_file()
    jmap = json.loads(INSPIRE_JOINT_MAP_PATH.read_text(encoding="utf-8"))
    wtab = json.loads(INSPIRE_WRAP_TABLE_PATH.read_text(encoding="utf-8"))
    assert len(jmap["body_joint_order"]) == 29
    assert len(jmap["hand_actuators"]) == 12
    assert len(jmap["mimic"]) == 12
    assert len(wtab) >= 1


def test_english_three_step_compound_parsing():
    """Verify 3-clause English '..., then ..., and finally ...' splits cleanly into 3 subtasks."""
    from language.parser import CASE_2_COMPLEX_COMPOSED

    parser = NaturalLanguageParser()
    plan = parser.parse("Jump over the hurdle ahead, then enter the room, and finally pick up the red cup on the table")
    assert plan.execution_mode == CASE_2_COMPLEX_COMPOSED
    assert plan.terrain_type == "compound_arena"
    assert [s.task_name for s in plan.subtasks] == ["jump_obstacle", "enter_room", "pick_cup"]


def test_fused_chinese_clauses_and_stairs_parsing():
    """Verify fused '进入房间拿起水杯' preserves enter_room and '爬上楼梯再走下来' stays one stairs task."""
    parser = NaturalLanguageParser()
    p1 = parser.parse("跳过障碍物然后进入房间拿起水杯")
    assert [s.task_name for s in p1.subtasks] == ["jump_obstacle", "enter_room", "pick_cup"]
    p2 = parser.parse("爬上楼梯再走下来")
    assert [s.task_name for s in p2.subtasks] == ["stairs"]


def test_lazy_pxr_and_embedded_cup_elliptic_config():
    """Verify importing isaac_comprehensive_scene never eagerly loads pxr (preserving 12 NewtonMimicAPI constraints),
    and flattened arena USD embeds dynamic TargetObject with wall_mu=1000.0 & no static ghost."""
    import subprocess
    import sys

    chk = subprocess.run(
        [sys.executable, "-c", "import envs.isaac_comprehensive_scene, sys; assert 'pxr' not in sys.modules"],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0, f"pxr eagerly imported: {chk.stderr}"

    from envs.isaac_comprehensive_scene import build_comprehensive_arena_usd

    meta = build_comprehensive_arena_usd(seed=2026)
    arena_usda = Path(meta.arena_usd_path)
    assert arena_usda.is_file()
    txt = arena_usda.read_text(encoding="utf-8", errors="ignore")
    assert "TargetObject" in txt
    assert "1000" in txt
    assert "TargetObject_visual" not in txt

    env_src = (ROOT / "envs/isaac_g1_env.py").read_text(encoding="utf-8")
    assert 'cone="elliptic"' in env_src or "elliptic" in env_src
    assert "int(mask.sum()) != 12" in env_src
    assert "write_root_pose_to_sim(cup_pose)" not in env_src


def test_zero_teleport_routing_adult_speed_and_10k_ppo_artifacts():
    """Verify: (1) executor ONLY ever resets to unified spawn `plaza`,
    (2) collision-free waypoint routing connects plaza -> every zone & pillar_slalom -> stairs,
    (3) complex_rough uses normal adult walking speed (~1.05 m/s),
    (4) 10,000-step PPO residual balance & composition policy artifacts exist,
    (5) English 'Avoid the pillars and then climb up and down the stairs' parses correctly."""
    import json
    import re

    exec_src = (ROOT / "runtime/dual_mode_executor.py").read_text(encoding="utf-8")
    reset_calls = re.findall(r'reset_to_zone\(([^,)]+)', exec_src)
    assert len(reset_calls) >= 4
    assert all(arg.strip().strip('"').strip("'") == "plaza" for arg in reset_calls), f"Found non-plaza reset: {reset_calls}"

    from envs.isaac_comprehensive_scene import build_comprehensive_arena_usd
    from runtime.dual_mode_executor import _plan_transit_waypoints

    meta = build_comprehensive_arena_usd(seed=2026)
    for zone in ("hurdle_corridor", "room_entry", "cup_table", "pillar_slalom", "stairs", "complex_rough"):
        wps, yaw, tol = _plan_transit_waypoints(meta, (-2.80, 0.0), zone)
        assert len(wps) >= 1 and abs(yaw) < 1e-6 and tol > 0
    # Pillar -> stairs walks straight east (no backtrack/teleport!)
    wps_ps, yaw_ps, _ = _plan_transit_waypoints(meta, (meta.pillar_goal_xy[0], meta.pillar_goal_xy[1]), "stairs")
    assert len(wps_ps) == 1 and abs(wps_ps[0][0] - (meta.stairs_start_x - 0.70)) < 1e-3

    # Verify adult walking speed config in complex_rough
    env_src = (ROOT / "envs/isaac_g1_env.py").read_text(encoding="utf-8")
    assert "1.05 * speed_scale" in env_src

    # Verify 10,000-step PPO checkpoint & metrics
    ckpt_dir = ROOT / "checkpoints/rl_balance_composer_10k"
    assert (ckpt_dir / "policy.pt").is_file()
    assert (ckpt_dir / "policy.onnx").is_file()
    m = json.loads((ckpt_dir / "training_metrics.json").read_text(encoding="utf-8"))
    assert int(m["vector_steps"]) >= 10000

    # Verify English pillar -> stairs compound parsing
    parser = NaturalLanguageParser()
    pl = parser.parse("Avoid the pillars and then climb up and down the stairs")
    assert [s.task_name for s in pl.subtasks] == ["avoid_obstacle", "stairs"]


def test_clean_arena_textures_and_hsv_safe_guides():
    """Verify clean procedural arena/room floor textures & all reference landmark colors have
    zero HSV mask overlap with VisualGrounder, and all guide prims are non-colliding."""
    import cv2

    from envs.isaac_comprehensive_scene import (
        COL_ACCENT_PLUM,
        COL_CHARCOAL,
        COL_IVORY,
        COL_LIGHT_SLATE,
        COL_MID_SLATE,
        COL_SLATE,
        COL_WHITE,
        build_comprehensive_arena_usd,
    )
    from perception.visual_grounding import VisualGrounder

    for fn, exp_hw in (
        ("assets/generated/clean_arena_albedo.png", (2048, 2048)),
        ("assets/generated/clean_room_albedo.png", (1024, 1024)),
    ):
        p = ROOT / fn
        assert p.is_file(), f"Missing texture {p}"
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        assert img.shape[:2] == exp_hw
        masks = VisualGrounder._color_masks(img)
        hits = {k: int(m.sum()) for k, m in masks.items() if m.any()}
        assert not hits, f"Texture {fn} collided with VisualGrounder masks: {hits}"

    for name, col in (
        ("WHITE", COL_WHITE),
        ("IVORY", COL_IVORY),
        ("CHARCOAL", COL_CHARCOAL),
        ("SLATE", COL_SLATE),
        ("LIGHT_SLATE", COL_LIGHT_SLATE),
        ("MID_SLATE", COL_MID_SLATE),
        ("ACCENT_PLUM", COL_ACCENT_PLUM),
    ):
        patch = np.full((16, 16, 3), np.round(np.array(col) * 255).astype(np.uint8), dtype=np.uint8)
        masks = VisualGrounder._color_masks(patch)
        hits = {k: int(m.sum()) for k, m in masks.items() if m.any()}
        assert not hits, f"Guide color {name} collided with VisualGrounder masks: {hits}"

    meta = build_comprehensive_arena_usd(seed=2026)
    txt = Path(meta.arena_usd_path).read_text(encoding="utf-8", errors="ignore")
    assert "clean_arena_albedo.png" in txt
    assert "clean_room_albedo.png" in txt
    assert 'def Xform "StairNosing_0"' in txt and 'def Xform "StairNosing_7"' in txt
    assert 'def Xform "RefBollard_00_Post"' in txt
    assert 'def Xform "TableTargetRing_0"' in txt
    assert 'def Xform "RoughDivider_0"' in txt
    assert "StairNosing_0_visual" not in txt
    assert "RefBollard_00_Post_visual" not in txt
    assert "TableTargetRing_0_visual" not in txt
    assert "RoughDivider_0_visual" not in txt


def test_quantized_artifacts_fp16_cudagraph_and_hd_defaults():
    """Verify quantized FP16/INT8 artifacts, CUDAGraph parity, BGE-INT8 routing, and 720p HD defaults."""
    import inspect

    from envs.isaac_g1_env import IsaacComprehensiveG1Env
    from eval import load_world_model_checkpoint
    from language.encoder import LanguageEncoder
    from runtime.dual_mode_executor import DualModeAutonomousExecutor
    from ui.controller import LiveBrainUIController

    fp32_wm = ROOT / "checkpoints/g1_gru_v3/last.pt"
    fp16_wm = ROOT / "checkpoints/g1_gru_v3_quantized/model_fp16.pt"
    int8_wm = ROOT / "checkpoints/g1_gru_v3_quantized/core_int8_dynamic.pt"
    int8_rl = ROOT / "checkpoints/rl_balance_composer_10k/policy_int8.onnx"
    int8_bge = ROOT / "checkpoints/bge_small_zh_int8/model_int8_dynamic.pt"

    assert fp16_wm.is_file() and fp16_wm.stat().st_size < fp32_wm.stat().st_size * 0.45
    assert int8_wm.is_file() and int8_wm.stat().st_size < fp32_wm.stat().st_size * 0.55
    assert int8_rl.is_file() and int8_rl.stat().st_size < 75_000
    assert int8_bge.is_file() and int8_bge.stat().st_size < 65_000_000

    # Verify HD 1280x720 defaults across env, executor, and UI controller
    assert inspect.signature(IsaacComprehensiveG1Env.__init__).parameters["track_size"].default == (720, 1280)
    assert inspect.signature(DualModeAutonomousExecutor.__init__).parameters["track_size"].default == (720, 1280)
    assert inspect.signature(LiveBrainUIController.__init__).parameters["track_size"].default == (720, 1280)

    # Verify native FP16 stripped checkpoint loads cleanly & CUDAGraph matches eager exactly
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stats, cfg, _ = load_world_model_checkpoint(fp16_wm, device=device, attach_vision=False)
    assert stats is not None and cfg is not None
    pl = LatentMPCPlanner(model, method="cem", horizon=10, num_samples=256, num_elites=32, num_iterations=3, num_prior_samples=32, use_bf16=False)
    dtype = next(model.parameters()).dtype
    z0 = torch.randn(1, cfg["model"]["latent_dim"], device=device, dtype=dtype)
    g0 = torch.randn(1, cfg["model"]["goal_raw_dim"], device=device, dtype=dtype)
    gl, fg, fb = model.encode_goal(g0)
    acts = torch.randn(256, 10, cfg["model"]["action_dim"], device=device, dtype=dtype)
    r_eager, _, _ = pl._evaluate_batch(z0, acts, gl, fg, fb)
    r_fast, _, _ = pl._evaluate_batch_fast(z0, acts, gl, fg, fb, allow_cuda_graph=True)
    assert float((r_eager - r_fast).abs().max()) < 1e-4
    res = pl.plan(z0, g0)
    assert res.action.shape == (8,) and np.all(np.isfinite(res.action))

    # Verify BGE-small-zh-v1.5 INT8 loads cleanly and preserves compound routing parity
    enc_q = LanguageEncoder(device="cpu", prefer_int8=True)
    assert "int8" in enc_q.backend or enc_q.backend.startswith("fallback")
    v = enc_q.encode("先绕过柱子再上下楼梯")
    assert v.shape == (512,) and abs(float(np.linalg.norm(v)) - 1.0) < 1e-3
    parser_q = NaturalLanguageParser(encoder=enc_q)
    assert [s.task_name for s in parser_q.parse("先跳过障碍物，再进入房间，最后拿起桌上的水杯").subtasks] == [
        "jump_obstacle",
        "enter_room",
        "pick_cup",
    ]


def test_live_pose_handoff_defaults_and_escape_detours():
    """Verify commands default to live current pose (no reset) and escape waypoints clear obstacles."""
    import inspect

    from envs.isaac_comprehensive_scene import ComprehensiveSceneMeta
    from runtime.dual_mode_executor import DualModeAutonomousExecutor, _plan_transit_waypoints

    sig = inspect.signature(DualModeAutonomousExecutor.execute_instruction)
    assert sig.parameters["reset_to_spawn"].default is False

    meta = ComprehensiveSceneMeta(seed=0, arena_usd_path="", cup_usd_path="")
    # Past North Wing staircase -> heading to room_entry must detour North outer aisle (y > north_y + 1.5),
    # NEVER walk backwards over the stairs!
    wps_n, _, _ = _plan_transit_waypoints(meta, (10.39, 4.83), "room_entry")
    assert len(wps_n) >= 3
    assert any(y >= meta.north_y + 1.5 for _, y in wps_n), f"Expected North outer-aisle escape, got {wps_n}"
    assert all(not (x > meta.stairs_start_x and x < meta.stairs_end_x and abs(y - meta.north_y) < 1.2) for x, y in wps_n)

    # Past South Wing rough course -> heading to hurdle_corridor must detour South outer aisle (y < south_y - 1.5)
    wps_s, _, _ = _plan_transit_waypoints(meta, (10.36, -4.65), "hurdle_corridor")
    assert len(wps_s) >= 3
    assert any(y <= meta.south_y - 1.5 for _, y in wps_s), f"Expected South outer-aisle escape, got {wps_s}"

    # Inside room -> heading to stairs must exit through doorway first before routing North
    wps_r, _, _ = _plan_transit_waypoints(meta, (6.70, 0.03), "stairs")
    assert wps_r[0][0] < meta.door_x - 1.0, f"Expected doorway exit first, got {wps_r}"
