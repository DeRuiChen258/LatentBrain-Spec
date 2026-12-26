#!/usr/bin/env python3
"""Randomized End-to-End Natural Language Test & Video Visual Audit Suite.

Randomly samples diverse Chinese & English natural-language instructions (covering BOTH
Case 1 Direct Verified Skills and Case 2 Complex Terrain / Low_Level_balance Composition)
with randomized physics seeds and scene object positions, executes every instruction
autonomously from raw text, and saves BOTH:
  - Full dual-view MP4 videos (`<idx>_<cat>.mp4`)
  - 6-panel visual inspection storyboard PNGs (`<idx>_<cat>_storyboard.png`)
for direct human/agent visual review.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.dual_mode_executor import DualModeAutonomousExecutor

# Diverse colloquial Chinese & English instruction pools per scenario category
RANDOM_INSTRUCTION_POOLS: list[tuple[str, str, list[str]]] = [
    # --- Case (1): Direct Verified Skills ---
    ("case1_wave", "CASE_1_DIRECT_SKILL", [
        "原地站稳并挥手打招呼",
        "停下来用右手挥挥手致意",
        "Stand still and wave hello",
        "在原地用左手挥手打招呼",
    ]),
    ("case1_jump_vertical", "CASE_1_DIRECT_SKILL", [
        "原地屈膝跳一下",
        "在平地上向上跳起来",
        "Do a vertical jump in place",
    ]),
    ("case1_pick_cup", "CASE_1_DIRECT_SKILL", [
        "帮我拿起桌子上的红色水杯",
        "走到桌子前面把红色杯子端起来",
        "Pick up the red cup on the table",
        "拿起桌上的水杯",
    ]),
    ("case1_enter_room", "CASE_1_DIRECT_SKILL", [
        "穿过前面的门口进入房间",
        "从蓝门走进前面的屋子里",
        "Walk through the doorway into the room",
    ]),
    ("case1_jump_obstacle", "CASE_1_DIRECT_SKILL", [
        "走向前方障碍物并跳跃过去",
        "跳过前面的橙色栏杆障碍",
        "Jump over the hurdle ahead",
    ]),
    ("case1_avoid_obstacle", "CASE_1_DIRECT_SKILL", [
        "绕过前面的柱子到达绿色目标点",
        "避开橙色柱子蛇形走到绿色终点",
        "Avoid the pillars and reach the green goal",
    ]),
    ("case1_stairs", "CASE_1_DIRECT_SKILL", [
        "走上楼梯再安全走下来",
        "上下楼梯",
        "Climb up and down the stairs",
    ]),
    ("case1_turn", "CASE_1_DIRECT_SKILL", [
        "向右转六十度",
        "向左转弯六十度",
        "Turn left 60 degrees",
    ]),
    # --- Case (2): Complex Terrain & Low_Level_balance Skill Composition ---
    ("case2_complex_rough", "CASE_2_COMPLEX_COMPOSED", [
        "在斜坡和凹凸不平的复杂地形上走过去绕过柱子",
        "穿越前面的起伏斜坡复杂地形到达终点",
        "Traverse the complex rough slope terrain and bypass pillars",
    ]),
    ("case2_parallel_walk_wave", "CASE_2_COMPLEX_COMPOSED", [
        "一边往前走一边挥手打招呼",
        "Walk forward while waving hello",
        "边往前步行边向前面挥手",
    ]),
    ("case2_compound_room_cup", "CASE_2_COMPLEX_COMPOSED", [
        "先穿过门口进入房间，再拿起桌上的红色水杯",
        "Enter the room through the doorway and then pick up the red cup",
    ]),
    ("case2_compound_hurdle_room", "CASE_2_COMPLEX_COMPOSED", [
        "先跳过前面的栏杆障碍，再穿过门口进入房间",
        "Jump over the hurdle ahead and then enter the room",
    ]),
    ("case2_compound_hurdle_room_cup", "CASE_2_COMPLEX_COMPOSED", [
        "先跳过前面的栏杆障碍，再穿过门口进入房间，最后拿起桌上的红色水杯",
        "Jump over the hurdle ahead, then enter the room, and finally pick up the red cup on the table",
    ]),
    ("case2_compound_walk_turn_wave", "CASE_2_COMPLEX_COMPOSED", [
        "先往前走两米，再向左转六十度，最后挥手打招呼",
        "先绕过前方柱子走到目标点，然后挥手打招呼",
    ]),
    ("case2_compound_pillar_stairs", "CASE_2_COMPLEX_COMPOSED", [
        "先绕过前面的柱子，再上下楼梯",
        "先绕柱再上下楼梯",
        "Avoid the pillars and then climb up and down the stairs",
    ]),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/g1_gru_v3/last.pt"))
    parser.add_argument("--master-seed", type=int, default=202612)
    parser.add_argument("--categories", nargs="*", default=None, help="Optional subset of category tags")
    parser.add_argument("--output-dir", type=Path, default=Path("results/runs/random_visual_audit"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    rng = np.random.default_rng(args.master_seed)
    run_dir = args.output_dir / f"audit_seed{args.master_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    executor = DualModeAutonomousExecutor(
        checkpoint_path=args.checkpoint,
        device=args.device,
        planner_method="cem",
        num_samples=256,
        horizon=10,
        num_iterations=3,
    )
    # Boot persistent Isaac Lab 3 comprehensive world ONCE & capture panoramic world overview image!
    env = executor.ensure_env()
    import cv2 as _cv2
    pano = env.render_track_rgb(panoramic=True)
    pano_path = run_dir / "00_comprehensive_world_overview.png"
    _cv2.imwrite(str(pano_path), _cv2.cvtColor(pano, _cv2.COLOR_RGB2BGR))
    print(f"[audit] Isaac Lab 3 comprehensive world overview saved -> {pano_path}", flush=True)

    pool = RANDOM_INSTRUCTION_POOLS
    if args.categories:
        wanted = set(args.categories)
        pool = [item for item in pool if item[0] in wanted]

    # Shuffle order randomly so tests are genuinely randomized!
    order = rng.permutation(len(pool)).tolist()
    reports = []
    t_all0 = time.perf_counter()

    for seq_i, pool_idx in enumerate(order):
        tag, expected_mode, candidates = pool[pool_idx]
        inst = str(candidates[int(rng.integers(0, len(candidates)))])
        ep_seed = int(rng.integers(1000, 99999))
        print(f"\n[{seq_i+1}/{len(order)}] Testing {tag} (seed={ep_seed}): 「{inst}」", flush=True)
        rep = executor.execute_instruction(
            inst,
            seed=ep_seed,
            record_dir=run_dir,
            record_tag=f"{seq_i+1:02d}_{tag}_s{ep_seed}",
        )
        mode_ok = rep.execution_mode == expected_mode
        row = {
            "seq": seq_i + 1,
            "tag": tag,
            "expected_mode": expected_mode,
            "mode_match": mode_ok,
            **asdict(rep),
        }
        reports.append(row)
        print(
            f"  -> mode={rep.execution_mode} (match={mode_ok}) | terrain={rep.terrain_type} | "
            f"vis={rep.visual_confirmed} | SUCCESS={rep.success} | fall={rep.fallen} | coll={rep.collision_count} | "
            f"t={rep.sim_time_s:.1f}s | metrics={rep.metrics}",
            flush=True,
        )

    passed = sum(1 for r in reports if r["success"] and r["mode_match"] and r["visual_confirmed"])
    summary = {
        "master_seed": args.master_seed,
        "total": len(reports),
        "passed": passed,
        "pass_rate": round(passed / max(1, len(reports)), 4),
        "wall_time_s": round(time.perf_counter() - t_all0, 2),
        "output_dir": str(run_dir),
        "cases": reports,
    }
    out_json = run_dir / "audit_report.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ISAAC LAB 3 RANDOM VISUAL AUDIT COMPLETE: {passed}/{len(reports)} PASSED ({summary['pass_rate']*100:.1f}%) ===", flush=True)
    print(f"Report & videos saved to: {run_dir}", flush=True)
    executor.close()
    import os
    os._exit(0 if passed == len(reports) else 1)


if __name__ == "__main__":
    raise SystemExit(main())
