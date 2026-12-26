#!/usr/bin/env python3
"""Natural Language Interactive & CLI Entry Point for the Unitree G1 Dual-Mode Brain.

Pipeline:
  Instruction Clarification (Terrain + Intent/Goals + Mode 1 vs Mode 2)
    -> Egocentric RGB-D Visual Perception Confirmation Gate
    -> Case (1): Direct call to verified Action_research controllers
    -> Case (2): Low_Level_balance Skill Composition + World Model Brain
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from runtime.dual_mode_executor import DualModeAutonomousExecutor, ExecutionReport

DEMO_INSTRUCTIONS = [
    ("case1_wave", "原地站稳并挥手打招呼"),
    ("case1_jump_vertical", "原地屈膝跳一下"),
    ("case1_pick_cup", "拿起桌上的红色水杯"),
    ("case1_stairs", "走上楼梯并安全下楼"),
    ("case1_enter_room", "穿过门口进入前面的房间"),
    ("case1_jump_obstacle", "跳过前面的栏杆障碍"),
    ("case1_avoid_obstacle", "绕过前方柱子到达绿色目标点"),
    ("case2_complex_rough", "在斜坡和凹凸不平的复杂地形上走过去绕过柱子"),
    ("case2_parallel_walk_wave", "一边往前走一边挥手打招呼"),
    ("case2_compound_room_cup", "先穿过门口进入房间，再拿起桌上的红色水杯"),
    ("case2_compound_hurdle_room_cup", "先跳过前面的栏杆障碍，再穿过门口进入房间，最后拿起桌上的红色水杯"),
]


def print_report(rep: ExecutionReport) -> None:
    print("\n================ Unitree G1 Dual-Mode Execution Report ================", flush=True)
    print(f"Instruction      : {rep.instruction}", flush=True)
    print(f"Clarified Terrain: {rep.terrain_type}", flush=True)
    print(f"Execution Mode   : {rep.execution_mode}", flush=True)
    print(f"Mode Reason      : {rep.mode_reason}", flush=True)
    print(f"Subtasks         : {rep.subtasks}", flush=True)
    print(f"Visual Confirmed : {rep.visual_confirmed} ({rep.visual_summary})", flush=True)
    print(
        f"Outcome          : success={rep.success} | fallen={rep.fallen} | coll={rep.collision_count} "
        f"| sim={rep.sim_time_s:.2f}s | wall={rep.wall_time_s:.1f}s | WM_p50={rep.planner_p50_ms:.1f}ms",
        flush=True,
    )
    print(f"Metrics          : {rep.metrics}", flush=True)
    if rep.video_path:
        print(f"Video            : {rep.video_path}", flush=True)
    if rep.storyboard_path:
        print(f"Storyboard       : {rep.storyboard_path}", flush=True)
    print("========================================================================\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/g1_gru_v3/last.pt"))
    parser.add_argument("--instruction", type=str, default=None, help="Single natural language command")
    parser.add_argument("--run-all-demos", action="store_true", help="Run all Case 1 + Case 2 demos")
    parser.add_argument("--method", choices=["cem", "mppi"], default="cem")
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--record", action="store_true", help="Save dual-view HUD MP4 videos & storyboards")
    parser.add_argument("--output-dir", type=Path, default=Path("results/runs/nl_eval"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    executor = DualModeAutonomousExecutor(
        checkpoint_path=args.checkpoint,
        device=args.device,
        planner_method=args.method,
        num_samples=args.num_samples,
        horizon=args.horizon,
    )
    print(f"[brain] Loaded checkpoint={args.checkpoint} | params={executor.model.parameter_summary()}", flush=True)

    if args.run_all_demos:
        results = []
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for idx, (tag, inst) in enumerate(DEMO_INSTRUCTIONS):
            rec_dir = args.output_dir if args.record else None
            rep = executor.execute_instruction(inst, seed=args.seed + idx * 17, record_dir=rec_dir, record_tag=tag)
            print_report(rep)
            results.append(asdict(rep))
        summary_path = args.output_dir / "dual_mode_suite_summary.json"
        summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        passed = sum(1 for r in results if r["success"])
        print(f"[suite] Isaac Lab 3 Dual-Mode Summary: {passed}/{len(results)} PASSED -> {summary_path}", flush=True)
        executor.close()
        import os
        os._exit(0 if passed == len(results) else 1)

    if args.instruction is not None:
        rec_dir = args.output_dir if args.record else None
        rep = executor.execute_instruction(args.instruction, seed=args.seed, record_dir=rec_dir, record_tag="cli_run")
        print_report(rep)
        executor.close()
        import os
        os._exit(0 if rep.success else 1)

    print("\nUnitree G1 双模式世界模型大脑已就绪！请输入自然语言指令（输入 quit 退出）：", flush=True)
    run_i = 0
    while True:
        try:
            text = input("指令> ").strip()
        except EOFError:
            break
        if not text:
            continue
        if text.lower() in {"q", "quit", "exit"}:
            break
        run_i += 1
        rec_dir = args.output_dir if args.record else None
        rep = executor.execute_instruction(text, seed=args.seed + run_i, record_dir=rec_dir, record_tag=f"repl_{run_i:02d}")
        print_report(rep)


if __name__ == "__main__":
    main()
