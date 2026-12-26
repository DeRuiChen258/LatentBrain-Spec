#!/usr/bin/env python3
"""End-to-end Isaac Lab 3 verification for:
  (1) Clean architectural floor texture & non-colliding reference guide landmarks
  (2) Quantized FP16 World Model Brain + ORT-optimized RL composer response speed
  (3) 1280x720 HD camera rendering, DomeLight+DistantLight lighting, & crisp HUD/storyboards
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.dual_mode_executor import DualModeAutonomousExecutor
from ui.controller import _encode_jpeg

OUT_DIR = ROOT / "results/runs/clarity_guides_v1"


def _save_rgb(rgb: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / "checkpoints/g1_gru_v3_quantized/model_fp16.pt"
    if not ckpt.is_file():
        ckpt = ROOT / "checkpoints/g1_gru_v3/last.pt"
    print(f"[verify] Using checkpoint: {ckpt}", flush=True)

    ex = DualModeAutonomousExecutor(
        checkpoint_path=ckpt,
        device="cuda",
        planner_method="cem",
        num_samples=256,
        horizon=10,
        num_iterations=3,
        track_size=(720, 1280),
        world_seed=2026,
    )
    try:
        env = ex.ensure_env()
        # 1) Measure HD render & JPEG encode latency
        env.reset_to_zone("plaza", randomize_pose=False)
        for _ in range(3):
            env.render_track_rgb(132.0, -18.0, 3.2, panoramic=False)
        r_ts, j_ts, e_ts = [], [], []
        for _ in range(15):
            t0 = time.perf_counter()
            img = env.render_track_rgb(132.0, -18.0, 3.2, panoramic=False)
            r_ts.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            _ = _encode_jpeg(img, quality=92)
            j_ts.append((time.perf_counter() - t1) * 1000.0)
            t2 = time.perf_counter()
            _ = env.render_ego_rgb()
            e_ts.append((time.perf_counter() - t2) * 1000.0)
        perf = {
            "track_size": [720, 1280],
            "render_track_p50_ms": round(float(np.percentile(r_ts, 50)), 2),
            "render_ego_p50_ms": round(float(np.percentile(e_ts, 50)), 2),
            "jpeg_q92_p50_ms": round(float(np.percentile(j_ts, 50)), 2),
        }
        print("[verify] HD render perf:", perf, flush=True)

        # 2) Capture panoramic & zone showcase previews (reset strictly for static showcase shots before task tests!)
        pano = env.render_track_rgb(panoramic=True)
        _save_rgb(pano, OUT_DIR / "00_panoramic_new_guides.png")
        _save_rgb(env.render_track_rgb(132.0, -18.0, 2.7, panoramic=False), OUT_DIR / "01_spawn_hub_closeup.png")

        # Save close-up previews of stairs, room+cup, and rough course via camera eye (no robot teleport!)
        import torch

        def _snap_view(name: str, eye_xyz, tgt_xyz) -> None:
            eye = torch.tensor([list(eye_xyz)], dtype=torch.float32, device=env.device)
            tgt = torch.tensor([list(tgt_xyz)], dtype=torch.float32, device=env.device)
            env.body_camera.set_world_poses_from_view(eye, tgt)
            env.sim_ctx.render()
            env.body_camera.update(0.0, force_recompute=True)
            from envs.isaac_g1_env import _tensor

            rgb = _tensor(env.body_camera.data.output["rgb"])[0].cpu().numpy()
            if rgb.shape[-1] == 4:
                rgb = rgb[:, :, :3]
            _save_rgb(np.ascontiguousarray(rgb, dtype=np.uint8), OUT_DIR / name)

        dx, dy = env.meta.door_x, env.meta.door_y
        tx, ty = env.meta.table_xy
        ny, sy = env.meta.north_y, env.meta.south_y
        _snap_view("02_north_wing_pillars_stairs.png", (0.2, ny - 4.4, 3.6), (6.4, ny, 0.4))
        _snap_view("03_center_room_and_cup.png", (dx - 2.4, dy - 3.6, 2.4), (tx - 0.6, ty, 0.45))
        _snap_view("04_south_wing_rough_course.png", (-0.8, sy - 4.2, 3.2), (5.5, sy, 0.25))

        # 3) Run real zero-teleport end-to-end tests from spawn `plaza (-2.80, 0.0)`
        cases = [
            ("05_pillar_then_stairs", "先绕过前面的柱子，再上下楼梯", 202610),
            ("06_complex_rough_adult", "在斜坡和起伏复杂地形上走过去绕过柱子", 37611),
            ("07_cup_from_spawn", "帮我拿起桌子上的红色水杯", 202655),
            ("08_hurdle_room_cup", "先跳过前面的栏杆障碍，再穿过门口进入房间，最后拿起桌上的红色水杯", 28196),
        ]
        results = []
        for tag, instr, seed in cases:
            print(f"\n[verify] Running {tag}: {instr} (seed={seed})", flush=True)
            def _cb(ev, _tag=tag):
                if int(ev["step"]) % 60 == 0 or int(ev["step"]) == 1:
                    print(f"  [{_tag}] step={ev['step']} skill={ev['stage_label']} vis={ev['vis'].visual_confirmed} WM={ev['planner_ms']:.1f}ms pos={ev['info'].get('pelvis_pos')}", flush=True)
            rep = ex.execute_instruction(
                instr,
                seed=seed,
                record_dir=OUT_DIR,
                record_tag=tag,
                on_step=_cb,
            )
            row = {
                "tag": tag,
                "instruction": instr,
                "seed": seed,
                "success": rep.success,
                "fallen": rep.fallen,
                "collision_count": rep.collision_count,
                "visual_confirmed": rep.visual_confirmed,
                "sim_time_s": round(rep.sim_time_s, 2),
                "wall_time_s": rep.wall_time_s,
                "planner_p50_ms": rep.planner_p50_ms,
                "metrics": rep.metrics,
                "storyboard_path": rep.storyboard_path,
            }
            results.append(row)
            print(f"[verify] Result {tag}: ok={rep.success} fell={rep.fallen} coll={rep.collision_count} WM={rep.planner_p50_ms}ms t={rep.sim_time_s:.1f}s", flush=True)

        summary = {
            "checkpoint": str(ckpt),
            "hd_render_perf": perf,
            "passed": sum(1 for r in results if r["success"]),
            "total": len(results),
            "results": results,
        }
        (OUT_DIR / "report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[verify] DONE: {summary['passed']}/{summary['total']} passed -> {OUT_DIR / 'report.json'}", flush=True)
    finally:
        ex.close()


if __name__ == "__main__":
    main()
