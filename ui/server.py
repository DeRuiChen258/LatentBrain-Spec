#!/usr/bin/env python3
"""FastAPI + Uvicorn live console server for the Unitree G1 World Model Brain UI.

Endpoints:
  GET  /                  -> Robotics visual console HTML page
  GET  /stream/track      -> Live MJPEG 3rd-person motion viewport (center canvas)
  GET  /stream/ego        -> Live MJPEG 1st-person egocentric RGB head camera (side small window)
  GET  /api/telemetry     -> JSON telemetry snapshot (World Model latent metrics, actions, logs)
  POST /api/command       -> Submit natural-language instruction (Chinese/English, single/compound)
  POST /api/stop          -> Emergency Stop (E-STOP)
  POST /api/reset         -> Switch/reset preview scene
  POST /api/camera        -> Interactive 3rd-person camera orbit/zoom + display toggles
"""
from __future__ import annotations

import argparse
import asyncio
import atexit
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from ui.controller import LiveBrainUIController

STATIC_DIR = Path(__file__).resolve().parent / "static"


class CommandReq(BaseModel):
    instruction: str
    seed: int = 2026
    record: bool = False
    method: str = "cem"


class ResetReq(BaseModel):
    task_name: str = "enter_room"
    seed: int = 2026


class CameraReq(BaseModel):
    d_azimuth: float = 0.0
    d_elevation: float = 0.0
    d_distance: float = 0.0
    reset: bool = False
    show_ego_grid: bool | None = None
    realtime_pace: bool | None = None
    panoramic: bool | None = None


def create_app(controller: LiveBrainUIController) -> FastAPI:
    app = FastAPI(title="Unitree G1 World Model Brain Console")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(content=html)

    async def _mjpeg_generator(stream_name: str):
        last_seq = -1
        while True:
            jpg, seq = await asyncio.to_thread(controller.get_latest_frame, stream_name, last_seq, 0.35)
            if not jpg:
                await asyncio.sleep(0.02)
                continue
            last_seq = seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                + jpg
                + b"\r\n"
            )

    @app.get("/stream/track")
    async def stream_track() -> StreamingResponse:
        return StreamingResponse(
            _mjpeg_generator("track"),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/stream/ego")
    async def stream_ego() -> StreamingResponse:
        return StreamingResponse(
            _mjpeg_generator("ego"),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/telemetry")
    def api_telemetry() -> JSONResponse:
        return JSONResponse(controller.get_telemetry())

    @app.post("/api/command")
    def api_command(req: CommandReq) -> JSONResponse:
        return JSONResponse(
            controller.submit_instruction(
                instruction=req.instruction,
                seed=req.seed,
                record=req.record,
                method=req.method,
            )
        )

    @app.post("/api/stop")
    def api_stop() -> JSONResponse:
        return JSONResponse(controller.emergency_stop())

    @app.post("/api/reset")
    def api_reset(req: ResetReq) -> JSONResponse:
        return JSONResponse(controller.reset_scene(task_name=req.task_name, seed=req.seed))

    @app.post("/api/camera")
    def api_camera(req: CameraReq) -> JSONResponse:
        return JSONResponse(
            controller.update_camera(
                d_azimuth=req.d_azimuth,
                d_elevation=req.d_elevation,
                d_distance=req.d_distance,
                reset=req.reset,
                show_ego_grid=req.show_ego_grid,
                realtime_pace=req.realtime_pace,
                panoramic=req.panoramic,
            )
        )

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/g1_gru_v3_quantized/model_fp16.pt"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--method", choices=["cem", "mppi"], default="cem")
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    controller = LiveBrainUIController(
        checkpoint_path=args.checkpoint,
        device=args.device,
        planner_method=args.method,
        num_samples=args.num_samples,
        horizon=args.horizon,
    )
    atexit.register(controller.shutdown)
    app = create_app(controller)
    print(f"[ui] Unitree G1 World Model Brain Console live at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
