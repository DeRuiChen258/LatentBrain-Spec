#!/usr/bin/env python3
"""Generate crisp, clean, high-resolution architectural robotics-lab floor textures.

Replaces the noisy random-square collage from `Visual/assets/generated/arena_albedo.png`
with clean, calibrated, metric-grid textures stored strictly inside this workspace:
  - `assets/generated/clean_arena_albedo.png` (2048x2048 = 4m x 4m seamless tile,
    giving exact 1.0 m major concrete seams & 0.5 m subtle reference sub-grid)
  - `assets/generated/clean_room_albedo.png`  (1024x1024 matte architectural stone weave)

All tones are low-saturation neutral cool-grey/slate so they NEVER trigger any
chromatic segmentation mask in `perception/visual_grounding.py` (red cup, blue doorway,
orange obstacle/pillars, yellow takeoff strip, green goal beacon, brown stairs, teal/sage rough).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DECISION_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = DECISION_ROOT / "assets" / "generated"


def generate_clean_arena_albedo(out_path: Path, size: int = 2048, seed: int = 2026) -> Path:
    """Create a seamless 2048x2048 architectural concrete floor tile representing 4m x 4m."""
    rng = np.random.default_rng(seed)
    # Soft matte light cool-slate concrete base (BGR in OpenCV -> RGB saved)
    base = np.array([214.0, 219.0, 226.0], dtype=np.float32)
    img = np.broadcast_to(base, (size, size, 3)).copy()

    # Very gentle low-frequency architectural slab tonal variation (seamless periodic)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 2.0 * np.pi, size, endpoint=False, dtype=np.float32),
        np.linspace(0.0, 2.0 * np.pi, size, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    wave = (
        2.4 * np.sin(xx) * np.cos(yy)
        + 1.6 * np.sin(2.0 * xx + 0.7)
        + 1.4 * np.cos(2.0 * yy - 0.4)
    )
    # Subtle micro-grain so surface feels real, crisp, and matte (NOT noisy!)
    grain_lo = cv2.GaussianBlur(rng.normal(0.0, 2.6, (size // 4, size // 4)).astype(np.float32), (5, 5), 1.2)
    grain_lo = cv2.resize(grain_lo, (size, size), interpolation=cv2.INTER_CUBIC)
    grain_hi = rng.normal(0.0, 1.35, (size, size)).astype(np.float32)
    img += (wave + grain_lo + grain_hi)[:, :, None]

    # Slight alternating brightness per 1m x 1m tile (4x4 grid inside 4m x 4m texture)
    tile = size // 4
    for r in range(4):
        for c in range(4):
            delta = 4.2 if ((r + c) % 2 == 0) else -4.2
            img[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile] += delta

    # Subtle 0.5m dashed sub-grid guide ticks (helps judge robot gait & distance)
    half = tile // 2
    sub_col = np.array([196.0, 202.0, 211.0], dtype=np.float32)
    for k in range(4):
        p = k * tile + half
        img[p - 1 : p + 1, :] = 0.65 * img[p - 1 : p + 1, :] + 0.35 * sub_col
        img[:, p - 1 : p + 1] = 0.65 * img[:, p - 1 : p + 1] + 0.35 * sub_col

    # Crisp 1.0m major expansion seams + soft bevel highlight for instant metric depth clarity
    seam_col = np.array([154.0, 163.0, 175.0], dtype=np.float32)
    hi_col = np.array([232.0, 236.0, 242.0], dtype=np.float32)
    for k in range(4):
        p = k * tile
        # Horizontal seam (wrap-safe)
        for off in range(-2, 3):
            img[(p + off) % size, :] = seam_col if abs(off) <= 1 else (0.55 * seam_col + 0.45 * img[(p + off) % size, :])
        img[(p + 3) % size, :] = 0.45 * hi_col + 0.55 * img[(p + 3) % size, :]
        # Vertical seam (wrap-safe)
        for off in range(-2, 3):
            img[:, (p + off) % size] = seam_col if abs(off) <= 1 else (0.55 * seam_col + 0.45 * img[:, (p + off) % size])
        img[:, (p + 3) % size] = 0.45 * hi_col + 0.55 * img[:, (p + 3) % size]

    # Tiny crisp corner crosshair dots at every 1m intersection
    cross_col = np.array([112.0, 122.0, 136.0], dtype=np.float32)
    for r in range(4):
        for c in range(4):
            pr, pc = r * tile, c * tile
            for d in range(-12, 13):
                img[(pr + d) % size, (pc - 1) % size : (pc + 2) % size] = cross_col
                img[(pr - 1) % size : (pr + 2) % size, (pc + d) % size] = cross_col

    out_u8 = np.clip(img, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR))
    return out_path


def generate_clean_room_albedo(out_path: Path, size: int = 1024, seed: int = 2027) -> Path:
    """Create a seamless matte warm-neutral architectural tile weave for the room interior."""
    rng = np.random.default_rng(seed)
    # Neutral warm-cool stone (low saturation so zero collision with brown_wood or red_cup!)
    base = np.array([196.0, 196.0, 192.0], dtype=np.float32)
    img = np.broadcast_to(base, (size, size, 3)).copy()
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    weave = 2.0 * np.sin(xx * (2.0 * np.pi / 16.0)) + 2.0 * np.cos(yy * (2.0 * np.pi / 16.0))
    grain = rng.normal(0.0, 1.5, (size, size)).astype(np.float32)
    img += (weave + grain)[:, :, None]

    # Subtle 50cm square floor panels (4x4 inside 2m x 2m tile)
    tile = size // 4
    seam = np.array([152.0, 154.0, 152.0], dtype=np.float32)
    for k in range(4):
        p = k * tile
        img[p % size : (p + 3) % size if (p + 3) <= size else size, :] = seam
        img[:, p % size : (p + 3) % size if (p + 3) <= size else size] = seam
        delta = 2.5
        for c in range(4):
            if (k + c) % 2 == 0:
                img[k * tile : (k + 1) * tile, c * tile : (c + 1) * tile] += delta

    out_u8 = np.clip(img, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR))
    return out_path


def ensure_clean_textures() -> tuple[Path, Path]:
    arena_png = OUT_DIR / "clean_arena_albedo.png"
    room_png = OUT_DIR / "clean_room_albedo.png"
    if not arena_png.is_file():
        generate_clean_arena_albedo(arena_png)
    if not room_png.is_file():
        generate_clean_room_albedo(room_png)
    return arena_png, room_png


if __name__ == "__main__":
    p1 = generate_clean_arena_albedo(OUT_DIR / "clean_arena_albedo.png")
    p2 = generate_clean_room_albedo(OUT_DIR / "clean_room_albedo.png")
    print(f"Generated {p1} ({p1.stat().st_size // 1024} KB)")
    print(f"Generated {p2} ({p2.stat().st_size // 1024} KB)")
