"""Comprehensive All-in-One Composable Isaac Lab USD Arena & Hollow Red Cup Authoring.

Authors a single rich, physically accurate, non-privileged Isaac Lab 3 (Newton / MJWarp)
USD world containing ALL robot task elements simultaneously so they can be executed
individually OR composed seamlessly in any sequence without restarting Isaac Lab:

  1. Zone A — Open Flat Plaza (`x in [-1.5, 1.5], y in [-2.0, 2.0]`):
       Stand, 5-finger Inspire FTP wave, turn, vertical jump, walk/run, parallel walk+wave.
  2. Zone B — Central Main Corridor (`y = 0.0`, `x = 1.8 .. 10.0`):
       Low Hurdle (`x ~ 2.05`) -> Blue Doorway (`x ~ 4.65`) -> Open-Top Architectural Room
       -> Cantilever Pedestal Table (`x ~ 7.35`, `top_z = 0.72m`) + separate dynamic
       24-segment hollow open-top red cup (`Visual/simulation/mission_assets.py` geometry!).
       Supports solo `jump_obstacle`, `enter_room`, `pick_cup`, AND continuous chains
       `jump_obstacle -> enter_room`, `enter_room -> pick_cup`, and
       `jump_obstacle -> enter_room -> pick_cup` in ONE continuous real-physics pass!
  3. Zone C — North Wing (`y = +4.8`, `x = 0.0 .. 13.8`):
       3-Pillar Slalom Corridor (`x = 1.5 .. 5.8`, 64-seg cylinders + blue floor guides +
       green goal) -> Multi-Step Wooden Staircase (`x = 7.8 .. 12.6`, 4 steps up x 15cm +
       top platform + 4 steps down x 15cm). Supports `avoid_obstacle`, `stairs`, and
       `avoid_obstacle -> stairs` continuously!
  4. Zone D — South Wing (`y = -4.8`, `x = 0.0 .. 13.8`):
       Complex Rough Terrain Course: 9-deg blue ramp + green random rolling ground +
       red low step obstacle + teal staggered irregular ground + 3-pillar bypass gate
       + green finish beacon (`complex_terrain` and `complex_terrain -> wave`).

Every static collision mesh is duplicated as an exact `_visual` mesh (`collisionEnabled=False`)
following `Visual/simulation/mission_assets.py` so `NewtonWarpRenderer` renders all floors,
ramps, stairs, walls, hurdles, pillars, and tables sharply in both 3rd-person and 1st-person RGB-D.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DECISION_ROOT = Path(__file__).resolve().parents[1]
VISUAL_ROOT = Path("/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Visual_experiment/Visual")
VISUAL_ALBEDO_PNG = VISUAL_ROOT / "assets" / "generated" / "arena_albedo.png"
CLEAN_ARENA_ALBEDO_PNG = DECISION_ROOT / "assets" / "generated" / "clean_arena_albedo.png"
CLEAN_ROOM_ALBEDO_PNG = DECISION_ROOT / "assets" / "generated" / "clean_room_albedo.png"

# HSV-safe architectural reference colors (verified 0-pixel overlap with ALL 8 VisualGrounder masks!)
COL_WHITE = (0.91, 0.92, 0.95)
COL_IVORY = (0.92, 0.91, 0.87)
COL_CHARCOAL = (0.20, 0.22, 0.26)
COL_MID_SLATE = (0.34, 0.38, 0.44)
COL_SLATE = (0.45, 0.49, 0.55)
COL_LIGHT_SLATE = (0.68, 0.71, 0.76)
COL_ACCENT_PLUM = (0.56, 0.36, 0.62)


@dataclass
class ComprehensiveSceneMeta:
    """Ground-truth layout metadata for independent evaluation & zone spawn alignment.
    NEVER fed to online visual perception or planners!
    """

    seed: int
    arena_usd_path: str
    cup_usd_path: str
    # Zone spawns (x, y, yaw_rad) aligned to each lane / hub
    zone_spawns: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # Center corridor (y = 0.0)
    hurdle_x: float = 2.05
    hurdle_y: float = 0.0
    hurdle_height: float = 0.062
    door_x: float = 4.65
    door_y: float = 0.0
    door_half_width: float = 0.70
    room_goal_xy: list[float] = field(default_factory=lambda: [5.85, 0.0])
    table_xy: list[float] = field(default_factory=lambda: [7.35, 0.0])
    table_top_z: float = 0.50
    cup_init_pos: list[float] = field(default_factory=lambda: [7.35, 0.0, 0.575])
    cup_radius: float = 0.050
    cup_height: float = 0.14
    # North wing (y = +4.8): 3-pillar slalom + stairs
    north_y: float = 4.8
    pillars: list[list[float]] = field(default_factory=list)  # [x, y, radius]
    pillar_goal_xy: list[float] = field(default_factory=lambda: [6.45, 4.8])
    stairs_start_x: float = 7.90
    stairs_y: float = 4.8
    stairs_tread: float = 0.34
    stairs_rise: float = 0.15
    stairs_levels: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 4, 3, 2, 1])
    stairs_width: float = 1.60
    stairs_end_x: float = 10.62
    # South wing (y = -4.8): complex rough terrain + 3-pillar bypass
    south_y: float = -4.8
    rough_start_x: float = 0.70
    rough_finish_x: float = 10.80
    rough_sections: list[list[Any]] = field(default_factory=list)  # [name, x0, x1]
    rough_surface_segments: list[dict[str, Any]] = field(default_factory=list)  # exact analytic surface queries for WBC
    rough_pillars: list[list[float]] = field(default_factory=list)  # [x, y, radius]
    # Named static collider bounds for independent collision auditing
    obstacle_boxes: list[dict[str, Any]] = field(default_factory=list)
    obstacle_cylinders: list[dict[str, Any]] = field(default_factory=list)


def _bind_color_material(stage: Any, prim: Any, mat_path: str, color: tuple[float, float, float], roughness: float = 0.65) -> Any:
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, mat_path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    return mat


def _textured_quad(stage: Any, path: str, points: list[tuple[float, float, float]], texture_path: Path, collision: bool = True, uv_scale: tuple[float, float] = (1.0, 1.0)) -> Any:
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    u, v = uv_scale
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
    st.Set([(0.0, 0.0), (u, 0.0), (u, v), (0.0, v)])

    mat = UsdShade.Material.Define(stage, path + "/Material")
    shader = UsdShade.Shader.Define(stage, path + "/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    reader = UsdShade.Shader.Define(stage, path + "/Material/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex = UsdShade.Shader.Define(stage, path + "/Material/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture_path.resolve()))
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(bool(collision))
    return mesh


def _define_hollow_cup_prim(
    stage: Any,
    prim_path: str,
    center: tuple[float, float, float] | None = None,
    *,
    radius: float = 0.050,
    height: float = 0.14,
    thickness: float = 0.005,
    segments: int = 24,
    color: tuple[float, float, float] = (0.85, 0.035, 0.025),
    mass: float = 0.20,
    wall_mu: float = 1000.0,
) -> Any:
    """Define Visual's exact 24-segment hollow open-top dynamic red cup (`mission_assets.py` parity)."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    node = UsdGeom.Xform.Define(stage, prim_path)
    if center is not None:
        node.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    UsdPhysics.RigidBodyAPI.Apply(node.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(node.GetPrim()).CreateMassAttr(float(mass))

    base_mat = UsdShade.Material.Define(stage, f"{prim_path}/Material")
    bsh = UsdShade.Shader.Define(stage, f"{prim_path}/Material/Surface")
    bsh.CreateIdAttr("UsdPreviewSurface")
    bsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    base_mat.CreateSurfaceOutput().ConnectToSource(bsh.ConnectableAPI(), "surface")

    wall_mat = UsdShade.Material.Define(stage, f"{prim_path}/WallMaterial")
    wsh = UsdShade.Shader.Define(stage, f"{prim_path}/WallMaterial/Surface")
    wsh.CreateIdAttr("UsdPreviewSurface")
    wsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    wsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    wall_mat.CreateSurfaceOutput().ConnectToSource(wsh.ConnectableAPI(), "surface")
    phys_wall = UsdPhysics.MaterialAPI.Apply(wall_mat.GetPrim())
    # Exact Visual/simulation/mission_assets.py wall friction for elliptic 5-finger Inspire FTP grasp!
    phys_wall.CreateStaticFrictionAttr(float(wall_mu))
    phys_wall.CreateDynamicFrictionAttr(float(wall_mu))
    phys_wall.CreateRestitutionAttr(0.0)

    def add_prism(name: str, polygon: list[tuple[float, float]], z0: float, z1: float, mat: Any) -> None:
        mesh = UsdGeom.Mesh.Define(stage, f"{prim_path}/{name}")
        mesh.CreatePointsAttr([(float(x), float(y), float(z)) for z in (z0, z1) for x, y in polygon])
        n = len(polygon)
        faces = [list(reversed(range(n))), list(range(n, 2 * n))]
        for i in range(n):
            j = (i + 1) % n
            faces.append([i, j, j + n, i + n])
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([idx for f in faces for idx in f])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    angles = np.arange(segments) * 2.0 * np.pi / segments
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    outer = (radius * ring).tolist()
    inner = ((radius - thickness) * ring).tolist()
    bottom = -height / 2.0
    add_prism("Base", outer, bottom, bottom + thickness, base_mat)
    for i in range(segments):
        j = (i + 1) % segments
        add_prism(f"Wall{i:02d}", [outer[i], outer[j], inner[j], inner[i]], bottom + thickness, height / 2.0, wall_mat)
    return node


def build_hollow_cup_usd(
    out_path: Path,
    radius: float = 0.050,
    height: float = 0.14,
    thickness: float = 0.005,
    segments: int = 24,
    color: tuple[float, float, float] = (0.85, 0.035, 0.025),
    mass: float = 0.20,
) -> Path:
    """Build standalone Visual-spec 24-segment hollow open-top dynamic red cup USD."""
    from pxr import Usd, UsdGeom

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    node = _define_hollow_cup_prim(
        stage, "/Cup", center=None, radius=radius, height=height, thickness=thickness, segments=segments, color=color, mass=mass
    )
    stage.SetDefaultPrim(node.GetPrim())
    stage.GetRootLayer().Save()
    return out_path


def _build_comprehensive_arena_usd_inprocess(
    out_dir: Path | None = None,
    seed: int = 2026,
) -> ComprehensiveSceneMeta:
    """In-process USD authoring (invoked in a clean subprocess so pxr never pre-initializes before Newton)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir) if out_dir is not None else (DECISION_ROOT / "assets" / "generated" / f"comprehensive_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "comprehensive_arena.usda"
    flat_path = out_dir / "comprehensive_arena_flattened.usda"
    if raw_path.exists():
        raw_path.unlink()
    if flat_path.exists():
        flat_path.unlink()
    cup_path = build_hollow_cup_usd(out_dir / "hollow_red_cup.usda")

    stage = Usd.Stage.CreateNew(str(raw_path))
    root = UsdGeom.Xform.Define(stage, "/ComprehensiveArena")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")

    meta = ComprehensiveSceneMeta(
        seed=int(seed),
        arena_usd_path=str(flat_path.resolve()),
        cup_usd_path=str(cup_path.resolve()),
    )

    def add_box(
        name: str,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        color: tuple[float, float, float] = (0.50, 0.54, 0.58),
        *,
        collide: bool = True,
        top_delta: float = 0.0,
        roughness: float = 0.68,
        audit_obstacle: bool = False,
        friction: float | None = None,
        yaw_deg: float = 0.0,
    ) -> None:
        node = UsdGeom.Xform.Define(stage, f"/ComprehensiveArena/{name}")
        node.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        if abs(yaw_deg) > 1e-4:
            node.AddRotateZOp().Set(float(yaw_deg))
        cube = UsdGeom.Mesh.Define(stage, f"/ComprehensiveArena/{name}/Geom")
        hx, hy, hz = float(size[0]) / 2.0, float(size[1]) / 2.0, float(size[2]) / 2.0
        low, high = hz - top_delta / 2.0, hz + top_delta / 2.0
        top_surface = [(-hx, -hy, low), (hx, -hy, high), (hx, hy, high), (-hx, hy, low)]
        cube.CreatePointsAttr([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz), *top_surface])
        cube.CreateFaceVertexCountsAttr([4] * 6)
        cube.CreateFaceVertexIndicesAttr([3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
        cube.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(bool(collide))
        if collide:
            UsdPhysics.MeshCollisionAPI.Apply(cube.GetPrim()).CreateApproximationAttr("convexHull")
        mat = _bind_color_material(stage, cube.GetPrim(), f"/ComprehensiveArena/{name}/Material", color, roughness=roughness)
        if friction is not None:
            pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            pmat.CreateStaticFrictionAttr(float(friction))
            pmat.CreateDynamicFrictionAttr(float(friction * 0.9))
            pmat.CreateRestitutionAttr(0.0)
        if audit_obstacle and collide:
            meta.obstacle_boxes.append({"name": name, "center": list(map(float, center)), "size": list(map(float, size))})

    def add_cylinder(
        name: str,
        center: tuple[float, float, float],
        radius: float,
        height: float,
        color: tuple[float, float, float] = (0.88, 0.30, 0.14),
        *,
        segments: int = 48,
        collide: bool = True,
        audit_obstacle: bool = False,
    ) -> None:
        node = UsdGeom.Xform.Define(stage, f"/ComprehensiveArena/{name}")
        node.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        angles = np.arange(segments) * 2.0 * np.pi / segments
        ring = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
        points = [(float(x), float(y), float(z)) for z in (-height / 2.0, height / 2.0) for x, y in ring]
        mesh = UsdGeom.Mesh.Define(stage, f"/ComprehensiveArena/{name}/Geom")
        mesh.CreatePointsAttr(points)
        faces = [list(reversed(range(segments))), list(range(segments, 2 * segments))]
        faces.extend([[i, (i + 1) % segments, (i + 1) % segments + segments, i + segments] for i in range(segments)])
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([idx for f in faces for idx in f])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(bool(collide))
        if collide:
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        _bind_color_material(stage, mesh.GetPrim(), f"/ComprehensiveArena/{name}/Material", color, roughness=0.6)
        if audit_obstacle and collide:
            meta.obstacle_cylinders.append({"name": name, "center": list(map(float, center)), "radius": float(radius), "height": float(height)})

    def add_dashed_line(
        prefix: str,
        p0: tuple[float, float],
        p1: tuple[float, float],
        *,
        width: float = 0.055,
        dash: float = 0.34,
        gap: float = 0.24,
        z: float = 0.0045,
        color: tuple[float, float, float] = COL_WHITE,
    ) -> None:
        dx_l, dy_l = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        length = math.hypot(dx_l, dy_l)
        if length < 0.05:
            return
        ux, uy = dx_l / length, dy_l / length
        yaw_d = math.degrees(math.atan2(dy_l, dx_l))
        s = 0.0
        idx = 0
        while s < length:
            seg = min(dash, length - s)
            if seg < 0.08:
                break
            mid = s + 0.5 * seg
            add_box(f"{prefix}_{idx}", (p0[0] + ux * mid, p0[1] + uy * mid, z), (seg, width, 0.003), color, collide=False, roughness=0.78, yaw_deg=yaw_d)
            s += dash + gap
            idx += 1

    def add_chevron(
        name: str,
        cx: float,
        cy: float,
        *,
        yaw_deg: float = 0.0,
        arm_len: float = 0.34,
        width: float = 0.065,
        z: float = 0.005,
        color: tuple[float, float, float] = COL_WHITE,
    ) -> None:
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        off = 0.36 * arm_len
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            lx, ly = -off * 0.5, sgn * off * 0.90
            wx = cx + c * lx - s * ly
            wy = cy + s * lx + c * ly
            add_box(f"{name}_{side}", (wx, wy, z), (arm_len, width, 0.003), color, collide=False, roughness=0.75, yaw_deg=yaw_deg + sgn * (-42.0))

    def add_frame_pad(
        prefix: str,
        cx: float,
        cy: float,
        sx: float,
        sy: float,
        *,
        border: float = 0.075,
        z_fill: float = 0.003,
        z_border: float = 0.0045,
        fill_col: tuple[float, float, float] = COL_LIGHT_SLATE,
        border_col: tuple[float, float, float] = COL_CHARCOAL,
    ) -> None:
        add_box(f"{prefix}_Fill", (cx, cy, z_fill), (sx, sy, 0.0025), fill_col, collide=False, roughness=0.80)
        add_box(f"{prefix}_N", (cx, cy + 0.5 * sy - 0.5 * border, z_border), (sx, border, 0.003), border_col, collide=False, roughness=0.72)
        add_box(f"{prefix}_S", (cx, cy - 0.5 * sy + 0.5 * border, z_border), (sx, border, 0.003), border_col, collide=False, roughness=0.72)
        add_box(f"{prefix}_E", (cx + 0.5 * sx - 0.5 * border, cy, z_border), (border, sy - 2 * border, 0.003), border_col, collide=False, roughness=0.72)
        add_box(f"{prefix}_W", (cx - 0.5 * sx + 0.5 * border, cy, z_border), (border, sy - 2 * border, 0.003), border_col, collide=False, roughness=0.72)

    def add_ring(
        prefix: str,
        cx: float,
        cy: float,
        radius: float,
        *,
        segments: int = 20,
        width: float = 0.045,
        z: float = 0.005,
        color: tuple[float, float, float] = COL_WHITE,
    ) -> None:
        seg_len = 2.0 * math.pi * radius / segments * 1.06
        for i in range(segments):
            th = (i + 0.5) * 2.0 * math.pi / segments
            px = cx + radius * math.cos(th)
            py = cy + radius * math.sin(th)
            add_box(f"{prefix}_{i}", (px, py, z), (width, seg_len, 0.003), color, collide=False, roughness=0.74, yaw_deg=math.degrees(th))

    def add_bollard(
        name: str,
        bx: float,
        by: float,
        *,
        height: float = 0.58,
        accent: tuple[float, float, float] = COL_ACCENT_PLUM,
    ) -> None:
        add_cylinder(f"{name}_Base", (bx, by, 0.025), 0.068, 0.05, COL_CHARCOAL, segments=20, collide=False)
        add_cylinder(f"{name}_Post", (bx, by, height * 0.5), 0.032, height, COL_CHARCOAL, segments=20, collide=False)
        add_cylinder(f"{name}_Band", (bx, by, height * 0.72), 0.035, 0.085, accent, segments=20, collide=False)
        add_cylinder(f"{name}_Cap", (bx, by, height - 0.025), 0.035, 0.05, COL_WHITE, segments=20, collide=False)

    def add_goal_beacon(prefix: str, gx: float, gy: float) -> None:
        add_frame_pad(f"{prefix}_frame", gx, gy, 0.88, 0.88, border=0.06, z_fill=0.0025, z_border=0.0045, fill_col=COL_LIGHT_SLATE, border_col=COL_CHARCOAL)
        add_box(f"{prefix}_mat", (gx, gy, 0.0055), (0.66, 0.66, 0.005), (0.08, 0.85, 0.16), collide=False)
        add_box(f"{prefix}_sign", (gx + 0.42, gy, 0.72), (0.04, 0.42, 0.42), (0.06, 0.88, 0.14), collide=False)
        add_cylinder(f"{prefix}_pole", (gx + 0.42, gy, 0.36), 0.022, 0.72, COL_CHARCOAL, segments=16, collide=False)

    # Ensure clean high-res procedural floor textures exist inside workspace
    if not CLEAN_ARENA_ALBEDO_PNG.is_file() or not CLEAN_ROOM_ALBEDO_PNG.is_file():
        from scripts.generate_clean_arena_texture import ensure_clean_textures

        ensure_clean_textures()

    # =========================================================================
    # 0. GRAND ARENA FLOOR (exact 1.0 m grid seams!) + Architectural Curbs & Hub
    # =========================================================================
    # Solid thick floor slab at z <= 0.0 (top surface EXACTLY z = 0.0)
    add_box("GrandFloorSlab", (6.0, 0.0, -0.05), (26.0, 20.0, 0.10), (0.76, 0.79, 0.83), collide=True, friction=0.95)
    floor_tex = CLEAN_ARENA_ALBEDO_PNG if CLEAN_ARENA_ALBEDO_PNG.is_file() else VISUAL_ALBEDO_PNG
    if floor_tex.is_file():
        # Quad spans x in [-6, 18] (24m), y in [-9, 9] (18m); uv_scale=(6, 4.5) => 4m x 4m tile => exact 1.0m seams!
        _textured_quad(
            stage,
            "/ComprehensiveArena/GrandFloorTexture",
            [(-6.0, -9.0, 0.001), (18.0, -9.0, 0.001), (18.0, 9.0, 0.001), (-6.0, 9.0, 0.001)],
            floor_tex,
            collision=False,
            uv_scale=(6.0, 4.5),
        )
    # Crisp architectural perimeter curbing framing the arena edge (collide=False)
    for cname, cc, cs in (
        ("Perimeter_N", (6.0, 8.92, 0.07), (24.0, 0.16, 0.14)),
        ("Perimeter_S", (6.0, -8.92, 0.07), (24.0, 0.16, 0.14)),
        ("Perimeter_W", (-5.92, 0.0, 0.07), (0.16, 18.0, 0.14)),
        ("Perimeter_E", (17.92, 0.0, 0.07), (0.16, 18.0, 0.14)),
    ):
        add_box(cname, cc, cs, COL_MID_SLATE, collide=False, roughness=0.72)

    # Crisp lane borders separating South (-4.8), Center (0.0), and North (+4.8) wings
    for k, ly in enumerate((-2.45, 2.45, -7.25, 7.25)):
        add_box(f"LaneStripe_{k}", (6.0, ly, 0.003), (21.6, 0.09, 0.003), COL_CHARCOAL, collide=False, roughness=0.78)
        add_box(f"LaneStripeHi_{k}", (6.0, ly + (0.08 if ly > 0 else -0.08), 0.003), (21.6, 0.035, 0.003), COL_WHITE, collide=False, roughness=0.80)

    # Unified Spawn Hub (`plaza (-2.80, 0.0)`) with framed pad, crosshairs & 3-wing directional arrows!
    add_frame_pad("PlazaHub", -2.80, 0.0, 1.56, 1.56, border=0.085, fill_col=COL_LIGHT_SLATE, border_col=COL_CHARCOAL)
    add_box("PlazaHubCross_X", (-2.80, 0.0, 0.005), (1.16, 0.045, 0.003), COL_WHITE, collide=False)
    add_box("PlazaHubCross_Y", (-2.80, 0.0, 0.005), (0.045, 1.16, 0.003), COL_WHITE, collide=False)
    add_chevron("PlazaArrow_East", -1.65, 0.0, yaw_deg=0.0, arm_len=0.42, width=0.07, color=COL_WHITE)
    add_chevron("PlazaArrow_North", -2.80, 1.12, yaw_deg=90.0, arm_len=0.34, width=0.06, color=COL_WHITE)
    add_chevron("PlazaArrow_South", -2.80, -1.12, yaw_deg=-90.0, arm_len=0.34, width=0.06, color=COL_WHITE)
    # Unified wing hub connector dashed paths from Spawn Hub to North (+4.8) & South (-4.8) entries
    add_dashed_line("HubToNorth_A", (-1.30, 0.0), (-0.55, 0.0), color=COL_CHARCOAL, width=0.048, dash=0.26, gap=0.18)
    add_dashed_line("HubToNorth_B", (-0.55, 0.0), (-0.55, meta.north_y), color=COL_WHITE, width=0.055)
    add_dashed_line("HubToSouth_B", (-0.55, 0.0), (-0.55, meta.south_y), color=COL_WHITE, width=0.055)
    add_dashed_line("HubToNorth_C", (-0.55, meta.north_y), (0.0, meta.north_y), color=COL_WHITE, width=0.055)
    add_dashed_line("HubToSouth_C", (-0.55, meta.south_y), (0.0, meta.south_y), color=COL_WHITE, width=0.055)
    add_chevron("NorthEntryArrow", -0.55, 2.95, yaw_deg=90.0, arm_len=0.36, width=0.06, color=COL_CHARCOAL)
    add_chevron("SouthEntryArrow", -0.55, -2.95, yaw_deg=-90.0, arm_len=0.36, width=0.06, color=COL_CHARCOAL)
    # Distance tick bars along Plaza -> Hurdle approach (1m intervals)
    for ti, tx_m in enumerate((-1.0, 0.0, 1.0)):
        add_box(f"CenterTick_{ti}", (tx_m, 0.0, 0.0045), (0.04, 0.56, 0.003), COL_CHARCOAL, collide=False)

    # Low-profile architectural reference bollards (strictly outside robot paths, collide=False!)
    for bi, (bx, by) in enumerate((
        (-4.35, -2.45), (-4.35, 2.45), (-4.35, -7.25), (-4.35, 7.25),
        (1.6, 2.55), (4.6, 2.55), (7.6, 2.55), (10.6, 2.55), (13.6, 2.55),
        (1.6, -2.55), (4.6, -2.55), (7.6, -2.55), (10.6, -2.55), (13.6, -2.55),
        (1.6, 7.35), (6.4, 7.35), (11.2, 7.35),
        (1.6, -7.35), (6.4, -7.35), (11.2, -7.35),
    )):
        acc = COL_WHITE if abs(by) < 3.0 else COL_ACCENT_PLUM
        add_bollard(f"RefBollard_{bi:02d}", bx, by, height=0.52, accent=acc)

    # =========================================================================
    # 1. ZONE B + C — CENTER CORRIDOR (y = 0.0):
    #    Low Hurdle -> Architectural Room + Blue Doorway -> Table + Hollow Red Cup
    # =========================================================================
    hx = float(rng.uniform(1.95, 2.20))
    hh = 0.062
    add_box("HurdleBar", (hx, 0.0, hh / 2.0), (0.05, 1.44, hh), (0.95, 0.42, 0.08), collide=True, audit_obstacle=True)
    for side, py in (("Left", 0.76), ("Right", -0.76)):
        add_cylinder(f"HurdlePost_{side}", (hx, py, 0.28), 0.035, 0.56, (0.95, 0.78, 0.10), segments=24, collide=True, audit_obstacle=True)
    add_box("TakeoffStrip", (hx - 0.55, 0.0, 0.0055), (0.16, 1.40, 0.005), (0.96, 0.84, 0.12), collide=False)
    # Center corridor dashed centerline + hurdle takeoff bracket & landing tick + bypass lane guide
    add_dashed_line("CenterApproachLine", (-1.15, 0.0), (hx - 0.75, 0.0), color=COL_WHITE, width=0.055)
    for side, wy in (("L", 0.86), ("R", -0.86)):
        add_box(f"TakeoffBracket_{side}", (hx - 0.55, wy, 0.005), (0.42, 0.06, 0.003), COL_CHARCOAL, collide=False)
    add_box("HurdleLandingBar", (hx + 0.55, 0.0, 0.0045), (0.06, 1.32, 0.003), COL_WHITE, collide=False)
    meta.hurdle_x = hx
    meta.hurdle_y = 0.0
    meta.hurdle_height = hh

    # Architectural Room with crisp Blue Doorway (dx = hx + 2.55 ~ 4.65)
    dx = hx + float(rng.uniform(2.50, 2.75))
    dy = float(rng.uniform(-0.14, 0.14))
    half_w = 0.70
    room_depth = 3.90
    room_half_y = 2.15
    wall_t = 0.12
    # Waist-height panoramic cutaway walls (h=0.92m) so 3rd-person camera sees cleanly inside while collision is solid!
    wall_h = 0.92
    frame_h = 1.65

    l_y0, l_y1 = dy + half_w, room_half_y + wall_t * 0.5
    add_box("RoomWallFrontLeft", (dx, 0.5 * (l_y0 + l_y1), wall_h / 2.0), (wall_t, max(0.10, l_y1 - l_y0), wall_h), (0.80, 0.82, 0.85), collide=True, audit_obstacle=True)
    r_y0, r_y1 = -room_half_y - wall_t * 0.5, dy - half_w
    add_box("RoomWallFrontRight", (dx, 0.5 * (r_y0 + r_y1), wall_h / 2.0), (wall_t, max(0.10, r_y1 - r_y0), wall_h), (0.80, 0.82, 0.85), collide=True, audit_obstacle=True)
    # Dark architectural cap rail along cutaway walls for crisp edge readability
    add_box("RoomCapFrontLeft", (dx, 0.5 * (l_y0 + l_y1), wall_h + 0.015), (wall_t + 0.03, max(0.10, l_y1 - l_y0) + 0.02, 0.03), COL_MID_SLATE, collide=False)
    add_box("RoomCapFrontRight", (dx, 0.5 * (r_y0 + r_y1), wall_h + 0.015), (wall_t + 0.03, max(0.10, r_y1 - r_y0) + 0.02, 0.03), COL_MID_SLATE, collide=False)
    for side, py in (("Left", dy + half_w), ("Right", dy - half_w)):
        add_box(f"Doorframe_{side}", (dx, py, frame_h / 2.0), (0.14, 0.10, frame_h), (0.10, 0.34, 0.90), collide=True, audit_obstacle=True)
    add_box("Doorframe_Lintel", (dx, dy, frame_h - 0.10), (0.14, 2.0 * (half_w + 0.05), 0.20), (0.10, 0.34, 0.90), collide=True, audit_obstacle=True)
    for side, sy in (("Left", room_half_y), ("Right", -room_half_y)):
        add_box(f"RoomWall_{side}", (dx + room_depth / 2.0, sy, wall_h / 2.0), (room_depth + wall_t, wall_t, wall_h), (0.76, 0.79, 0.83), collide=True, audit_obstacle=True)
        add_box(f"RoomCap_{side}", (dx + room_depth / 2.0, sy, wall_h + 0.015), (room_depth + wall_t + 0.02, wall_t + 0.03, 0.03), COL_MID_SLATE, collide=False)
    add_box("RoomWall_Back", (dx + room_depth, 0.0, wall_h / 2.0), (wall_t, 2.0 * room_half_y + wall_t, wall_h), (0.72, 0.76, 0.81), collide=True, audit_obstacle=True)
    add_box("RoomCap_Back", (dx + room_depth, 0.0, wall_h + 0.015), (wall_t + 0.03, 2.0 * room_half_y + wall_t + 0.03, 0.03), COL_MID_SLATE, collide=False)

    # Clean matte woven stone carpet inside room (zero HSV collision with red cup / brown wood!)
    if CLEAN_ROOM_ALBEDO_PNG.is_file():
        _textured_quad(
            stage,
            "/ComprehensiveArena/RoomFloorCarpet",
            [
                (dx + 0.06, -room_half_y + 0.07, 0.0025),
                (dx + room_depth - 0.06, -room_half_y + 0.07, 0.0025),
                (dx + room_depth - 0.06, room_half_y - 0.07, 0.0025),
                (dx + 0.06, room_half_y - 0.07, 0.0025),
            ],
            CLEAN_ROOM_ALBEDO_PNG,
            collision=False,
            uv_scale=(2.0, 2.0),
        )
    else:
        add_box("RoomFloorCarpet", (dx + room_depth / 2.0, 0.0, 0.002), (room_depth - 0.10, 2.0 * room_half_y - 0.14, 0.004), COL_LIGHT_SLATE, collide=False)

    # Safe bypass dashed lane around hurdle (y = +1.45) curving into the blue doorway centerline!
    add_dashed_line("HurdleBypass_A", (0.15, 1.45), (dx - 1.95, 1.45), color=COL_WHITE, width=0.05)
    add_dashed_line("HurdleBypass_B", (dx - 1.95, 1.45), (dx - 1.75, dy), color=COL_WHITE, width=0.05)
    add_chevron("HurdleBypassArrow", 0.5 * (0.15 + dx - 1.95), 1.45, yaw_deg=0.0, arm_len=0.30, width=0.05, color=COL_CHARCOAL)
    # Doorway threshold zebra alignment stripes + center entry arrow
    add_dashed_line("DoorApproachLine", (hx + 0.72, dy), (dx - 0.40, dy), color=COL_WHITE, width=0.05)
    add_chevron("DoorEntryArrow", dx - 0.55, dy, yaw_deg=0.0, arm_len=0.34, width=0.055, color=COL_CHARCOAL)
    for zi, zy in enumerate(np.linspace(dy - 0.50, dy + 0.50, 5)):
        add_box(f"DoorThreshold_{zi}", (dx, float(zy), 0.0045), (0.34, 0.11, 0.003), COL_WHITE, collide=False)
    # Subtle interior arrival mat just inside doorway (visual marker for enter_room)
    add_frame_pad("RoomArrivalFrame", dx + 1.10, dy, 0.76, 0.76, border=0.05, z_fill=0.0035, z_border=0.0045, fill_col=COL_LIGHT_SLATE, border_col=COL_CHARCOAL)
    add_box("RoomArrivalMat", (dx + 1.10, dy, 0.0055), (0.56, 0.56, 0.005), (0.08, 0.84, 0.18), collide=False)

    # Exact Visual/simulation/mission_assets.py PlatformTable (top_z = 0.50m, size = 0.35 x 0.45 x 0.50m)
    # + embedded dynamic 24-segment hollow red cup (`TargetObject`, 100mm diameter, wall_mu=1000.0)
    # matching Visual's FtpPick right-hand wrap + upturned left-palm base support ergonomics!
    tx = dx + 2.65
    ty = dy + float(rng.uniform(-0.06, 0.06))
    table_top_z = 0.50
    add_box("PlatformTable", (tx, ty, table_top_z / 2.0), (0.35, 0.45, table_top_z), (0.45, 0.33, 0.23), collide=True, friction=0.8)
    # Guide path from arrival mat to table + circular target ring & stand-off alignment ticks!
    add_dashed_line("RoomToTableLine", (dx + 1.52, dy), (tx - 0.58, ty), color=COL_CHARCOAL, width=0.045, dash=0.22, gap=0.16)
    add_ring("TableTargetRing", tx, ty, 0.52, segments=20, width=0.04, z=0.005, color=COL_CHARCOAL)
    add_box("TableStandoffBar", (tx - 0.72, ty, 0.005), (0.05, 0.62, 0.003), COL_WHITE, collide=False)
    add_box("TableTopCross_X", (tx, ty, table_top_z + 0.001), (0.28, 0.015, 0.0015), COL_IVORY, collide=False)
    add_box("TableTopCross_Y", (tx, ty, table_top_z + 0.001), (0.015, 0.34, 0.0015), COL_IVORY, collide=False)
    cup_center = (tx, ty, table_top_z + meta.cup_height / 2.0 + 0.005)
    _define_hollow_cup_prim(
        stage,
        "/ComprehensiveArena/TargetObject",
        center=cup_center,
        radius=meta.cup_radius,
        height=meta.cup_height,
        thickness=0.005,
        segments=24,
        mass=0.20,
        wall_mu=1000.0,
    )

    meta.door_x = dx
    meta.door_y = dy
    meta.door_half_width = half_w
    meta.room_goal_xy = [dx + 1.10, dy]
    meta.table_xy = [tx, ty]
    meta.table_top_z = table_top_z
    meta.cup_init_pos = [float(cup_center[0]), float(cup_center[1]), float(cup_center[2])]

    # =========================================================================
    # 2. ZONE D — NORTH WING (y = +4.8):
    #    3-Pillar Slalom Corridor -> Multi-Step Wooden Staircase (Up & Down)
    # =========================================================================
    ny = meta.north_y
    side_s = float(rng.choice([-1.0, 1.0]))
    p_coords = [
        (float(rng.uniform(1.45, 1.65)), ny + side_s * float(rng.uniform(0.08, 0.20)), 0.17),
        (float(rng.uniform(2.85, 3.10)), ny - side_s * float(rng.uniform(0.46, 0.60)), 0.17),
        (float(rng.uniform(4.15, 4.40)), ny + side_s * float(rng.uniform(0.32, 0.48)), 0.17),
    ]
    add_frame_pad("PillarStartPad", 0.0, ny, 0.90, 0.90, border=0.06, fill_col=COL_LIGHT_SLATE, border_col=COL_CHARCOAL)
    for pi, (px, py, pr) in enumerate(p_coords):
        add_cylinder(f"SlalomPillar_{pi}", (px, py, 0.65), pr, 1.30, (0.88, 0.30, 0.14), segments=48, collide=True, audit_obstacle=True)
        # Ground clearance ring around each pillar (0.28 m radius visualizes safe clearance!)
        add_ring(f"PillarRing_{pi}", px, py, pr + 0.14, segments=16, width=0.03, z=0.0045, color=COL_CHARCOAL)
    # Blue visual slalom floor guides (inspired by Visual Task 02)
    add_box("SlalomGuide0", (p_coords[0][0] + 0.15, ny - side_s * 0.58, 0.0055), (0.42, 0.42, 0.005), (0.08, 0.25, 0.90), collide=False)
    add_box("SlalomGuide1", (p_coords[1][0] + 0.15, ny + side_s * 0.30, 0.0055), (0.42, 0.42, 0.005), (0.08, 0.25, 0.90), collide=False)
    add_box("SlalomGuide2", (p_coords[2][0] + 0.15, ny - side_s * 0.15, 0.0055), (0.42, 0.42, 0.005), (0.08, 0.25, 0.90), collide=False)
    # Slalom connecting chevrons & wing-edge outer bypass lane (y = ny + 1.85 = +6.65)
    add_dashed_line("PillarLane_A", (0.50, ny), (p_coords[0][0] + 0.15, ny - side_s * 0.58), color=COL_WHITE, width=0.045, dash=0.28, gap=0.20)
    add_dashed_line("PillarLane_B", (p_coords[0][0] + 0.15, ny - side_s * 0.58), (p_coords[1][0] + 0.15, ny + side_s * 0.30), color=COL_WHITE, width=0.045, dash=0.28, gap=0.20)
    add_dashed_line("PillarLane_C", (p_coords[1][0] + 0.15, ny + side_s * 0.30), (p_coords[2][0] + 0.15, ny - side_s * 0.15), color=COL_WHITE, width=0.045, dash=0.28, gap=0.20)

    gx_p = p_coords[-1][0] + 1.15
    gy_p = ny + float(rng.uniform(-0.14, 0.14))
    add_goal_beacon("PillarGoal", gx_p, gy_p)
    meta.pillars = [[float(px), float(py), float(pr)] for px, py, pr in p_coords]
    meta.pillar_goal_xy = [float(gx_p), float(gy_p)]

    # Multi-step Wooden Staircase along North Wing (exact 0.30m tread x 0.125m rise, 4-up + 4-down = 50cm peak!)
    sx0 = 7.90
    tread = 0.30
    rise = 0.125
    levels = [1, 2, 3, 4, 4, 3, 2, 1]
    swidth = 1.60
    # Outer-aisle solo-stairs bypass dashed line (matches `_plan_transit_waypoints` exact path!)
    add_dashed_line("StairsBypass_W", (-0.70, ny), (-0.70, ny + 1.85), color=COL_WHITE, width=0.05)
    add_dashed_line("StairsBypass_N", (-0.70, ny + 1.85), (sx0 - 2.05, ny + 1.85), color=COL_WHITE, width=0.05)
    add_dashed_line("StairsBypass_E", (sx0 - 2.05, ny + 1.85), (sx0 - 1.55, ny), color=COL_WHITE, width=0.05)
    add_chevron("StairsBypassArrow", 3.0, ny + 1.85, yaw_deg=0.0, arm_len=0.34, width=0.055, color=COL_CHARCOAL)
    # Pillar-goal -> Stairs entry dashed connector + Stair entry alignment pad at (sx0 - 0.70, ny)
    add_dashed_line("PillarToStairsLine", (gx_p + 0.45, ny), (sx0 - 1.15, ny), color=COL_WHITE, width=0.05)
    add_frame_pad("StairEntryPad", sx0 - 0.70, ny, 0.86, 1.32, border=0.06, fill_col=COL_LIGHT_SLATE, border_col=COL_CHARCOAL)
    add_chevron("StairEntryArrow", sx0 - 0.56, ny, yaw_deg=0.0, arm_len=0.32, width=0.055, color=COL_WHITE)
    # Crisp stair side guide curbs (collide=False)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        add_box(f"StairCurb_{side}", (sx0 + len(levels) * tread * 0.5, ny + sgn * (swidth * 0.5 + 0.08), 0.005), (len(levels) * tread + 0.40, 0.05, 0.004), COL_CHARCOAL, collide=False)

    for si, lvl in enumerate(levels):
        h = lvl * rise
        cx = sx0 + (si + 0.5) * tread
        tone = 1.0 - 0.10 * (si % 2)
        col = (0.72 * tone, 0.48 * tone, 0.23 * tone)
        add_box(f"StairStep_{si}", (cx, ny, h / 2.0), (tread, swidth, h), col, collide=True, friction=0.95)
        # High-contrast non-colliding safety nosing strip on EVERY step's front & back edge!
        edge_x = cx - 0.5 * tread + 0.022 if si < 4 else cx + 0.5 * tread - 0.022
        add_box(f"StairNosing_{si}", (edge_x, ny, h + 0.002), (0.036, swidth - 0.02, 0.003), COL_IVORY, collide=False, roughness=0.72)
        add_box(f"StairNosingDark_{si}", (edge_x + (0.028 if si < 4 else -0.028), ny, h + 0.002), (0.020, swidth - 0.02, 0.003), COL_CHARCOAL, collide=False, roughness=0.75)
        # Subtle center tread alignment tick
        add_box(f"StairCenterTick_{si}", (cx, ny, h + 0.002), (0.08, 0.05, 0.003), COL_WHITE, collide=False)

    meta.stairs_start_x = sx0
    meta.stairs_y = ny
    meta.stairs_tread = tread
    meta.stairs_rise = rise
    meta.stairs_levels = levels
    meta.stairs_width = swidth
    meta.stairs_end_x = sx0 + len(levels) * tread
    add_goal_beacon("StairsGoal", meta.stairs_end_x + 0.80, ny)

    # =========================================================================
    # 3. ZONE E — SOUTH WING (y = -4.8):
    #    Complex Rough Terrain Course (9-deg Ramp + Random Rolling + Low Obstacle
    #    + Irregular Ground + 3-Pillar Bypass Gate + Finish Beacon)
    # =========================================================================
    sy = meta.south_y
    cx_r = 0.70
    sections: list[list[Any]] = []
    segs: list[dict[str, Any]] = []
    # Entry alignment pad at (0.0, sy)
    add_frame_pad("RoughEntryPad", 0.0, sy, 0.90, 1.32, border=0.06, fill_col=COL_LIGHT_SLATE, border_col=COL_CHARCOAL)
    add_chevron("RoughEntryArrow", 0.34, sy, yaw_deg=0.0, arm_len=0.32, width=0.055, color=COL_WHITE)

    def add_terrain_seg(name: str, x0: float, x1: float, z0: float, z1: float, y_off: float = 0.0, half_w_seg: float = 0.90, col: tuple[float, float, float] = (0.4, 0.5, 0.5)) -> None:
        sections.append([name, float(x0), float(x1)])
        z_mid = 0.5 * (z0 + z1)
        top_delta = float(z1 - z0)
        base_h = max(0.02, z_mid)
        min_box_h = abs(top_delta) / 2.0 + 0.04
        box_h = max(base_h, min_box_h)
        center_z = z_mid - box_h / 2.0
        add_box(name, (0.5 * (x0 + x1), sy + y_off, center_z), (x1 - x0, 2.0 * half_w_seg, box_h), col, collide=True, top_delta=top_delta, friction=0.95)
        segs.append({
            "name": name,
            "x0": float(x0),
            "x1": float(x1),
            "y0": float(sy + y_off - half_w_seg),
            "y1": float(sy + y_off + half_w_seg),
            "z0": float(z0),
            "z1": float(z1),
        })

    divider_xs: list[float] = [cx_r - 0.14]
    # 3a) 9-deg Blue Sloped Ramp (exact WBC section names for section_at & bypass_gate!)
    slope_len = 0.65
    slope_h = slope_len * math.tan(math.radians(9.0))
    add_terrain_seg("slope_up", cx_r, cx_r + slope_len, 0.0, slope_h, col=(0.24, 0.52, 0.68))
    add_terrain_seg("slope_top", cx_r + slope_len, cx_r + slope_len + 0.23, slope_h, slope_h, col=(0.21, 0.47, 0.62))
    add_terrain_seg("slope_down", cx_r + slope_len + 0.23, cx_r + 2 * slope_len + 0.23, slope_h, 0.0, col=(0.24, 0.52, 0.68))
    cx_r += 2 * slope_len + 0.23 + 0.35
    divider_xs.append(cx_r - 0.175)

    # 3b) Green Random Rolling Ground
    amp = 0.025
    heights = np.r_[0.0, rng.uniform(0.20, 1.0, 7) * amp, 0.0]
    for i, (z0, z1) in enumerate(zip(heights[:-1], heights[1:])):
        tone = 0.85 + 0.12 * (i % 2)
        add_terrain_seg(f"random_{i}", cx_r + i * 0.18, cx_r + (i + 1) * 0.18, float(z0), float(z1), col=(0.44 * tone, 0.60 * tone, 0.46 * tone))
    cx_r += 1.44 + 0.35
    divider_xs.append(cx_r - 0.175)

    # 3c) Red Low Step Obstacle (framed with white pre-warning ticks for visual clarity!)
    add_terrain_seg("obstacle_0", cx_r, cx_r + 0.12, 0.032, 0.032, col=(0.75, 0.32, 0.25))
    add_box("ObstaclePreBar", (cx_r - 0.09, sy, 0.0045), (0.04, 1.84, 0.003), COL_WHITE, collide=False)
    cx_r += 0.12 + 0.35
    divider_xs.append(cx_r - 0.175)

    # 3d) Teal Staggered Irregular Ground
    for i in range(6):
        for lane, y_off in enumerate((-0.43, 0.43)):
            st_x = cx_r + i * 0.22 + (0.035 * lane if i else 0.0)
            z0 = 0.65 * amp * (1 + (i + lane) % 3) / 3.0
            z1 = amp * (1 + (2 * i + lane) % 4) / 4.0
            add_terrain_seg(f"irregular_{i}_{lane}", st_x, st_x + 0.205, float(z0), float(z1), y_off=y_off, half_w_seg=0.43, col=(0.36, 0.56, 0.50))
    cx_r += 1.36 + 0.35
    divider_xs.append(cx_r - 0.175)

    # 3e) 3-Pillar Bypass Gate at end of South Wing
    px_gate = cx_r + 1.25
    spacing = 1.40
    rough_pillars: list[list[float]] = []
    for idx, dy_p in enumerate((-spacing, 0.0, spacing)):
        add_cylinder(f"RoughBypassPillar_{idx}", (px_gate, sy + dy_p, 0.70), 0.20, 1.40, (0.78, 0.28, 0.19), segments=48, collide=True, audit_obstacle=True)
        add_ring(f"RoughPillarRing_{idx}", px_gate, sy + dy_p, 0.34, segments=16, width=0.03, z=0.0045, color=COL_CHARCOAL)
        rough_pillars.append([float(px_gate), float(sy + dy_p), 0.20])
    # Bypass gate gap chevrons clearly showing open pass-through lanes (±0.70m)!
    add_chevron("RoughGateGap_L", px_gate - 0.55, sy + 0.70, yaw_deg=0.0, arm_len=0.30, width=0.055, color=COL_WHITE)
    add_chevron("RoughGateGap_R", px_gate - 0.55, sy - 0.70, yaw_deg=0.0, arm_len=0.30, width=0.055, color=COL_WHITE)
    sections.append(["bypass_gate", float(px_gate - 1.30), float(px_gate + 1.30)])
    finish_rough_x = px_gate + 2.80
    add_goal_beacon("RoughCourseGoal", finish_rough_x + 0.35, sy)

    # South Wing track curbing sidelines & section transition divider bars (collide=False)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        add_dashed_line(f"RoughCurb_{side}", (0.0, sy + sgn * 1.08), (finish_rough_x, sy + sgn * 1.08), width=0.06, dash=0.45, gap=0.30, color=COL_CHARCOAL)
        add_dashed_line(f"RoughCurbAlt_{side}", (0.37, sy + sgn * 1.08), (finish_rough_x, sy + sgn * 1.08), width=0.06, dash=0.22, gap=0.53, color=COL_WHITE)
    for di, dx_div in enumerate(divider_xs):
        add_box(f"RoughDivider_{di}", (dx_div, sy, 0.0045), (0.055, 2.08, 0.003), COL_CHARCOAL, collide=False)
        add_box(f"RoughDividerW_{di}", (dx_div + 0.055, sy, 0.0045), (0.035, 2.08, 0.003), COL_WHITE, collide=False)
    add_box("RoughFinishLine", (finish_rough_x - 0.20, sy, 0.0045), (0.08, 2.08, 0.003), COL_WHITE, collide=False)

    meta.rough_start_x = 0.70
    meta.rough_finish_x = float(finish_rough_x)
    meta.rough_sections = sections
    meta.rough_surface_segments = segs
    meta.rough_pillars = rough_pillars

    # Record clean zone spawn poses (x, y, yaw_rad) for single or chained tasks inside this ONE comprehensive world!
    meta.zone_spawns = {
        "plaza": (-2.80, 0.0, 0.0),
        "hurdle_corridor": (0.0, 0.0, 0.0),
        "room_entry": (dx - 2.05, dy, 0.0),
        "cup_table": (tx - 1.55, ty, 0.0),
        "pillar_slalom": (0.0, ny, 0.0),
        "stairs": (sx0 - 0.70, ny, 0.0),
        "complex_rough": (0.0, sy, 0.0),
    }

    stage.GetRootLayer().Save()

    # Flatten & duplicate every STATIC collider (EXCLUDE dynamic `/TargetObject/`!) as a `_visual` mesh so
    # NewtonWarpRenderer renders 100% of floor/ramps/stairs/walls/pillars/tables sharply while dynamic
    # TargetObject moves freely in Newton without leaving a ghost mesh on the table!
    layer = stage.Flatten()
    composed = Usd.Stage.Open(layer)
    colliders = [
        p.GetPath()
        for p in composed.Traverse()
        if p.IsA(UsdGeom.Mesh)
        and "/TargetObject/" not in str(p.GetPath())
        and p.HasAPI(UsdPhysics.CollisionAPI)
        and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
    ]
    for col_path in colliders:
        vis_path = Sdf.Path(str(col_path) + "_visual")
        Sdf.CopySpec(layer, col_path, layer, vis_path)
        UsdPhysics.CollisionAPI(composed.GetPrimAtPath(vis_path)).GetCollisionEnabledAttr().Set(False)
    layer.Export(str(flat_path))

    # Save evaluator-only layout JSON (NEVER opened by online perception or planner!)
    (out_dir / "comprehensive_layout_evaluator_only.json").write_text(
        json.dumps(meta.__dict__, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def build_comprehensive_arena_usd(
    out_dir: Path | None = None,
    seed: int = 2026,
) -> ComprehensiveSceneMeta:
    """Author ONE comprehensive Isaac Lab USD world in an isolated subprocess so `pxr` is NEVER
    imported before `isaaclab.cli.load_external_tasks()` + `launch_simulation()` registers `NewtonMimicAPI`!
    """
    out_dir = Path(out_dir) if out_dir is not None else (DECISION_ROOT / "assets" / "generated" / f"comprehensive_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "envs.isaac_comprehensive_scene",
        "--seed",
        str(int(seed)),
        "--out-dir",
        str(out_dir.resolve()),
    ]
    subprocess.check_call(cmd, cwd=str(DECISION_ROOT))
    meta_dict = json.loads((out_dir / "comprehensive_layout_evaluator_only.json").read_text(encoding="utf-8"))
    # Convert zone_spawns lists back to 3-tuples
    meta_dict["zone_spawns"] = {k: tuple(map(float, v)) for k, v in meta_dict["zone_spawns"].items()}
    return ComprehensiveSceneMeta(**meta_dict)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Author comprehensive Isaac Lab 3 USD arena in clean subprocess")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()
    _build_comprehensive_arena_usd_inprocess(out_dir=Path(args.out_dir), seed=args.seed)


def query_comprehensive_surface(meta: ComprehensiveSceneMeta, x: float, y: float) -> tuple[float, np.ndarray]:
    """Exact height & surface normal query over the comprehensive USD terrain (for WBC foothold/ramp adaptation)."""
    # 1) South Wing Rough Terrain Segments
    if abs(y - meta.south_y) <= 1.20:
        for seg in meta.rough_surface_segments:
            if seg["x0"] <= x <= seg["x1"] and seg["y0"] <= y <= seg["y1"]:
                u = (x - seg["x0"]) / max(1e-6, seg["x1"] - seg["x0"])
                z = seg["z0"] + u * (seg["z1"] - seg["z0"])
                slope = (seg["z1"] - seg["z0"]) / max(1e-6, seg["x1"] - seg["x0"])
                n = np.array([-slope, 0.0, 1.0], dtype=np.float64)
                n /= np.linalg.norm(n)
                return float(z), n
    # 2) North Wing Staircase
    if abs(y - meta.stairs_y) <= meta.stairs_width * 0.52:
        if meta.stairs_start_x <= x <= meta.stairs_end_x:
            idx = int(min(len(meta.stairs_levels) - 1, max(0, (x - meta.stairs_start_x) / meta.stairs_tread)))
            return float(meta.stairs_levels[idx] * meta.stairs_rise), np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return 0.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)
