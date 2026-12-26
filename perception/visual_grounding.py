"""Strictly Non-Privileged Egocentric RGB-D Visual Perception & Confirmation Gate.

Computes metric 3D target detections, corridor clearance, doorway gap bearing, hurdle
distance, stair riser cues, and rough-terrain elevation gradients EXCLUSIVELY from the
robot's head-mounted `ego_camera` RGB (3, H, W) uint8 + Depth (H, W) float32 meters
and known camera intrinsics/extrinsics (`torso_link`, fovy=65 deg, pitch=20 deg).

Zero privileged simulator layout coordinates are ever read here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from control.visual_bridge import HEAD_CAMERA_OFFSET_TORSO_M


@dataclass
class VisualAssessment:
    """Result of one online egocentric RGB-D perception tick."""

    expected_target: str
    perceived_terrain: str
    target_detected: bool
    visual_confirmed: bool
    target_bearing_rad: float = 0.0        # +left, -right in robot torso frame
    target_distance_m: float = 9.99        # horizontal forward distance in torso frame
    target_pos_torso: tuple[float, float, float] | None = None  # (x_fwd, y_left, z_up_from_torso)
    corridor_bearing_rad: float = 0.0      # safest open corridor heading (+left, -right)
    front_clearance_m: float = 4.0         # minimum obstacle depth in center corridor
    left_clearance_m: float = 4.0
    right_clearance_m: float = 4.0
    pixel_coverage: float = 0.0            # fraction of pixels matching expected landmark
    confidence: float = 0.0
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_target": self.expected_target,
            "perceived_terrain": self.perceived_terrain,
            "target_detected": self.target_detected,
            "visual_confirmed": self.visual_confirmed,
            "target_bearing_rad": round(self.target_bearing_rad, 4),
            "target_distance_m": round(self.target_distance_m, 3),
            "target_pos_torso": [round(v, 3) for v in self.target_pos_torso] if self.target_pos_torso else None,
            "corridor_bearing_rad": round(self.corridor_bearing_rad, 4),
            "front_clearance_m": round(self.front_clearance_m, 3),
            "pixel_coverage": round(self.pixel_coverage, 4),
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
        }


class VisualGrounder:
    """Metric pinhole back-projection + chromaticity/depth visual scene confirmation."""

    def __init__(
        self,
        image_size: int = 128,
        fovy_deg: float = 65.0,
        camera_pitch_deg: float = 20.0,
        torso_offset_m: np.ndarray | None = None,
    ) -> None:
        self.H = int(image_size)
        self.W = int(image_size)
        self.fovy_rad = math.radians(fovy_deg)
        self.fy = 0.5 * self.H / math.tan(0.5 * self.fovy_rad)
        self.fx = self.fy
        self.cx = 0.5 * (self.W - 1)
        self.cy = 0.5 * (self.H - 1)
        self.pitch = math.radians(camera_pitch_deg)
        self.offset = (
            np.asarray(torso_offset_m, dtype=np.float64)
            if torso_offset_m is not None
            else HEAD_CAMERA_OFFSET_TORSO_M.astype(np.float64)
        )
        # Precompute camera-to-torso rotation:
        # In MuJoCo camera frame: X_c=right (-Y_torso), Y_c=up, Z_c=-view_dir.
        # In optical depth coordinates (u right, v down, d forward along view_dir):
        #   view_dir in torso = [cos(p), 0, -sin(p)]
        #   right_dir in torso = [0, -1, 0]
        #   down_dir  in torso = [-sin(p), 0, -cos(p)]
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        self._R_opt_to_torso = np.array(
            [
                [0.0, -sp, cp],
                [-1.0, 0.0, 0.0],
                [0.0, -cp, -sp],
            ],
            dtype=np.float64,
        )
        u_grid, v_grid = np.meshgrid(np.arange(self.W, dtype=np.float64), np.arange(self.H, dtype=np.float64))
        self._u_norm = (u_grid - self.cx) / self.fx
        self._v_norm = (v_grid - self.cy) / self.fy

    def depth_to_torso_points(self, depth_hw: np.ndarray) -> np.ndarray:
        """Back-project (H, W) metric depth map to (H, W, 3) points in torso frame (x_fwd, y_left, z_up)."""
        d = np.clip(np.asarray(depth_hw, dtype=np.float64), 0.05, 12.0)
        x_opt = self._u_norm * d
        y_opt = self._v_norm * d
        z_opt = d
        pts_opt = np.stack([x_opt, y_opt, z_opt], axis=-1)  # (H, W, 3)
        pts_torso = np.einsum("ij,hwj->hwi", self._R_opt_to_torso, pts_opt) + self.offset[None, None, :]
        return pts_torso

    def _mask_centroid_3d(
        self,
        mask: np.ndarray,
        pts_torso: np.ndarray,
        depth_hw: np.ndarray,
        min_pixels: int = 8,
        max_depth: float = 6.5,
    ) -> tuple[bool, float, float, tuple[float, float, float] | None, float]:
        valid = mask & np.isfinite(depth_hw) & (depth_hw > 0.12) & (depth_hw < max_depth)
        count = int(valid.sum())
        cov = count / float(self.H * self.W)
        if count < min_pixels:
            return False, 0.0, 9.99, None, cov
        pts = pts_torso[valid]
        # Robust median to resist background edge bleed
        med = np.median(pts, axis=0)
        x_fwd, y_left, z_up = float(med[0]), float(med[1]), float(med[2])
        dist = float(math.hypot(max(0.05, x_fwd), y_left))
        bearing = float(math.atan2(y_left, max(0.05, x_fwd)))
        return True, bearing, dist, (x_fwd, y_left, z_up), cov

    @staticmethod
    def _color_masks(rgb_hwc: np.ndarray) -> dict[str, np.ndarray]:
        hsv = cv2.cvtColor(rgb_hwc, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        r = rgb_hwc[:, :, 0].astype(np.int16)
        g = rgb_hwc[:, :, 1].astype(np.int16)
        b = rgb_hwc[:, :, 2].astype(np.int16)

        # Red cup (high R, low G/B; hue near 0 or 180)
        red_cup = (((h <= 9) | (h >= 168)) & (s >= 135) & (v >= 70) & ((r - g) >= 70) & ((r - b) >= 70))
        # Blue doorframe / blue cup / blue slope
        blue_struct = ((h >= 96) & (h <= 132) & (s >= 110) & (v >= 55) & ((b - r) >= 45))
        # Orange hurdle / pillars (hue 8..24, bright saturated orange-red)
        orange_obs = ((h >= 7) & (h <= 23) & (s >= 120) & (v >= 85) & ((r - b) >= 70))
        # Yellow warning takeoff strip
        yellow_strip = ((h >= 22) & (h <= 38) & (s >= 130) & (v >= 120))
        # Green goal beacon/mat
        green_goal = ((h >= 42) & (h <= 85) & (s >= 120) & (v >= 70) & ((g - r) >= 45))
        # Brown/tan wood stairs or table
        brown_wood = ((h >= 10) & (h <= 26) & (s >= 55) & (s <= 175) & (v >= 55) & (v <= 215) & (r > b + 20))
        # Cyan/blue-teal slope ramp (WBC terrain slope rgb=(0.24,0.52,0.68) -> HSV H~100, S~165)
        slope_teal = ((h >= 90) & (h <= 112) & (s >= 85) & (v >= 65) & (b >= g) & (g > r + 15))
        # Olive-green irregular/random rough terrain (WBC rgb=(0.44,0.60,0.46)/(0.36,0.56,0.50))
        rough_sage = ((h >= 55) & (h <= 94) & (s >= 35) & (s <= 130) & (v >= 65) & (g >= r + 10))
        return {
            "red_cup": red_cup,
            "blue_struct": blue_struct,
            "orange_obs": orange_obs,
            "yellow_strip": yellow_strip,
            "green_goal": green_goal,
            "brown_wood": brown_wood,
            "slope_teal": slope_teal,
            "rough_sage": rough_sage,
        }

    def _corridor_clearances(self, pts_torso: np.ndarray, depth_hw: np.ndarray) -> tuple[float, float, float, float]:
        """Measure obstacle clearance (excluding floor z < -0.58 relative to torso) in L/C/R bands."""
        # Torso is ~0.85m above floor; obstacles sit above z_torso > -0.62m and below +0.60m
        z_t = pts_torso[:, :, 2]
        x_t = pts_torso[:, :, 0]
        y_t = pts_torso[:, :, 1]
        is_obstacle = (
            np.isfinite(depth_hw)
            & (depth_hw > 0.18)
            & (depth_hw < 6.0)
            & (z_t > -0.56)
            & (z_t < 0.65)
            & (x_t > 0.15)
        )

        def band_dist(y_lo: float, y_hi: float) -> float:
            m = is_obstacle & (y_t >= y_lo) & (y_t <= y_hi)
            if int(m.sum()) < 10:
                return 4.5
            return float(np.percentile(x_t[m], 15))

        left_c = band_dist(0.22, 0.95)
        center_c = band_dist(-0.24, 0.24)
        right_c = band_dist(-0.95, -0.22)

        # Compute open corridor bearing across 9 angular bins (-35..+35 deg)
        angles = np.linspace(-0.55, 0.55, 9)
        scores = []
        for ang in angles:
            ray_y = np.tan(ang) * np.clip(x_t, 0.2, 4.0)
            m = is_obstacle & (np.abs(y_t - ray_y) < 0.28)
            clearance = float(np.percentile(x_t[m], 15)) if int(m.sum()) >= 8 else 4.5
            # Slight preference for straighter paths when clearances tie
            scores.append(clearance - 0.35 * abs(ang))
        best_bearing = float(angles[int(np.argmax(scores))])
        return center_c, left_c, right_c, best_bearing

    def assess(
        self,
        ego_rgb_chw: np.ndarray,
        ego_depth_hw: np.ndarray,
        expected_target: str = "open_floor",
        params: dict[str, Any] | None = None,
    ) -> VisualAssessment:
        """Analyze ego RGB-D frame and verify whether the expected visual target/terrain is confirmed."""
        params = params or {}
        if ego_rgb_chw.ndim == 3 and ego_rgb_chw.shape[0] == 3:
            rgb_hwc = np.transpose(ego_rgb_chw, (1, 2, 0))
        else:
            rgb_hwc = ego_rgb_chw
        if rgb_hwc.shape[0] != self.H or rgb_hwc.shape[1] != self.W:
            rgb_hwc = cv2.resize(rgb_hwc, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        depth_hw = np.asarray(ego_depth_hw, dtype=np.float32)
        if depth_hw.shape != (self.H, self.W):
            depth_hw = cv2.resize(depth_hw, (self.W, self.H), interpolation=cv2.INTER_NEAREST)

        pts_torso = self.depth_to_torso_points(depth_hw)
        masks = self._color_masks(rgb_hwc)
        center_c, left_c, right_c, corridor_ang = self._corridor_clearances(pts_torso, depth_hw)

        # Infer perceived terrain from real visual + depth evidence
        perceived_terrain = "flat"
        if masks["red_cup"].sum() >= 14 and masks["brown_wood"].sum() >= 30:
            perceived_terrain = "table_cup"
        elif masks["blue_struct"].sum() >= 55 and masks["slope_teal"].sum() < 120:
            perceived_terrain = "doorway_room"
        elif masks["slope_teal"].sum() >= 65 or masks["rough_sage"].sum() >= 90:
            perceived_terrain = "complex_rough"
        elif masks["orange_obs"].sum() >= 30 and masks["yellow_strip"].sum() >= 14:
            perceived_terrain = "low_obstacle"
        elif masks["orange_obs"].sum() >= 30:
            perceived_terrain = "pillars"
        elif masks["brown_wood"].sum() >= 80:
            perceived_terrain = "stairs"

        if expected_target == "cup":
            color = str(params.get("object_color", "red")).lower()
            cup_mask = masks["blue_struct"] if color == "blue" else masks["red_cup"]
            # Focus cup detection at tabletop & lifted height (-0.48m..+0.30m in torso frame; excludes floor ~ -0.87m)
            z_t = pts_torso[:, :, 2]
            cup_mask = cup_mask & (z_t > -0.48) & (z_t < 0.30)
            det, bearing, dist, pos3, cov = self._mask_centroid_3d(cup_mask, pts_torso, depth_hw, min_pixels=8, max_depth=4.5)
            confirmed = bool(det and 0.18 <= dist <= 4.0)
            reason = (
                f"视觉确认红色水杯：前方 {pos3[0]:.2f}m，侧偏 {pos3[1]:+.2f}m，方位 {math.degrees(bearing):+.1f}°"
                if confirmed and pos3 is not None
                else "正在第一视角扫描桌面水杯..."
            )
            return VisualAssessment(
                expected_target="cup",
                perceived_terrain="table_cup" if det else perceived_terrain,
                target_detected=det,
                visual_confirmed=confirmed,
                target_bearing_rad=bearing,
                target_distance_m=dist,
                target_pos_torso=pos3,
                corridor_bearing_rad=bearing if det else corridor_ang,
                front_clearance_m=center_c,
                left_clearance_m=left_c,
                right_clearance_m=right_c,
                pixel_coverage=cov,
                confidence=min(1.0, cov * 60.0) if det else 0.0,
                reason=reason,
            )

        if expected_target == "doorway":
            # Detect VERTICAL blue doorframe posts (above floor z_t > -0.45) + green interior beacon!
            z_t = pts_torso[:, :, 2]
            door_blue_mask = masks["blue_struct"] & (z_t > -0.45)
            det_blue, b_blue, d_blue, pos_blue, cov_blue = self._mask_centroid_3d(
                door_blue_mask, pts_torso, depth_hw, min_pixels=18, max_depth=6.0
            )
            det_green, b_green, d_green, pos_green, cov_green = self._mask_centroid_3d(
                masks["green_goal"], pts_torso, depth_hw, min_pixels=8, max_depth=6.5
            )
            # If both left and right doorframe posts are visible, midpoint between posts IS exact doorway center!
            opening_bearing = b_green if det_green else b_blue
            opening_dist = d_blue if det_blue else d_green
            opening_pos = pos_green if det_green else pos_blue
            if det_blue:
                cols = np.where(door_blue_mask.any(axis=0))[0]
                if cols.size >= 4:
                    u_mid = 0.5 * (float(cols[0]) + float(cols[-1]))
                    b_mid = -math.atan2(u_mid - self.cx, self.fx)
                    # Blend green interior beacon (most accurate when visible) with doorframe center
                    opening_bearing = 0.65 * b_green + 0.35 * b_mid if det_green else b_mid
            det = bool(det_blue or det_green)
            confirmed = bool(det and opening_dist < 6.0)
            reason = (
                f"视觉确认房间门口：距门约 {opening_dist:.2f}m，通道中心方位 {math.degrees(opening_bearing):+.1f}°"
                if confirmed
                else "正在第一视角搜索房间蓝色门框与入口通道..."
            )
            return VisualAssessment(
                expected_target="doorway",
                perceived_terrain="doorway_room" if det else perceived_terrain,
                target_detected=det,
                visual_confirmed=confirmed,
                target_bearing_rad=opening_bearing,
                target_distance_m=opening_dist,
                target_pos_torso=opening_pos,
                corridor_bearing_rad=opening_bearing if det else corridor_ang,
                front_clearance_m=center_c,
                left_clearance_m=left_c,
                right_clearance_m=right_c,
                pixel_coverage=cov_blue + cov_green,
                confidence=min(1.0, (cov_blue + cov_green) * 18.0) if det else 0.0,
                reason=reason,
                extra={"door_dist_m": round(d_blue, 3) if det_blue else None, "beacon_detected": det_green},
            )

        if expected_target == "hurdle":
            # Detect orange hurdle bar (low height near floor) + yellow takeoff strip + green goal
            z_t = pts_torso[:, :, 2]
            hurdle_mask = masks["orange_obs"] & (z_t < -0.25)
            det_h, b_h, d_h, pos_h, cov_h = self._mask_centroid_3d(hurdle_mask, pts_torso, depth_hw, min_pixels=8, max_depth=5.5)
            det_y, b_y, d_y, pos_y, cov_y = self._mask_centroid_3d(masks["yellow_strip"], pts_torso, depth_hw, min_pixels=8, max_depth=5.0)
            det_g, b_g, d_g, pos_g, _ = self._mask_centroid_3d(masks["green_goal"], pts_torso, depth_hw, min_pixels=6, max_depth=6.5)
            det = bool(det_h or det_y)
            dist = d_h if det_h else (d_y + 0.55 if det_y else 9.99)
            bearing = b_h if det_h else (b_y if det_y else (b_g if det_g else 0.0))
            pos3 = pos_h if det_h else ((pos_y[0] + 0.55, pos_y[1], pos_y[2]) if pos_y is not None else None)
            confirmed = bool(det and dist < 5.0)
            reason = (
                f"视觉确认低障碍栏：前方距离 {dist:.2f}m，方位 {math.degrees(bearing):+.1f}°（准备助跑起跳）"
                if confirmed
                else "正在第一视角确认前方障碍栏位置..."
            )
            return VisualAssessment(
                expected_target="hurdle",
                perceived_terrain="low_obstacle" if det else perceived_terrain,
                target_detected=det,
                visual_confirmed=confirmed,
                target_bearing_rad=bearing,
                target_distance_m=dist,
                target_pos_torso=pos3,
                corridor_bearing_rad=b_g if det_g else bearing,
                front_clearance_m=center_c,
                left_clearance_m=left_c,
                right_clearance_m=right_c,
                pixel_coverage=cov_h + cov_y,
                confidence=min(1.0, (cov_h + cov_y) * 28.0) if det else 0.0,
                reason=reason,
                extra={
                    "bar_detected": det_h,
                    "goal_detected": det_g,
                    "goal_dist_m": round(d_g, 3) if det_g else None,
                    "goal_bearing_rad": round(b_g, 4),
                },
            )

        if expected_target == "pillars":
            det_p, b_p, d_p, pos_p, cov_p = self._mask_centroid_3d(masks["orange_obs"], pts_torso, depth_hw, min_pixels=12, max_depth=6.0)
            det_g, b_g, d_g, pos_g, cov_g = self._mask_centroid_3d(masks["green_goal"], pts_torso, depth_hw, min_pixels=6, max_depth=7.5)
            # Find nearest individual orange pillar blob in front corridor for exact obstacle steering
            nearest_p_pos = pos_p
            nearest_p_dist = d_p
            nearest_p_bearing = b_p
            if det_p:
                num_lbl, lbls = cv2.connectedComponents(masks["orange_obs"].astype(np.uint8))
                best_x = 9.99
                for lid in range(1, num_lbl):
                    blob = (lbls == lid) & np.isfinite(depth_hw) & (depth_hw > 0.15) & (depth_hw < 5.5)
                    if int(blob.sum()) < 10:
                        continue
                    med = np.median(pts_torso[blob], axis=0)
                    if float(med[0]) < best_x:
                        best_x = float(med[0])
                        nearest_p_pos = (float(med[0]), float(med[1]), float(med[2]))
                        nearest_p_dist = float(math.hypot(max(0.05, float(med[0])), float(med[1])))
                        nearest_p_bearing = float(math.atan2(float(med[1]), max(0.05, float(med[0]))))
            det = bool(det_p or det_g)
            confirmed = bool(det)
            reason = (
                f"视觉确认柱阵障碍：最近障碍 {nearest_p_dist:.2f}m（方位 {math.degrees(nearest_p_bearing):+.1f}°），推荐通道 {math.degrees(corridor_ang):+.1f}°"
                if det_p
                else (f"视觉确认前方绿色目标点：距离 {d_g:.2f}m" if det_g else "正在扫描障碍柱与目标标志...")
            )
            return VisualAssessment(
                expected_target="pillars",
                perceived_terrain="pillars" if det_p else perceived_terrain,
                target_detected=det,
                visual_confirmed=confirmed,
                target_bearing_rad=b_g if det_g else corridor_ang,
                target_distance_m=d_g if det_g else nearest_p_dist,
                target_pos_torso=pos_g if det_g else nearest_p_pos,
                corridor_bearing_rad=corridor_ang,
                front_clearance_m=center_c,
                left_clearance_m=left_c,
                right_clearance_m=right_c,
                pixel_coverage=cov_p + cov_g,
                confidence=min(1.0, (cov_p + cov_g) * 20.0) if det else 0.0,
                reason=reason,
                extra={
                    "nearest_pillar_torso": [round(v, 3) for v in nearest_p_pos] if nearest_p_pos else None,
                    "nearest_pillar_dist_m": round(nearest_p_dist, 3) if det_p else None,
                    "goal_detected": det_g,
                    "goal_bearing_rad": round(b_g, 4) if det_g else 0.0,
                    "goal_dist_m": round(d_g, 3) if det_g else 9.99,
                },
            )

        if expected_target == "stairs":
            # Confirm brown stair treads + positive vertical elevation step in lower-center depth
            det_b, b_b, d_b, pos_b, cov_b = self._mask_centroid_3d(masks["brown_wood"], pts_torso, depth_hw, min_pixels=25, max_depth=4.5)
            # Measure floor-to-step elevation rise across near-to-mid lower band
            lower_z = pts_torso[int(self.H * 0.50) :, int(self.W * 0.25) : int(self.W * 0.75), 2]
            z_span = float(np.percentile(lower_z, 92) - np.percentile(lower_z, 8)) if lower_z.size else 0.0
            det = bool(det_b or z_span > 0.14)
            confirmed = bool(det)
            reason = (
                f"视觉确认楼梯台阶：前方距台阶 {d_b:.2f}m，高度落差观测 {z_span:.2f}m（切换至 WBC AlternatingStairs）"
                if confirmed
                else "正在第一视角确认楼梯台阶几何..."
            )
            return VisualAssessment(
                expected_target="stairs",
                perceived_terrain="stairs" if det else perceived_terrain,
                target_detected=det,
                visual_confirmed=confirmed,
                target_bearing_rad=b_b if det_b else 0.0,
                target_distance_m=d_b if det_b else 1.2,
                target_pos_torso=pos_b,
                corridor_bearing_rad=b_b if det_b else 0.0,
                front_clearance_m=center_c,
                left_clearance_m=left_c,
                right_clearance_m=right_c,
                pixel_coverage=cov_b,
                confidence=min(1.0, max(cov_b * 10.0, z_span * 2.5)) if det else 0.0,
                reason=reason,
                extra={"elevation_span_m": round(z_span, 3)},
            )

        if expected_target == "rough_course":
            # Complex terrain: confirm slope/rough/obstacle/stairs elevation cues
            rough_mask = masks["slope_teal"] | masks["rough_sage"] | masks["brown_wood"] | masks["orange_obs"]
            det_r, b_r, d_r, pos_r, cov_r = self._mask_centroid_3d(rough_mask, pts_torso, depth_hw, min_pixels=20, max_depth=6.0)
            lower_z = pts_torso[int(self.H * 0.45) :, int(self.W * 0.20) : int(self.W * 0.80), 2]
            z_span = float(np.percentile(lower_z, 90) - np.percentile(lower_z, 10)) if lower_z.size else 0.0
            confirmed = bool(det_r or z_span > 0.06)
            reason = (
                f"视觉确认复杂起伏地形：前方坡面/起伏区 {d_r:.2f}m，高度起伏 {z_span:.2f}m（启用 Low_Level_balance 动作组合）"
                if confirmed
                else "正在第一视角扫描复杂地形坡度与障碍特征..."
            )
            return VisualAssessment(
                expected_target="rough_course",
                perceived_terrain="complex_rough" if confirmed else perceived_terrain,
                target_detected=confirmed,
                visual_confirmed=confirmed,
                target_bearing_rad=b_r if det_r else 0.0,
                target_distance_m=d_r if det_r else 1.5,
                target_pos_torso=pos_r,
                corridor_bearing_rad=corridor_ang,
                front_clearance_m=center_c,
                left_clearance_m=left_c,
                right_clearance_m=right_c,
                pixel_coverage=cov_r,
                confidence=min(1.0, max(cov_r * 8.0, z_span * 4.0)) if confirmed else 0.0,
                reason=reason,
                extra={"elevation_span_m": round(z_span, 3)},
            )

        # Default: open_floor confirmation (flat standing, waving, vertical jump, walk, run, turn)
        min_clear = 0.20 if bool(params.get("stationary_gesture", False)) else 0.50
        confirmed = bool(center_c >= min_clear)
        reason = (
            f"视觉确认安全操作空间：前方净空 {center_c:.2f}m（允许执行动作）"
            if confirmed
            else f"前方存在近距障碍（{center_c:.2f}m），等待安全通道确认"
        )
        return VisualAssessment(
            expected_target="open_floor",
            perceived_terrain="flat",
            target_detected=True,
            visual_confirmed=confirmed,
            target_bearing_rad=0.0,
            target_distance_m=center_c,
            target_pos_torso=None,
            corridor_bearing_rad=corridor_ang,
            front_clearance_m=center_c,
            left_clearance_m=left_c,
            right_clearance_m=right_c,
            pixel_coverage=1.0,
            confidence=0.98 if confirmed else 0.35,
            reason=reason,
        )
