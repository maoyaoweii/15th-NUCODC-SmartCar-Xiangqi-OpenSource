#!/usr/bin/env python3
"""Global World Model, 4-ToF + IMU + Vision Sensor Fusion & Game-Theory Tactical Engine
for the 15th NUCODC SmartCar Xiangqi Competition (3000 x 2000 mm arena).

Zero PyTorch dependency (pure NumPy). Solves:
1. Self-localization `(x_mm, y_mm, theta_rad)` via 4-way high-mounted ToF (150-240mm height)
   ray-casting against the 3000x2000mm 300mm-walled arena + automatic opponent-occlusion rejection.
2. Rigid-body projection of camera-detected pieces & opponent car (from `infer_onnx_twostage.py`
   + `calibrate_camera.py`) into persistent global arena coordinates, including opponent velocity tracking.
3. Field-of-View (FOV) visibility cleanup: deletes remembered pieces that vanish inside the
   current camera view cone (e.g. pushed away by opponent), while retaining behind-robot memory.
4. Goal-zone safety classification (Zone A Wall Vault / Zone B Buffer / Zone C Edge Risk)
   and real-time Red/White score estimation.
5. Optimal Game-Theory Decision Engine (`docs/OPTIMAL_GAME_THEORY_STRATEGY.md`):
   - Opening symmetric-corner flank sweep (avoids head-on center collision)
   - Exact backside push-staging kinematics & wrap-around penalty
   - Smooth opponent TTA win-probability & collision-avoidance proximity gating
   - Unified zero-sum net-swing utility across Harvest/Cluster-Push, Zone-C Edge Rescue,
     Opportunistic Piggyback / Active Enemy-High Denial, Endgame 2x2 Minimax (Raid vs Recapture),
     and 60s Golden-Goal Sudden-Death Blitz.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Official 15th NUCODC Track 1 Arena Geometry (mm), origin at arena center:
# X in [-1500, +1500] (Red/Team-A goal on left [-1500, -1100], White/Team-B goal on right [+1100, +1500])
# Y in [-1000, +1000] (Goals span Y in [-300, +300])
ARENA_HALF_X = 1500.0
ARENA_HALF_Y = 1000.0
GOAL_DEPTH_MM = 400.0
GOAL_HALF_W_MM = 300.0
PIECE_DIAM_MM = 67.0

# Note: In V5.3 model labels, `black_*` corresponds to Team B (White-character official pieces).
SCORE_BY_CLASS = {
    "red_general": 10, "black_general": 10,
    "red_rook": 5, "black_rook": 5,
    "red_horse": 3, "red_cannon": 3, "black_horse": 3, "black_cannon": 3,
    "red_elephant": 2, "red_advisor": 2, "black_elephant": 2, "black_advisor": 2,
    "red_pawn": 1, "black_pawn": 1,
}


def ray_distance_to_arena_wall(x: float, y: float, angle_rad: float) -> float:
    """Exact distance from (x, y) inside [-1500,1500]x[-1000,1000] along ray `angle_rad` to 300mm boundary wall."""
    dx = math.cos(angle_rad)
    dy = math.sin(angle_rad)
    ts = []
    if abs(dx) > 1e-9:
        t_pos = (ARENA_HALF_X - x) / dx
        t_neg = (-ARENA_HALF_X - x) / dx
        for t in (t_pos, t_neg):
            if t > 0:
                ts.append(t)
    if abs(dy) > 1e-9:
        t_pos = (ARENA_HALF_Y - y) / dy
        t_neg = (-ARENA_HALF_Y - y) / dy
        for t in (t_pos, t_neg):
            if t > 0:
                ts.append(t)
    return min(ts) if ts else 0.0


class ArenaRayCastLocalizer:
    """Fuses wheel odometry + IMU yaw + 4-way high-mounted ToF (Front/Back/Left/Right) with occlusion rejection."""

    def __init__(
        self,
        init_x_mm: float = -1350.0,
        init_y_mm: float = -850.0,
        init_theta_rad: float = 0.0,
        sensor_offsets_mm: tuple[float, float, float, float] = (120.0, 120.0, 110.0, 110.0),
        max_range_mm: float = 3600.0,
        outlier_gate_mm: float = 160.0,
    ):
        self.x = float(init_x_mm)
        self.y = float(init_y_mm)
        self.theta = float(init_theta_rad)
        # Distance from robot center to Front, Back, Left, Right ToF emitters
        self.offsets = sensor_offsets_mm
        self.max_range_mm = max_range_mm
        self.outlier_gate_mm = outlier_gate_mm

    def predict_odometry(self, dx_body_mm: float, dy_body_mm: float, imu_theta_rad: float) -> None:
        """Predict pose from wheel encoders in robot frame + calibrated IMU absolute yaw."""
        self.theta = float(imu_theta_rad)
        c, s = math.cos(self.theta), math.sin(self.theta)
        self.x = float(np.clip(self.x + c * dx_body_mm - s * dy_body_mm, -ARENA_HALF_X + 80, ARENA_HALF_X - 80))
        self.y = float(np.clip(self.y + s * dx_body_mm + c * dy_body_mm, -ARENA_HALF_Y + 80, ARENA_HALF_Y - 80))

    def update_4tof(
        self,
        d_front_mm: float | None,
        d_back_mm: float | None,
        d_left_mm: float | None,
        d_right_mm: float | None,
        gain: float = 0.55,
    ) -> dict:
        """Correct (x, y) against 3000x2000mm walls while rejecting rays occluded by the opponent car.

        Every ToF ray hitting an opponent car returns a distance SHORTER than the wall ray prediction.
        We solve a fast gated Gauss-Newton step using only consistent non-occluded rays!
        """
        meas_list = [
            ("F", 0.0, self.offsets[0], d_front_mm),
            ("B", math.pi, self.offsets[1], d_back_mm),
            ("L", math.pi / 2.0, self.offsets[2], d_left_mm),
            ("R", -math.pi / 2.0, self.offsets[3], d_right_mm),
        ]

        valid_rays = []
        rejected_rays = []
        for tag, rel_ang, off_mm, d_raw in meas_list:
            if d_raw is None or d_raw <= 20.0 or d_raw >= self.max_range_mm:
                rejected_rays.append((tag, "out_of_range"))
                continue
            beam_ang = self.theta + rel_ang
            d_meas_center = d_raw + off_mm
            d_pred = ray_distance_to_arena_wall(self.x, self.y, beam_ang)
            residual = d_meas_center - d_pred  # Negative residual => obstacle/opponent closer than wall!
            if abs(residual) > self.outlier_gate_mm:
                reason = "opponent_occluded" if residual < -self.outlier_gate_mm else "glare_outlier"
                rejected_rays.append((tag, reason))
                continue
            valid_rays.append((tag, beam_ang, d_meas_center))

        # Iterative Gauss-Newton correction on (x, y) using valid wall rays (3 micro-steps)
        if len(valid_rays) >= 2:
            eps = 2.0
            cx, cy = self.x, self.y
            for _ in range(3):
                J = []
                r_vec = []
                for _, ang, d_meas in valid_rays:
                    d0 = ray_distance_to_arena_wall(cx, cy, ang)
                    jx = (ray_distance_to_arena_wall(cx + eps, cy, ang) - d0) / eps
                    jy = (ray_distance_to_arena_wall(cx, cy + eps, ang) - d0) / eps
                    J.append([jx, jy])
                    r_vec.append(d_meas - d0)
                Jm = np.array(J, dtype=np.float64)
                rv = np.array(r_vec, dtype=np.float64)
                H_mat = Jm.T @ Jm + np.eye(2) * 1e-4
                delta = np.linalg.solve(H_mat, Jm.T @ rv)
                delta = np.clip(delta, -80.0, 80.0)
                cx = float(np.clip(cx + gain * delta[0], -ARENA_HALF_X + 80, ARENA_HALF_X - 80))
                cy = float(np.clip(cy + gain * delta[1], -ARENA_HALF_Y + 80, ARENA_HALF_Y - 80))
            self.x, self.y = cx, cy

        return {
            "x_mm": round(self.x, 1),
            "y_mm": round(self.y, 1),
            "theta_deg": round(math.degrees(self.theta), 2),
            "used_rays": [v[0] for v in valid_rays],
            "rejected_rays": rejected_rays,
        }


@dataclass
class TrackedWorldPiece:
    piece_id: int
    x_mm: float
    y_mm: float
    cls_name: str
    score_pts: int
    conf: float
    last_seen_t: float
    hits: int = 1
    fov_misses: int = 0
    class_votes: dict[str, float] = field(default_factory=dict)


def classify_goal_zone(x_mm: float, y_mm: float, team: str) -> str:
    """Classify piece position relative to team's 400x600mm goal:
    - GOAL_A_SAFE : Deep wall vault (within 140mm of back wall, |y| <= 240mm)
    - GOAL_B_MID  : Mid buffer zone (140..280mm from back wall, |y| <= 240mm)
    - GOAL_C_EDGE : Risky boundary zone (inside goal but <120mm from front line or <60mm from side lines)
    - FIELD       : Outside team goal
    """
    depth = (x_mm - (-ARENA_HALF_X)) if team == "red" else (ARENA_HALF_X - x_mm)
    # Full 67mm projection must stay strictly inside [0, 400] x [-300, +300] (radius 33.5mm)
    rad = PIECE_DIAM_MM * 0.5
    if not (rad <= depth <= GOAL_DEPTH_MM - rad and abs(y_mm) <= GOAL_HALF_W_MM - rad):
        return "FIELD"
    if depth <= 140.0 and abs(y_mm) <= 240.0:
        return "GOAL_A_SAFE"
    if depth <= 280.0 and abs(y_mm) <= 240.0:
        return "GOAL_B_MID"
    return "GOAL_C_EDGE"


class XiangqiWorldModel:
    """Persistent global world map & zero-sum game-theory planner fusing self-pose + V5.3 vision."""

    def __init__(
        self,
        my_team: str = "red",
        cam_fov_deg: float = 78.0,
        cam_range_mm: float = 1800.0,
        v_cruise_mm_s: float = 650.0,
        v_push_mm_s: float = 420.0,
        v_opp_assumed_mm_s: float = 550.0,
    ):
        assert my_team in ("red", "black"), "my_team must be 'red' (Team A) or 'black' (Team B / White)"
        self.my_team = my_team
        self.opp_team = "black" if my_team == "red" else "red"
        self.cam_half_fov = math.radians(cam_fov_deg * 0.5)
        self.cam_range_mm = cam_range_mm
        self.v_cruise_mm_s = float(v_cruise_mm_s)
        self.v_push_mm_s = float(v_push_mm_s)
        self.v_opp_assumed_mm_s = float(v_opp_assumed_mm_s)
        self.pieces: dict[int, TrackedWorldPiece] = {}
        self.opponent_car: dict | None = None
        self._last_frame_t: float = 0.0
        self._next_id = 1

    def body_to_world(self, pose_x: float, pose_y: float, pose_theta: float, rel_x_mm: float, rel_y_mm: float) -> tuple[float, float]:
        """Convert camera/robot relative coords (x_forward=rel_y_mm, y_left=-rel_x_mm) to global arena coords.

        Note: `calibrate_camera.py` uses X_mm right, Y_mm forward; we convert cleanly to robot (fwd, left).
        """
        fwd = rel_y_mm
        left = -rel_x_mm
        c, s = math.cos(pose_theta), math.sin(pose_theta)
        wx = pose_x + c * fwd - s * left
        wy = pose_y + s * fwd + c * left
        return float(np.clip(wx, -ARENA_HALF_X, ARENA_HALF_X)), float(np.clip(wy, -ARENA_HALF_Y, ARENA_HALF_Y))

    def _in_camera_fov(self, pose_x: float, pose_y: float, pose_theta: float, wx: float, wy: float) -> bool:
        dx, dy = wx - pose_x, wy - pose_y
        dist = math.hypot(dx, dy)
        if dist < 180.0 or dist > self.cam_range_mm:
            return False
        ang = math.atan2(dy, dx)
        diff = (ang - pose_theta + math.pi) % (2.0 * math.pi) - math.pi
        return abs(diff) <= self.cam_half_fov * 0.85

    def ingest_vision_frame(self, pose_x: float, pose_y: float, pose_theta: float, frame_res: dict, now_t: float) -> None:
        """Fuse one frame of `infer_onnx_twostage.py` detections (with `--calib`) into global map."""
        self._last_frame_t = float(now_t)
        matched_ids = set()
        for det in frame_res.get("pieces", []):
            if "world_x_mm" not in det or "world_y_mm" not in det:
                continue
            wx, wy = self.body_to_world(pose_x, pose_y, pose_theta, det["world_x_mm"], det["world_y_mm"])
            cname = det["class"]
            conf = float(det["conf"])
            # Nearest-neighbor match within 75 mm (slightly larger than 1 piece diameter)
            best_id, best_d = None, 75.0
            for pid, tp in self.pieces.items():
                if pid in matched_ids:
                    continue
                d = math.hypot(wx - tp.x_mm, wy - tp.y_mm)
                if d < best_d:
                    best_d, best_id = d, pid
            if best_id is not None:
                tp = self.pieces[best_id]
                tp.x_mm = 0.6 * tp.x_mm + 0.4 * wx
                tp.y_mm = 0.6 * tp.y_mm + 0.4 * wy
                tp.class_votes[cname] = tp.class_votes.get(cname, 0.0) + conf
                tp.cls_name = max(tp.class_votes.items(), key=lambda kv: kv[1])[0]
                tp.score_pts = SCORE_BY_CLASS.get(tp.cls_name, 1)
                tp.conf = max(tp.conf * 0.7 + conf * 0.3, conf)
                tp.last_seen_t = now_t
                tp.hits += 1
                tp.fov_misses = 0
                matched_ids.add(best_id)
            else:
                pid = self._next_id
                self._next_id += 1
                self.pieces[pid] = TrackedWorldPiece(
                    piece_id=pid,
                    x_mm=wx,
                    y_mm=wy,
                    cls_name=cname,
                    score_pts=SCORE_BY_CLASS.get(cname, 1),
                    conf=conf,
                    last_seen_t=now_t,
                    class_votes={cname: conf},
                )
                matched_ids.add(pid)

        # Update opponent car position & EMA velocity estimate
        cars = frame_res.get("cars", [])
        if cars and "world_x_mm" in cars[0]:
            ox, oy = self.body_to_world(pose_x, pose_y, pose_theta, cars[0]["world_x_mm"], cars[0]["world_y_mm"])
            vx, vy = 0.0, 0.0
            if self.opponent_car is not None:
                dt = now_t - float(self.opponent_car.get("last_seen_t", now_t))
                if 0.03 <= dt <= 2.0:
                    raw_vx = (ox - float(self.opponent_car["x_mm"])) / dt
                    raw_vy = (oy - float(self.opponent_car["y_mm"])) / dt
                    spd = math.hypot(raw_vx, raw_vy)
                    if spd > 1200.0:
                        raw_vx *= 1200.0 / spd
                        raw_vy *= 1200.0 / spd
                    prev_vx = float(self.opponent_car.get("vx_mm_s", 0.0))
                    prev_vy = float(self.opponent_car.get("vy_mm_s", 0.0))
                    vx = 0.55 * prev_vx + 0.45 * raw_vx
                    vy = 0.55 * prev_vy + 0.45 * raw_vy
            self.opponent_car = {
                "x_mm": round(ox, 1),
                "y_mm": round(oy, 1),
                "vx_mm_s": round(vx, 1),
                "vy_mm_s": round(vy, 1),
                "last_seen_t": now_t,
            }

        # FOV visibility cleanup: if a piece SHOULD be visible right in front of us but wasn't seen 3x, prune it
        to_delete = []
        for pid, tp in self.pieces.items():
            if pid in matched_ids:
                continue
            if self._in_camera_fov(pose_x, pose_y, pose_theta, tp.x_mm, tp.y_mm):
                tp.fov_misses += 1
                if tp.fov_misses >= 3:
                    to_delete.append(pid)
            elif (now_t - tp.last_seen_t) > 35.0:
                to_delete.append(pid)
        for pid in to_delete:
            del self.pieces[pid]

    def scoreboard(self) -> dict:
        my_score, opp_score = 0, 0
        zone_counts = {"GOAL_A_SAFE": 0, "GOAL_B_MID": 0, "GOAL_C_EDGE": 0}
        for tp in self.pieces.values():
            team = "red" if tp.cls_name.startswith("red_") else "black"
            z = classify_goal_zone(tp.x_mm, tp.y_mm, team)
            if z != "FIELD":
                if team == self.my_team:
                    my_score += tp.score_pts
                    zone_counts[z] += 1
                else:
                    opp_score += tp.score_pts
        return {"my_score": my_score, "opp_score": opp_score, "my_goal_zones": zone_counts}

    def _compute_push_plan(
        self,
        pose_x: float,
        pose_y: float,
        px: float,
        py: float,
        gx: float,
        gy: float,
        stage_dist_mm: float = 160.0,
    ) -> tuple[tuple[float, float], float, float]:
        """Compute backside staging point (behind piece relative to goal) and realistic cycle time."""
        dx_g = gx - px
        dy_g = gy - py
        d_push = max(1.0, math.hypot(dx_g, dy_g))
        ux, uy = dx_g / d_push, dy_g / d_push

        # Staging point lies behind piece along -u so robot pushes cleanly toward goal
        sx = float(np.clip(px - stage_dist_mm * ux, -ARENA_HALF_X + 110.0, ARENA_HALF_X - 110.0))
        sy = float(np.clip(py - stage_dist_mm * uy, -ARENA_HALF_Y + 110.0, ARENA_HALF_Y - 110.0))

        # Check whether robot is on the wrong (goal-facing) side of the piece and needs a wrap detour
        rel_x, rel_y = pose_x - px, pose_y - py
        dot_front = rel_x * ux + rel_y * uy
        wrap_mm = 260.0 if dot_front > 35.0 else 0.0
        turn_s = 1.2 if dot_front > 35.0 else 0.65

        d_to_stage = math.hypot(sx - pose_x, sy - pose_y) + wrap_mm
        t_to_stage = d_to_stage / self.v_cruise_mm_s + turn_s
        t_push = (d_push + stage_dist_mm) / self.v_push_mm_s + 0.55  # Includes end-deceleration & reverse unhook
        return (sx, sy), t_to_stage, t_to_stage + t_push

    def _contest_win_prob(self, px: float, py: float, t_me_stage: float, now_t: float | None = None) -> float:
        """Smooth win-probability factor based on opponent ETA and anti-collision proximity gate."""
        if self.opponent_car is None:
            return 1.0
        ref_t = self._last_frame_t if now_t is None else float(now_t)
        age = max(0.0, ref_t - float(self.opponent_car.get("last_seen_t", ref_t)))
        if age > 6.0:
            return 1.0

        ox = float(self.opponent_car["x_mm"])
        oy = float(self.opponent_car["y_mm"])
        vx = float(self.opponent_car.get("vx_mm_s", 0.0))
        vy = float(self.opponent_car.get("vy_mm_s", 0.0))

        # Short-horizon opponent extrapolation (capped at 0.5s to stay robust to turns)
        dt_ext = min(0.5, age)
        ox_p = float(np.clip(ox + vx * dt_ext, -ARENA_HALF_X, ARENA_HALF_X))
        oy_p = float(np.clip(oy + vy * dt_ext, -ARENA_HALF_Y, ARENA_HALF_Y))

        d_opp = math.hypot(px - ox_p, py - oy_p)
        # Anti-foul proximity gate: avoid colliding into opponent car already on the piece
        prox_factor = 0.08 if d_opp < 260.0 else (0.55 if d_opp < 360.0 else 1.0)

        # Effective opponent approach speed toward piece (velocity alignment + symmetric turn overhead)
        eff_speed = self.v_opp_assumed_mm_s
        if d_opp > 1.0:
            closing_v = ((px - ox_p) * vx + (py - oy_p) * vy) / d_opp
            eff_speed = float(np.clip(self.v_opp_assumed_mm_s + 0.35 * closing_v, 320.0, 820.0))
        opp_turn_s = 0.0 if d_opp < 260.0 else 0.85
        t_opp = d_opp / eff_speed + opp_turn_s
        delta_t = t_opp - t_me_stage
        p_tta = 1.0 / (1.0 + math.exp(-1.5 * max(-5.0, min(5.0, delta_t))))
        return float(p_tta * prox_factor)

    def _find_corridor_companions(
        self,
        primary: TrackedWorldPiece,
        gx: float,
        gy: float,
        half_width_mm: float = 95.0,
        max_own_companions: int = 2,
    ) -> tuple[list[TrackedWorldPiece], list[TrackedWorldPiece]]:
        """Find collinear own pieces (for Cluster Push) and enemy >=5pt pieces (opportunistic piggyback denial)."""
        dx_g = gx - primary.x_mm
        dy_g = gy - primary.y_mm
        seg_len = math.hypot(dx_g, dy_g)
        if seg_len < 120.0:
            return [], []
        ux, uy = dx_g / seg_len, dy_g / seg_len

        own_comp: list[tuple[float, TrackedWorldPiece]] = []
        opp_piggy: list[tuple[float, TrackedWorldPiece]] = []
        for pid, tp in self.pieces.items():
            if pid == primary.piece_id:
                continue
            rx = tp.x_mm - primary.x_mm
            ry = tp.y_mm - primary.y_mm
            proj = rx * ux + ry * uy
            if proj <= 35.0 or proj >= seg_len - 120.0:
                continue
            perp = abs(-rx * uy + ry * ux)
            if perp > half_width_mm:
                continue
            if tp.cls_name.startswith(self.my_team + "_"):
                if classify_goal_zone(tp.x_mm, tp.y_mm, self.my_team) == "FIELD":
                    own_comp.append((proj, tp))
            elif tp.score_pts >= 5:
                opp_piggy.append((proj, tp))

        own_comp.sort(key=lambda item: item[0])
        opp_piggy.sort(key=lambda item: item[0])
        return [t for _, t in own_comp[:max_own_companions]], [t for _, t in opp_piggy[:2]]

    def recommend_next_action(
        self,
        pose_x: float,
        pose_y: float,
        time_left_s: float,
        golden_goal: bool = False,
        now_t: float | None = None,
    ) -> dict:
        """Select highest zero-sum utility tactical action for 120s Regular Match or 60s Golden-Goal Sudden Death."""
        my_goal_x = -ARENA_HALF_X + 75.0 if self.my_team == "red" else ARENA_HALF_X - 75.0  # Zone A Vault center
        opp_goal_x = ARENA_HALF_X - 180.0 if self.my_team == "red" else -ARENA_HALF_X + 180.0
        sb = self.scoreboard()
        score_diff = sb["my_score"] - sb["opp_score"]
        slot_y = [-160.0, 0.0, 160.0][sb["my_goal_zones"]["GOAL_A_SAFE"] % 3]

        # 0. Opening symmetric-corner flank sweep (first ~8s if still near start zone & map is unpopulated)
        start_x = -1350.0 if self.my_team == "red" else 1350.0
        start_y = -850.0 if self.my_team == "red" else 850.0
        if not golden_goal and time_left_s >= 112.0 and math.hypot(pose_x - start_x, pose_y - start_y) < 420.0 and len(self.pieces) < 3:
            # Default non-crossing outside flank: Red takes South (+320, -240), White takes North (-320, +240)
            flank_x = 320.0 if self.my_team == "red" else -320.0
            flank_y = -240.0 if self.my_team == "red" else 240.0
            reason = "opening_symmetric_flank"
            if self.opponent_car is not None:
                # If opponent breaks symmetry and cuts into our flank, mirror to the vacated flank!
                if (self.my_team == "red" and self.opponent_car["y_mm"] < -100.0) or (
                    self.my_team == "black" and self.opponent_car["y_mm"] > 100.0
                ):
                    flank_y = -flank_y
                    reason = "opening_mirror_flank_counter"
            return {
                "action": "OPENING_FLANK_SWEEP",
                "waypoint_xy_mm": [flank_x, flank_y],
                "drop_slot_xy_mm": [round(my_goal_x, 1), slot_y],
                "score_diff": score_diff,
                "reason": reason,
            }

        # 1. Golden-Goal Sudden Death (60s): ignore values & denial, minimize time to push 1 own piece across line
        if golden_goal:
            gg_candidates = []
            for tp in self.pieces.values():
                if not tp.cls_name.startswith(self.my_team + "_"):
                    continue
                if classify_goal_zone(tp.x_mm, tp.y_mm, self.my_team) != "FIELD":
                    continue
                # In golden goal, target shallower safe cross (+120mm inside goal line) for minimal transit time
                gg_goal_x = (-ARENA_HALF_X + 260.0) if self.my_team == "red" else (ARENA_HALF_X - 260.0)
                gg_goal_y = float(np.clip(tp.y_mm, -210.0, 210.0))
                stage_xy, t_stage, t_total = self._compute_push_plan(pose_x, pose_y, tp.x_mm, tp.y_mm, gg_goal_x, gg_goal_y)
                p_win = self._contest_win_prob(tp.x_mm, tp.y_mm, t_stage, now_t=now_t)
                utility = (1.0 * max(0.5, tp.conf) * max(0.25, p_win)) / max(0.5, t_total)
                gg_candidates.append((utility, t_total, p_win, stage_xy, (gg_goal_x, gg_goal_y), tp))
            if not gg_candidates:
                return {"action": "PATROL_SCAN", "waypoint_xy_mm": [0.0, 0.0], "score_diff": score_diff}
            gg_candidates.sort(key=lambda item: -item[0])
            best_u, est_t, p_win, stage_xy, drop_xy, bp = gg_candidates[0]
            return {
                "action": "GOLDEN_BLITZ",
                "target_piece_id": bp.piece_id,
                "target_class": bp.cls_name,
                "score_pts": bp.score_pts,
                "utility": round(best_u, 3),
                "est_time_s": round(est_t, 1),
                "win_prob": round(p_win, 2),
                "target_xy_mm": [round(bp.x_mm, 1), round(bp.y_mm, 1)],
                "push_staging_xy_mm": [round(stage_xy[0], 1), round(stage_xy[1], 1)],
                "drop_slot_xy_mm": [round(drop_xy[0], 1), round(drop_xy[1], 1)],
                "score_diff": score_diff,
                "reason": "golden_goal_fastest_own_piece",
            }

        # 2. Regular Match (120s): Build unified zero-sum action candidates (pts / s)
        action_candidates: list[tuple[float, dict]] = []

        # 2a. Endgame opponent-goal raid (last 28s when trailing/tied and opponent goal holds >= 8 pts)
        if time_left_s <= 28.0 and score_diff <= 2:
            opp_goal_pieces = [
                tp for tp in self.pieces.values()
                if tp.cls_name.startswith(self.opp_team + "_")
                and classify_goal_zone(tp.x_mm, tp.y_mm, self.opp_team) != "FIELD"
            ]
            raid_val = sum(tp.score_pts for tp in opp_goal_pieces)
            if raid_val >= 8:
                best_opp = max(opp_goal_pieces, key=lambda p: p.score_pts)
                sweep_out_x = (ARENA_HALF_X - 620.0) if self.my_team == "red" else (-ARENA_HALF_X + 620.0)
                sweep_out_y = -480.0 if best_opp.y_mm <= 0 else 480.0
                stage_xy, t_stage, t_raid = self._compute_push_plan(
                    pose_x, pose_y, best_opp.x_mm, best_opp.y_mm, sweep_out_x, sweep_out_y
                )
                if time_left_s >= t_raid + 1.0:
                    # Trailing urgency boost when behind or tied in endgame
                    urgency = 1.35 if score_diff <= 0 else 1.05
                    u_raid = (raid_val * urgency) / max(1.0, t_raid)
                    action_candidates.append((
                        u_raid,
                        {
                            "action": "RAID_OPPONENT_GOAL",
                            "target_piece_id": best_opp.piece_id,
                            "target_class": best_opp.cls_name,
                            "expected_swing_pts": raid_val,
                            "utility": round(u_raid, 3),
                            "est_time_s": round(t_raid, 1),
                            "target_xy_mm": [round(best_opp.x_mm, 1), round(best_opp.y_mm, 1)],
                            "push_staging_xy_mm": [round(stage_xy[0], 1), round(stage_xy[1], 1)],
                            "drop_slot_xy_mm": [round(sweep_out_x, 1), round(sweep_out_y, 1)],
                            "score_diff": score_diff,
                            "reason": "endgame_trailing_goal_raid",
                        },
                    ))

        # Check if opponent is threatening our half in late game (for rapid Recapture Counter)
        opp_in_my_half = False
        if self.opponent_car is not None:
            ox = float(self.opponent_car["x_mm"])
            opp_in_my_half = (ox < -350.0) if self.my_team == "red" else (ox > 350.0)

        # 2b. Own pieces: Harvest / Cluster Push, Zone-C Edge Rescue, and Late-Game Recapture Counter
        for tp in self.pieces.values():
            if not tp.cls_name.startswith(self.my_team + "_"):
                continue
            z = classify_goal_zone(tp.x_mm, tp.y_mm, self.my_team)
            if z in ("GOAL_A_SAFE", "GOAL_B_MID"):
                continue

            if z == "GOAL_C_EDGE":
                # Rapidly secure risky edge piece deep into Zone A Wall Vault
                stage_xy, t_stage, t_nudge = self._compute_push_plan(
                    pose_x, pose_y, tp.x_mm, tp.y_mm, my_goal_x, float(np.clip(tp.y_mm, -180.0, 180.0)), stage_dist_mm=110.0
                )
                if time_left_s < t_nudge + 0.8:
                    continue
                risk_gain = 0.75 if (time_left_s <= 25.0 or opp_in_my_half) else 0.65
                u_sec = (risk_gain * tp.score_pts * tp.conf) / max(0.8, t_nudge)
                action_candidates.append((
                    u_sec,
                    {
                        "action": "SECURE_GOAL_EDGE",
                        "target_piece_id": tp.piece_id,
                        "target_class": tp.cls_name,
                        "score_pts": tp.score_pts,
                        "utility": round(u_sec, 3),
                        "est_time_s": round(t_nudge, 1),
                        "win_prob": 1.0,
                        "target_xy_mm": [round(tp.x_mm, 1), round(tp.y_mm, 1)],
                        "push_staging_xy_mm": [round(stage_xy[0], 1), round(stage_xy[1], 1)],
                        "drop_slot_xy_mm": [round(my_goal_x, 1), round(float(np.clip(tp.y_mm, -180.0, 180.0)), 1)],
                        "score_diff": score_diff,
                        "reason": "secure_zone_c_into_zone_a_vault",
                    },
                ))
                continue

            # Field own piece: compute exact backside push plan + collinear companions + win_prob
            stage_xy, t_stage, t_cycle = self._compute_push_plan(pose_x, pose_y, tp.x_mm, tp.y_mm, my_goal_x, slot_y)
            if time_left_s < t_cycle + 1.5:
                continue  # Horizon feasibility gate: don't start impossible late-game trips

            p_win = self._contest_win_prob(tp.x_mm, tp.y_mm, t_stage, now_t=now_t)
            own_comp, opp_piggy = self._find_corridor_companions(tp, my_goal_x, slot_y)
            own_val = tp.score_pts * tp.conf + sum(c.score_pts * c.conf * 0.85 for c in own_comp)
            piggy_val = 0.40 * sum(o.score_pts * o.conf for o in opp_piggy)

            # Late-game leading recapture bonus if piece sits right outside our goal while opponent threatens
            dist_to_my_goal = abs(tp.x_mm - my_goal_x)
            is_recapture = (time_left_s <= 25.0 and score_diff > 2 and opp_in_my_half and dist_to_my_goal < 750.0)
            recap_mult = 1.25 if is_recapture else 1.0

            u_harv = ((own_val + piggy_val) * p_win * recap_mult) / max(0.8, t_cycle)
            act_name = "RECAPTURE_COUNTER" if is_recapture else ("CLUSTER_PUSH" if own_comp else "HARVEST_HIGH_VALUE")
            action_candidates.append((
                u_harv,
                {
                    "action": act_name,
                    "target_piece_id": tp.piece_id,
                    "target_class": tp.cls_name,
                    "score_pts": tp.score_pts,
                    "cluster_piece_ids": [tp.piece_id] + [c.piece_id for c in own_comp],
                    "piggyback_opp_ids": [o.piece_id for o in opp_piggy],
                    "utility": round(u_harv, 3),
                    "est_time_s": round(t_cycle, 1),
                    "win_prob": round(p_win, 2),
                    "target_xy_mm": [round(tp.x_mm, 1), round(tp.y_mm, 1)],
                    "push_staging_xy_mm": [round(stage_xy[0], 1), round(stage_xy[1], 1)],
                    "drop_slot_xy_mm": [round(my_goal_x, 1), slot_y],
                    "score_diff": score_diff,
                    "reason": "late_recapture_counter" if is_recapture else ("collinear_cluster_push" if own_comp else "zero_sum_harvest"),
                },
            ))

        # 2c. Active denial of dangerous enemy General (10pt) / Rook (5pt) sitting near opponent's goal
        if time_left_s > 15.0:
            for tp in self.pieces.values():
                if not tp.cls_name.startswith(self.opp_team + "_") or tp.score_pts < 5:
                    continue
                if classify_goal_zone(tp.x_mm, tp.y_mm, self.opp_team) != "FIELD":
                    continue
                d_to_opp_goal = math.hypot(opp_goal_x - tp.x_mm, 0.0 - tp.y_mm)
                if d_to_opp_goal > 900.0:
                    continue
                # Shove dangerous enemy piece away from opponent goal toward our side / far corner
                shove_x = -600.0 if self.my_team == "red" else 600.0
                shove_y = -750.0 if tp.y_mm <= 0 else 750.0
                stage_xy, t_stage, t_deny = self._compute_push_plan(pose_x, pose_y, tp.x_mm, tp.y_mm, shove_x, shove_y)
                if time_left_s < t_deny + 2.0:
                    continue
                p_win = self._contest_win_prob(tp.x_mm, tp.y_mm, t_stage, now_t=now_t)
                # Urgency alpha in [0.45, 0.65]: higher when enemy big piece is right on their doorstep
                alpha_deny = 0.45 + 0.20 * max(0.0, 1.0 - d_to_opp_goal / 900.0)
                u_deny = (alpha_deny * tp.score_pts * tp.conf * p_win) / max(1.0, t_deny)
                action_candidates.append((
                    u_deny,
                    {
                        "action": "DENY_ENEMY_HIGH",
                        "target_piece_id": tp.piece_id,
                        "target_class": tp.cls_name,
                        "score_pts": tp.score_pts,
                        "utility": round(u_deny, 3),
                        "est_time_s": round(t_deny, 1),
                        "win_prob": round(p_win, 2),
                        "target_xy_mm": [round(tp.x_mm, 1), round(tp.y_mm, 1)],
                        "push_staging_xy_mm": [round(stage_xy[0], 1), round(stage_xy[1], 1)],
                        "drop_slot_xy_mm": [shove_x, shove_y],
                        "score_diff": score_diff,
                        "reason": "deny_dangerous_enemy_high_value",
                    },
                ))

        if not action_candidates:
            # Patrol near own goal if leading late, otherwise center scan
            patrol_xy = [(-950.0 if self.my_team == "red" else 950.0), 0.0] if (time_left_s <= 25.0 and score_diff > 2) else [0.0, 0.0]
            return {"action": "PATROL_SCAN", "waypoint_xy_mm": patrol_xy, "score_diff": score_diff}

        action_candidates.sort(key=lambda item: -item[0])
        return action_candidates[0][1]


def _self_test() -> None:
    print("=== 1. 4-ToF + IMU Ray-Cast Localization (with Opponent Occlusion on Left ToF) ===")
    true_x, true_y, true_theta = -420.0, 210.0, math.radians(28.0)
    loc = ArenaRayCastLocalizer(init_x_mm=-470.0, init_y_mm=175.0, init_theta_rad=true_theta)
    dF = ray_distance_to_arena_wall(true_x, true_y, true_theta) - loc.offsets[0]
    dB = ray_distance_to_arena_wall(true_x, true_y, true_theta + math.pi) - loc.offsets[1]
    dL_occluded = 350.0  # Opponent car blocks Left ToF!
    dR = ray_distance_to_arena_wall(true_x, true_y, true_theta - math.pi / 2) - loc.offsets[3]
    for _ in range(4):
        st = loc.update_4tof(dF, dB, dL_occluded, dR)
    err = math.hypot(loc.x - true_x, loc.y - true_y)
    print(f"  True=({true_x}, {true_y}) -> Est=({st['x_mm']}, {st['y_mm']}) | err={err:.2f} mm | used={st['used_rays']} rej={st['rejected_rays']}")
    assert err < 5.0 and any(r[0] == "L" and r[1] == "opponent_occluded" for r in st["rejected_rays"])

    print("=== 2. Opening Symmetric Flank Sweep & Mirror Counter ===")
    wm_open = XiangqiWorldModel(my_team="red")
    act_open = wm_open.recommend_next_action(-1350.0, -850.0, time_left_s=119.5)
    print("  Opening Default :", act_open)
    assert act_open["action"] == "OPENING_FLANK_SWEEP" and act_open["waypoint_xy_mm"][1] < 0
    wm_open.opponent_car = {"x_mm": 400.0, "y_mm": -320.0, "vx_mm_s": -500.0, "vy_mm_s": 0.0, "last_seen_t": 1.0}
    act_open_cnt = wm_open.recommend_next_action(-1350.0, -850.0, time_left_s=118.5)
    print("  Opening Counter :", act_open_cnt)
    assert act_open_cnt["action"] == "OPENING_FLANK_SWEEP" and act_open_cnt["waypoint_xy_mm"][1] > 0

    print("=== 3. Global World Map Projection, Zero-Sum Utility, Cluster Push & Endgame Minimax ===")
    wm = XiangqiWorldModel(my_team="red")
    fake_frame = {
        "cars": [{"world_x_mm": 400.0, "world_y_mm": 1200.0}],
        "pieces": [
            {"class": "red_general", "conf": 0.92, "world_x_mm": 50.0, "world_y_mm": 600.0},
            {"class": "red_pawn", "conf": 0.90, "world_x_mm": -30.0, "world_y_mm": 300.0},
            {"class": "black_general", "conf": 0.91, "world_x_mm": 0.0, "world_y_mm": 1900.0},  # Inside White/Team-B goal!
        ],
    }
    wm.ingest_vision_frame(-500.0, 0.0, 0.0, fake_frame, now_t=10.0)
    act_reg = wm.recommend_next_action(-500.0, 0.0, time_left_s=95.0, golden_goal=False)
    act_gg = wm.recommend_next_action(-500.0, 0.0, time_left_s=55.0, golden_goal=True)
    act_end = wm.recommend_next_action(-500.0, 0.0, time_left_s=18.0, golden_goal=False)
    print("  Regular Match (95s left) :", act_reg)
    print("  Golden Goal (55s left)   :", act_gg)
    print("  Endgame Raid (18s left)  :", act_end)
    assert act_reg["target_class"] == "red_general" and "push_staging_xy_mm" in act_reg
    assert act_gg["action"] == "GOLDEN_BLITZ" and act_gg["target_class"] == "red_pawn"
    assert act_end["action"] == "RAID_OPPONENT_GOAL"

    print("=== 4. Contested Piece Avoidance & Zone-C Edge Rescue ===")
    wm2 = XiangqiWorldModel(my_team="red")
    # Opponent is sitting right on top of Red General (10pt), while Red Rook (5pt) is completely uncontested
    wm2.pieces = {
        1: TrackedWorldPiece(1, 300.0, 200.0, "red_general", 10, 0.95, 20.0),
        2: TrackedWorldPiece(2, -100.0, -250.0, "red_rook", 5, 0.93, 20.0),
    }
    wm2.opponent_car = {"x_mm": 350.0, "y_mm": 220.0, "vx_mm_s": -200.0, "vy_mm_s": 0.0, "last_seen_t": 20.0}
    wm2._last_frame_t = 20.0
    act_dodge = wm2.recommend_next_action(-400.0, -200.0, time_left_s=80.0)
    print("  Avoid Contested Piece    :", act_dodge)
    assert act_dodge["target_class"] == "red_rook"

    # Red General lands in risky Zone-C edge near goal line -> should immediately secure into Zone A
    wm2.pieces[3] = TrackedWorldPiece(3, -1180.0, 0.0, "red_general", 10, 0.95, 21.0)
    act_sec = wm2.recommend_next_action(-900.0, 0.0, time_left_s=60.0)
    print("  Zone-C Edge Rescue       :", act_sec)
    assert act_sec["action"] == "SECURE_GOAL_EDGE" and act_sec["target_piece_id"] == 3

    print("=== 5. Collinear Cluster Push & Active Enemy-King Denial ===")
    wm3 = XiangqiWorldModel(my_team="red")
    wm3.pieces = {
        1: TrackedWorldPiece(1, 100.0, -160.0, "red_rook", 5, 0.94, 30.0),
        2: TrackedWorldPiece(2, -400.0, -160.0, "red_horse", 3, 0.92, 30.0),
    }
    act_cluster = wm3.recommend_next_action(320.0, -160.0, time_left_s=70.0)
    print("  Collinear Cluster Push   :", act_cluster)
    assert act_cluster["action"] == "CLUSTER_PUSH" and set(act_cluster["cluster_piece_ids"]) == {1, 2}

    wm4 = XiangqiWorldModel(my_team="red")
    wm4.pieces = {
        1: TrackedWorldPiece(1, 950.0, 40.0, "black_general", 10, 0.95, 40.0),  # Enemy 10pt General right on their doorstep
        2: TrackedWorldPiece(2, -100.0, 650.0, "red_pawn", 1, 0.90, 40.0),
    }
    act_deny = wm4.recommend_next_action(750.0, 40.0, time_left_s=50.0)
    print("  Active Enemy-King Denial :", act_deny)
    assert act_deny["action"] == "DENY_ENEMY_HIGH" and act_deny["target_class"] == "black_general"
    print("ALL WORLD MODEL & GAME-THEORY SELF-TESTS PASSED!")


if __name__ == "__main__":
    _self_test()
