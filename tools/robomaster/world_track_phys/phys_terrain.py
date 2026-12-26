"""Real-physics MuJoCo terrain builder for RoboMaster S1 v5.

Unlike `tools/robomaster/world_track/wt_terrain.py` (which only overwrites
kinematic z/roll/pitch from a formula), every terrain segment here emits genuine
solid MuJoCo collision geometry (`contype=1, conaffinity=1`):
  - `curved_ramp` : multi-segment smooth cosine arch (continuous tangent, zero
                    end step so S1's ~3.3 cm clearance never catches)
  - `ramp_up` / `platform` / `ramp_down` : solid boxes at real climbable slope
  - `bumps`       : real 1.0-1.8 cm rounded speed-bumps (replaces impossible
                    5-22 cm vertical stairs from the kinematic prototype)
  - `ice`         : thin +0.8 mm slab with `friction="0.08 0.001 0.0001"` so
                    only wheels touching the slab lose traction
  - `rough`       : staggered low-relief cobble ribs (6-12 mm) producing real
                    chassis pitch/roll and IMU vibration
  - `narrow`      : solid physical side guardrails with verified S1 clearance
  - `pillars`     : solid vertical cylinder bollards
  - `start_gate`  : solid central divider forming two alternating launch exits
  - `crates`      : movable `<freejoint>` light boxes for pushing/interaction

Visual colors clearly indicate surface types while keeping geometry primitive
(no heavy STL meshes) so 20 independent copies fit easily in 8 GB VRAM.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

_WT_DIR = Path(__file__).resolve().parents[1] / "world_track"
if str(_WT_DIR) not in sys.path:
    sys.path.insert(0, str(_WT_DIR))

from wt_common import StadiumTrack  # noqa: E402

# Official S1 width is 240 mm -> half-width 0.120 m; collision envelope used in
# narrow-corridor checks and 2D BFS reachability.
ROBOT_HALF_W_M: float = 0.120
PILLAR_CLEARANCE_M: float = 0.165  # conservative radius from chassis center


@dataclass
class PhysSeg:
    kind: str
    u0: float
    u1: float
    params: dict = field(default_factory=dict)


def _pose_xy_yaw(track: StadiumTrack, side: str, u: float, delta: float):
    x, y = track.uv_to_xy(side, u, delta)
    yaw = 0.0 if side == "bottom" else math.pi
    return x, y, yaw


def emit_segment_xml(
    track: StadiumTrack,
    side: str,
    seg: PhysSeg,
    lane_prefix: str,
    seg_idx: int,
    *,
    offset_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[list[str], list[str]]:
    """Return `(world_geom_xml_lines, dynamic_body_xml_lines)` for one segment."""
    ox, oy = offset_xy
    geoms: list[str] = []
    bodies: list[str] = []
    ln = seg.u1 - seg.u0
    w_half = track.width / 2.0
    base_name = f"{lane_prefix}{side}_{seg_idx}_{seg.kind}"
    yaw = 0.0 if side == "bottom" else math.pi

    def add_box(name: str, u: float, d: float, z: float, sx: float, sy: float, sz: float,
                rgba: str, pitch: float = 0.0, friction: str = "1.0 0.005 0.0001") -> None:
        x, y, _ = _pose_xy_yaw(track, side, u, d)
        geoms.append(
            f'    <geom name="{name}" type="box" pos="{x + ox:.5f} {y + oy:.5f} {z:.5f}" '
            f'size="{sx:.5f} {sy:.5f} {sz:.5f}" euler="0 {pitch:.6f} {yaw:.6f}" '
            f'contype="1" conaffinity="1" friction="{friction}" rgba="{rgba}"/>'
        )

    k = seg.kind
    if k == "curved_ramp":
        H = float(seg.params["H"])
        n = int(seg.params.get("n_slices", 10))
        half_thick = 0.015
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            u_a, u_b = seg.u0 + t0 * ln, seg.u0 + t1 * ln
            h_a = H * (0.5 - 0.5 * math.cos(2.0 * math.pi * t0))
            h_b = H * (0.5 - 0.5 * math.cos(2.0 * math.pi * t1))
            du = u_b - u_a
            dh = h_b - h_a
            seg_len = math.hypot(du, dh)
            ang = math.atan2(dh, du)  # positive climb along +u
            u_mid = 0.5 * (u_a + u_b)
            h_mid = 0.5 * (h_a + h_b)
            # Offset box center downward along surface normal so top face sits at h_mid.
            cx_u = u_mid + half_thick * math.sin(ang)
            cz = h_mid - half_thick * math.cos(ang)
            # Right-hand +Y pitch: negative pitch tilts local +X upward (+Z).
            add_box(
                f"{base_name}_{i}", cx_u, 0.0, cz,
                0.5 * seg_len + 0.004, w_half * 0.96, half_thick,
                "0.68 0.58 0.42 1", pitch=-ang, friction="1.05 0.005 0.0001",
            )
    elif k == "ramp_up":
        H = float(seg.params["H"])
        ang = math.atan2(H, ln)
        half_thick = 0.02
        seg_len = math.hypot(ln, H)
        cx_u = 0.5 * (seg.u0 + seg.u1) + half_thick * math.sin(ang)
        cz = 0.5 * H - half_thick * math.cos(ang)
        add_box(
            base_name, cx_u, 0.0, cz,
            0.5 * seg_len + 0.003, w_half * 0.96, half_thick,
            "0.72 0.55 0.34 1", pitch=-ang, friction="1.05 0.005 0.0001",
        )
    elif k == "ramp_down":
        H = float(seg.params["H"])
        ang = math.atan2(-H, ln)
        half_thick = 0.02
        seg_len = math.hypot(ln, H)
        cx_u = 0.5 * (seg.u0 + seg.u1) + half_thick * math.sin(ang)
        cz = 0.5 * H - half_thick * math.cos(ang)
        add_box(
            base_name, cx_u, 0.0, cz,
            0.5 * seg_len + 0.003, w_half * 0.96, half_thick,
            "0.58 0.62 0.40 1", pitch=-ang, friction="1.05 0.005 0.0001",
        )
    elif k == "platform":
        H = float(seg.params["H"])
        half_thick = max(0.02, 0.5 * H)
        add_box(
            base_name, 0.5 * (seg.u0 + seg.u1), 0.0, H - half_thick,
            0.5 * ln + 0.003, w_half * 0.96, half_thick,
            "0.55 0.55 0.60 1", friction="1.0 0.005 0.0001",
        )
    elif k == "bumps":
        # Real S1-climbable speed bumps (1.0-1.8 cm radius cylinders sunk into floor).
        n_b = int(seg.params.get("n", 3))
        h = float(seg.params.get("h", 0.014))
        rad = float(seg.params.get("radius", 0.045))
        for i in range(n_b):
            u = seg.u0 + (i + 0.5) * ln / n_b
            x, y, _ = _pose_xy_yaw(track, side, u, 0.0)
            cz = h - rad
            geoms.append(
                f'    <geom name="{base_name}_{i}" type="cylinder" '
                f'pos="{x + ox:.5f} {y + oy:.5f} {cz:.5f}" '
                f'size="{rad:.5f} {w_half * 0.92:.5f}" '
                f'euler="{math.pi / 2:.6f} 0 {yaw:.6f}" '
                f'contype="1" conaffinity="1" friction="1.0 0.005 0.0001" '
                f'rgba="0.92 0.72 0.12 1"/>'
            )
    elif k == "ice":
        # Thin +0.8 mm slab ensures wheel contact resolves strictly against ice mu.
        add_box(
            base_name, 0.5 * (seg.u0 + seg.u1), 0.0, -0.0042,
            0.5 * ln, w_half * 0.96, 0.0050,
            "0.42 0.80 0.96 0.92", friction="0.08 0.001 0.0001",
        )
    elif k == "rough":
        amp = float(seg.params.get("A", 0.010))
        n_rows = int(seg.params.get("n_rows", 8))
        for i in range(n_rows):
            u = seg.u0 + (i + 0.5) * ln / n_rows
            h_i = amp * (0.6 + 0.4 * abs(math.sin(i * 1.9 + 0.4)))
            d_off = 0.08 * math.sin(i * 2.3)
            rad = max(0.018, h_i * 2.2)
            cz = h_i - rad
            x, y, _ = _pose_xy_yaw(track, side, u, d_off)
            geoms.append(
                f'    <geom name="{base_name}_{i}" type="capsule" '
                f'pos="{x + ox:.5f} {y + oy:.5f} {cz:.5f}" '
                f'size="{rad:.5f} {w_half * 0.55:.5f}" '
                f'euler="{math.pi / 2:.6f} 0 {yaw:.6f}" '
                f'contype="1" conaffinity="1" friction="0.95 0.005 0.0001" '
                f'rgba="0.48 0.42 0.36 1"/>'
            )
    elif k == "narrow":
        nw = float(seg.params["width"])
        rail_half_t = 0.018
        rail_h = 0.06
        for sgn, tag in ((1.0, "L"), (-1.0, "R")):
            d_rail = sgn * (0.5 * nw + rail_half_t)
            add_box(
                f"{base_name}_{tag}", 0.5 * (seg.u0 + seg.u1), d_rail, rail_h,
                0.5 * ln, rail_half_t, rail_h,
                "0.78 0.25 0.20 1", friction="0.35 0.005 0.0001",
            )
    elif k == "pillars":
        for pi, (u_p, d_p, r_p) in enumerate(seg.params["pillars"]):
            x, y, _ = _pose_xy_yaw(track, side, float(u_p), float(d_p))
            geoms.append(
                f'    <geom name="{base_name}_{pi}" type="cylinder" '
                f'pos="{x + ox:.5f} {y + oy:.5f} 0.14" size="{float(r_p):.5f} 0.14" '
                f'contype="1" conaffinity="1" friction="0.45 0.005 0.0001" '
                f'rgba="0.88 0.32 0.16 1"/>'
            )
    elif k == "start_gate":
        # Central divider creates two alternating side exits without blocking center sightline.
        add_box(
            f"{base_name}_mid", 0.5 * (seg.u0 + seg.u1), 0.0, 0.055,
            0.5 * ln, 0.018, 0.055,
            "0.22 0.52 0.88 1", friction="0.4 0.005 0.0001",
        )
    elif k == "crates":
        for ci, item in enumerate(seg.params.get("items", [])):
            u_c, d_c, half_sz, mass = item
            x, y, _ = _pose_xy_yaw(track, side, float(u_c), float(d_c))
            bodies.append(
                f'    <body name="{base_name}_{ci}" pos="{x + ox:.5f} {y + oy:.5f} {float(half_sz):.5f}">\n'
                f'      <freejoint name="{base_name}_{ci}_j"/>\n'
                f'      <geom name="{base_name}_{ci}_g" type="box" '
                f'size="{float(half_sz):.5f} {float(half_sz):.5f} {float(half_sz):.5f}" '
                f'mass="{float(mass):.4f}" contype="1" conaffinity="1" '
                f'friction="0.35 0.005 0.0001" rgba="0.86 0.56 0.18 1"/>\n'
                f'    </body>'
            )
    elif k == "flat":
        pass
    else:
        raise ValueError(f"Unknown physical terrain kind: {k!r}")
    return geoms, bodies


def emit_outer_walls_xml(
    track: StadiumTrack,
    lane_prefix: str,
    *,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    wall_h: float = 0.06,
    wall_t: float = 0.02,
    n_arc: int = 12,
) -> list[str]:
    """Emit solid outer/inner perimeter walls around the stadium loop."""
    ox, oy = offset_xy
    geoms: list[str] = []
    hw = 0.5 * track.width + wall_t
    rgba = "0.28 0.30 0.34 0.85"
    for side, y_sign in (("bottom", -1.0), ("top", 1.0)):
        for d_sgn, tag in ((1.0, "in"), (-1.0, "out")):
            yc = y_sign * track.R + d_sgn * hw
            geoms.append(
                f'    <geom name="{lane_prefix}wall_{side}_{tag}" type="box" '
                f'pos="{ox:.5f} {yc + oy:.5f} {wall_h:.5f}" '
                f'size="{0.5 * track.L:.5f} {wall_t:.5f} {wall_h:.5f}" '
                f'contype="1" conaffinity="1" friction="0.3 0.005 0.0001" rgba="{rgba}"/>'
            )
    # Semicircle turns approximated by short tangent wall boxes (outer ring only keeps center clear).
    r_outer = track.R + hw
    for end_name, cx, th0 in (("right", 0.5 * track.L, -0.5 * math.pi), ("left", -0.5 * track.L, 0.5 * math.pi)):
        for i in range(n_arc):
            t0 = th0 + math.pi * i / n_arc
            t1 = th0 + math.pi * (i + 1) / n_arc
            tm = 0.5 * (t0 + t1)
            seg_half = r_outer * math.sin(0.5 * math.pi / n_arc) + 0.004
            px = cx + r_outer * math.cos(tm) + ox
            py = r_outer * math.sin(tm) + oy
            yaw = tm + 0.5 * math.pi
            geoms.append(
                f'    <geom name="{lane_prefix}wall_{end_name}_{i}" type="box" '
                f'pos="{px:.5f} {py:.5f} {wall_h:.5f}" '
                f'size="{seg_half:.5f} {wall_t:.5f} {wall_h:.5f}" '
                f'euler="0 0 {yaw:.6f}" contype="1" conaffinity="1" '
                f'friction="0.3 0.005 0.0001" rgba="{rgba}"/>'
            )
    return geoms


__all__ = ["PILLAR_CLEARANCE_M", "PhysSeg", "ROBOT_HALF_W_M", "emit_outer_walls_xml", "emit_segment_xml"]
