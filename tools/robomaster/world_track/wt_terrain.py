"""Terrain model for the world_track harness: analytic height field + surface attributes + geometry.

Kinematic terrain carrier (v4 S1 has no wheel-ground contact physics): the robot z / pitch / roll
joints are written from this height field, and surface attributes (slope, rough, ice, narrow walls,
pillars) scale / perturb the commanded velocity and push the kinematic base out of collisions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from wt_common import StadiumTrack

# Shared 2-D collision envelope (metres).  Visual pillar radius is seg.params["pillars"][i][2];
# the robot footprint is represented by a 0.165 m radial inflation around the robot base point,
# so contact occurs at centre-distance = visual_radius + PILLAR_CONTACT_INFLATION_M.
PILLAR_CONTACT_INFLATION_M = 0.165
ROBOT_HALF_W_M = 0.105


@dataclass
class Seg:
    kind: str            # ramp_up | ramp_down | stairs_up | stairs_down | platform | rough | ice | narrow | pillars | flat
    u0: float
    u1: float
    params: dict = field(default_factory=dict)


def rough_noise(u: float, delta: float, A: float) -> float:
    a = 0.5 + 0.5 * math.sin(2 * math.pi * (u * 2.6 + 0.31 * math.sin(delta * 11.0)))
    b = 0.55 + 0.45 * math.sin(2 * math.pi * u * 4.7 + 1.3)
    c = 0.60 + 0.40 * math.cos(2 * math.pi * delta * 7.0 + u * 3.0)
    return A * a * b * c


@dataclass
class TerrainState:
    height: float = 0.0
    slope_x: float = 0.0
    slope_y: float = 0.0
    kind: str = "flat"
    speed: float = 1.0
    ice: bool = False
    rough_A: float = 0.0
    narrow_w: float | None = None
    on_track: bool = True


class LaneTerrain:
    def __init__(self, track: StadiumTrack, segments: dict, robot_half_w_m: float = ROBOT_HALF_W_M):
        self.track = track
        self.segments = segments                    # {"bottom": [Seg...], "top": [Seg...]}
        self.robot_half_w = float(robot_half_w_m)   # official S1 width 240 mm -> 0.120 m
        self.last_pillar_key = None                 # (side, seg_index, pillar_index) set by collide()

    # ---- raw height (no finite difference) ----
    def _eval_seg(self, seg: Seg, u: float, delta: float, st: TerrainState):
        if u < seg.u0 or u > seg.u1:
            return None
        ln = seg.u1 - seg.u0
        t = (u - seg.u0) / ln
        k = seg.kind
        if k == "ramp_up":
            H = seg.params["H"]
            return H * t, "ramp", 1.0 / (1.0 + 1.8 * H / ln)
        if k == "ramp_down":
            H = seg.params["H"]
            return H * (1.0 - t), "ramp", 1.0 / (1.0 + 1.0 * H / ln)
        if k == "stairs_up":
            n = int(seg.params["n"]); H = seg.params["H"]; hs = H / n
            kk = min(n - 1, max(0, int(t * n)))
            return (kk + 1) * hs, "stairs", 0.85
        if k == "stairs_down":
            n = int(seg.params["n"]); H = seg.params["H"]; hs = H / n
            kk = min(n - 1, max(0, int(t * n)))
            return H - (kk + 1) * hs, "stairs", 0.90
        if k == "platform":
            return seg.params.get("H", 0.0), "platform", 1.0
        if k == "curved_ramp":
            H = seg.params["H"]
            h = H * (0.5 - 0.5 * math.cos(2.0 * math.pi * t))   # smooth arc: zero slope at both ends
            return h, "curved_ramp", 1.0 / (1.0 + 1.2 * H / ln)
        if k == "start_gate":
            return None
        if k == "rough":
            A = seg.params["A"]
            return rough_noise(u, delta, A), "rough", 0.80
        if k == "ice":
            return 0.0, "ice", 0.92
        if k == "narrow":
            return 0.0, "narrow", 0.92
        if k == "pillars":
            return 0.0, "pillars", 1.0
        if k == "flat":
            return 0.0, "flat", 1.0
        return None

    def height_at(self, x: float, y: float) -> float:
        s, d = self.track.project(x, y)
        r = self.track.straight_uv(s, d)
        if r is None:
            return 0.0
        side, u, delta = r
        h = 0.0
        for seg in self.segments.get(side, []):
            out = self._eval_seg(seg, u, delta, TerrainState())
            if out is not None and out[0] > h:
                h = out[0]
        return h

    def eval(self, x: float, y: float) -> TerrainState:
        st = TerrainState()
        s, d = self.track.project(x, y)
        r = self.track.straight_uv(s, d)
        if r is None:
            return st
        side, u, delta = r
        st.on_track = abs(delta) <= self.track.width / 2.0
        h = 0.0
        speed = 1.0
        for seg in self.segments.get(side, []):
            out = self._eval_seg(seg, u, delta, st)
            if out is None:
                continue
            hh, kind, sf = out
            speed = min(speed, sf)
            if hh >= h and hh > 0:
                h = hh
            if kind == "ice":
                st.ice = True
            if kind == "rough":
                st.rough_A = max(st.rough_A, seg.params["A"])
            if kind == "narrow":
                st.narrow_w = seg.params["width"]
            if hh > 0 or kind in ("ice", "rough", "narrow", "ramp", "curved_ramp", "stairs", "platform", "pillars"):
                st.kind = kind
        st.height = h
        st.speed = speed
        eps = 0.025
        st.slope_x = (self.height_at(x + eps, y) - self.height_at(x - eps, y)) / (2 * eps)
        st.slope_y = (self.height_at(x, y + eps) - self.height_at(x, y - eps)) / (2 * eps)
        return st

    # ---- collision / push-back (walls of the narrow bridge, pillars) ----
    def collide(self, x: float, y: float):
        """Return (x_new, y_new, wall_hit, pillar_hit)."""
        s, d = self.track.project(x, y)
        r = self.track.straight_uv(s, d)
        if r is None:
            return x, y, False, False
        self.last_pillar_key = None
        side, u, delta = r
        wall_hit = False
        pillar_hit = False
        robot_half_w = self.robot_half_w
        for si, seg in enumerate(self.segments.get(side, [])):
            if not (seg.u0 - 0.12 <= u <= seg.u1 + 0.12):
                continue
            if seg.kind == "narrow":
                wb = seg.params["width"]
                lim = wb / 2.0 - robot_half_w
                if abs(delta) > lim:
                    delta = math.copysign(lim, delta)
                    wall_hit = True
                    u = min(max(u, seg.u0), seg.u1)
                    x, y = self.track.uv_to_xy(side, u, delta)
            elif seg.kind == "pillars":
                for pi, (u_p, d_p, rad) in enumerate(seg.params["pillars"]):
                    du, dd = u - u_p, delta - d_p
                    dist = math.hypot(du, dd)
                    rmin = rad + PILLAR_CONTACT_INFLATION_M
                    if dist < rmin:
                        if dist < 1e-6:
                            du, dd, dist = 0.0, 1.0, 1.0
                        u = u_p + du / dist * rmin
                        delta = d_p + dd / dist * rmin
                        if not pillar_hit:
                            self.last_pillar_key = (side, si, pi)
                        pillar_hit = True
                        x, y = self.track.uv_to_xy(side, u, delta)
        return x, y, wall_hit, pillar_hit

    # ---- geometry XML (lane origin already added by caller through slot) ----
    def geoms_xml(self, lane: str, slot: tuple[float, float], seeds: dict) -> str:
        out = []
        L, R, w = self.track.L, self.track.R, self.track.width
        sx, sy = slot

        def box(x, y, z, hx, hy, hz, mat, quat=None, name=""):
            q = f' quat="{quat:.6f} 0 0 0"' if quat is not None else ""
            out.append(
                f'<geom name="{lane}_{name}" type="box" pos="{sx + x:.5f} {sy + y:.5f} {z:.5f}" '
                f'size="{hx:.5f} {hy:.5f} {hz:.5f}"{q} material="{mat}"/>'
            )

        # centre-line marker strips on both straights (visual loop guide)
        box(0.0, -R, 0.003, L / 2, 0.014, 0.003, "wt_marker", name="mk_b")
        box(0.0, R, 0.003, L / 2, 0.014, 0.003, "wt_marker", name="mk_t")

        side_sign = {"bottom": 1.0, "top": -1.0}
        for side in ("bottom", "top"):
            for si, seg in enumerate(self.segments.get(side, [])):
                u0, u1 = seg.u0, seg.u1
                ln = u1 - u0
                uc = 0.5 * (u0 + u1)
                xc, yc = self.track.uv_to_xy(side, uc, 0.0)
                k = seg.kind
                nm = f"{side}_{si}"
                if k in ("ramp_up", "ramp_down"):
                    H = seg.params["H"]
                    Lg = math.hypot(ln, H)
                    thick = 0.05
                    alpha = math.atan2(H, ln)
                    dx = 1.0 if side == "bottom" else -1.0
                    dz = H if k == "ramp_up" else -H
                    beta = -math.atan2(dz, dx * ln)
                    qw, qy = math.cos(beta / 2), math.sin(beta / 2)
                    out.append(
                        f'<geom name="{lane}_{nm}" type="box" pos="{sx + xc:.5f} {sy + yc:.5f} {H / 2:.5f}" '
                        f'size="{Lg / 2:.5f} {w / 2:.5f} {thick / 2:.5f}" quat="{qw:.6f} 0 {qy:.6f} 0" material="wt_ramp"/>'
                    )
                elif k == "curved_ramp":
                    H = seg.params["H"]
                    dx = 1.0 if side == "bottom" else -1.0
                    ns = 24
                    du = ln / ns
                    thick = 0.035
                    for kk in range(ns):
                        uk = u0 + (kk + 0.5) * du
                        tk = (uk - u0) / ln
                        hc = H * (0.5 - 0.5 * math.cos(2.0 * math.pi * tk))
                        ua = max(u0, uk - 0.5 * du)
                        ub = min(u1, uk + 0.5 * du)
                        ta = (ua - u0) / ln
                        tb = (ub - u0) / ln
                        ha = H * (0.5 - 0.5 * math.cos(2.0 * math.pi * ta))
                        hb = H * (0.5 - 0.5 * math.cos(2.0 * math.pi * tb))
                        beta = -math.atan2(hb - ha, dx * (ub - ua))
                        qw, qy = math.cos(beta / 2.0), math.sin(beta / 2.0)
                        xk, yk = self.track.uv_to_xy(side, uk, 0.0)
                        zk = hc + 0.002 - 0.5 * thick
                        out.append(
                            f'<geom name="{lane}_{nm}_{kk}" type="box" pos="{sx + xk:.5f} {sy + yk:.5f} {zk:.5f}" '
                            f'size="{(ub - ua) * 0.58:.5f} {w / 2:.5f} {thick / 2:.5f}" '
                            f'quat="{qw:.6f} 0 {qy:.6f} 0" material="wt_ramp"/>'
                        )
                elif k == "start_gate":
                    ed = float(seg.params.get("exit_delta", 0.17))
                    ug = 0.5 * (u0 + u1)
                    for sgn in (-1.0, 1.0):
                        xg, yg = self.track.uv_to_xy(side, ug + 0.02, sgn * ed)
                        box(xg, yg, 0.004, 0.085, 0.012, 0.004, "wt_marker", name=f"{nm}_lane{'p' if sgn > 0 else 'n'}")
                    for pi, dp in enumerate((-0.34, 0.0, 0.34)):
                        xp, yp = self.track.uv_to_xy(side, ug, dp)
                        box(xp, yp, 0.20, 0.020, 0.018, 0.20, "wt_wall", name=f"{nm}_post{pi}")
                    for gi, gc in enumerate((-ed, ed)):
                        xb, yb = self.track.uv_to_xy(side, ug, gc)
                        box(xb, yb, 0.40, 0.020, 0.15, 0.015, "wt_wall", name=f"{nm}_lintel{gi}")
                elif k in ("stairs_up", "stairs_down"):
                    n = int(seg.params["n"]); H = seg.params["H"]; hs = H / n; du = ln / n
                    for kk in range(n):
                        uk = u0 + (kk + 0.5) * du
                        xk, yk = self.track.uv_to_xy(side, uk, 0.0)
                        top = (kk + 1) * hs if k == "stairs_up" else H - kk * hs
                        box(xk, yk, top / 2, du / 2, w / 2, top / 2, "wt_step", name=f"{nm}_{kk}")
                elif k == "platform":
                    H = seg.params.get("H", 0.0)
                    box(xc, yc, H / 2, ln / 2, w / 2, H / 2, "wt_plat", name=nm)
                elif k == "rough":
                    A = seg.params["A"]
                    box(xc, yc, 0.006, ln / 2, w / 2, 0.006, "wt_rough", name=nm + "_base")
                    nb = max(3, int(ln / 0.10))
                    du = ln / nb
                    for kk in range(nb):
                        uk = u0 + (kk + 0.5) * du
                        lat = (w * 0.24) * (1 if kk % 2 == 0 else -1)
                        xk, yk = self.track.uv_to_xy(side, uk, lat)
                        hh = max(0.018, rough_noise(uk, lat, A))
                        box(xk, yk, hh / 2, du * 0.42, w * 0.22, hh / 2, "wt_bump", name=f"{nm}_{kk}")
                elif k == "ice":
                    box(xc, yc, 0.004, ln / 2, w / 2, 0.004, "wt_ice", name=nm)
                elif k == "narrow":
                    wb = seg.params["width"]
                    for sgn in (+1, -1):
                        xw, yw = self.track.uv_to_xy(side, uc, sgn * (wb / 2 + 0.02))
                        box(xw, yw, 0.085, ln / 2, 0.02, 0.085, "wt_wall", name=f"{nm}_{'l' if sgn > 0 else 'r'}")
                elif k == "pillars":
                    for pi, (u_p, d_p, rad) in enumerate(seg.params["pillars"]):
                        xp, yp = self.track.uv_to_xy(side, u_p, d_p)
                        out.append(
                            f'<geom name="{lane}_{nm}_{pi}" type="cylinder" pos="{sx + xp:.5f} {sy + yp:.5f} 0.16" '
                            f'size="{rad:.4f} 0.16" material="wt_pillar"/>'
                        )
        return "\n        ".join(out)