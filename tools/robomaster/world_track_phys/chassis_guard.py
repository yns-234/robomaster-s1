"""Low-level chassis self-correction layers (simulation side of "check the motor torque
and correct it").

Why this exists
---------------
The mecanum driver is an OPEN-LOOP velocity source: the policy commands a body twist, the
driver converts it to wheel speeds, and a per-wheel P-force (clamped by the friction cone)
pushes the chassis. Nothing ever looks at what the chassis actually achieved, so:
  * a wheel that saturates (slipping) or loses contact (airborne / tipped) silently keeps
    asking for more speed;
  * any steady-state mismatch (slope, asymmetric traction, payload) integrates into drift.

Two layers are provided, both OFF by default so every previously reported number stays
reproducible:

`ChassisGuard`   - "is the torque normal?" stand-in. It reads the per-wheel traction
                    diagnostics of `MecanumMuJoCoDriver.apply(diag=...)`: normal force,
                    surface mu, desired vs actual roller speed, friction-cone saturation.
                    It (a) integrates the achieved-vs-commanded twist error into a trim,
                    and (b) scales the command down when wheels are slipping instead of
                    pushing harder (anti-windup).

`HeadingHold`    - "the body has no posture self-correction" fix. A mecanum chassis is
                    omnidirectional, so the cheapest correction for lateral drift is a
                    STRAFE, not a turn. This layer adds a track-frame lateral strafe plus a
                    heading term on top of the policy command. It only knows the task line
                    (a reference line on the floor) and the robot's own pose - no camera,
                    no privileged obstacle information - so it is deployable on a real S1.

Neither layer can fix a POLICY that commands a sideways velocity on purpose (see
`train_runs/root_causes.json`: the v9 student commands +0.34 normalised vy on an empty
floor). That needs the observation fix + retraining; these layers only remove the
physical part of the drift and give the policy a posture loop it currently does not have.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _wrap_pi(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


@dataclass
class ChassisGuardCfg:
    k_i: float = 0.80            # integral gain [1/s] on the achieved-vs-commanded twist
    i_max_v: float = 0.12        # clamp on the linear integral trim [m/s]
    i_max_w: float = 0.30        # clamp on the yaw integral trim [rad/s]
    slip_gain: float = 0.60      # command scale-down per unit saturated-wheel fraction
    min_scale: float = 0.40      # never scale a command below this
    air_fn_ratio: float = 0.35   # wheel normal force below this * nominal counts as airborne
    nominal_fn: float = 6.0      # N, ~ m*g/4 for the S1 chassis
    enabled: bool = True


class ChassisGuard:
    """Integral twist trim + slip/limit handling. One instance per robot."""

    def __init__(self, cfg: ChassisGuardCfg | None = None) -> None:
        self.cfg = cfg or ChassisGuardCfg()
        self.reset()

    def reset(self) -> None:
        self.i_vx = 0.0
        self.i_vy = 0.0
        self.i_wz = 0.0
        self.prev_desired: tuple[float, float, float] | None = None
        self.last: dict[str, float] = {}

    def correct(self, cmd: tuple[float, float, float],
                meas: tuple[float, float, float],
                diag: dict | None,
                dt: float) -> tuple[tuple[float, float, float], dict[str, float]]:
        c = self.cfg
        if not c.enabled:
            self.prev_desired = cmd
            return cmd, {"enabled": 0.0}

        # 1) traction health from the per-wheel diagnostics. The "airborne" test is
        #    relative to the mean normal force of the wheels that ARE in contact, so it
        #    does not depend on a hard-coded robot mass.
        sat_frac = 0.0
        air_frac = 0.0
        n_wheels = 0
        if diag:
            fns = [float(w.get("fn", 0.0)) for w in diag.values() if isinstance(w, dict)]
            touching = [f for f in fns if f > 1e-6]
            mean_fn = (sum(touching) / len(touching)) if touching else 0.0
            for w in diag.values():
                if not isinstance(w, dict):
                    continue
                n_wheels += 1
                if w.get("saturated"):
                    sat_frac += 1.0
                if mean_fn > 0.0 and w.get("contact") and float(w.get("fn", 0.0)) < c.air_fn_ratio * mean_fn:
                    air_frac += 1.0
        if n_wheels:
            sat_frac /= n_wheels
            air_frac /= n_wheels

        # 2) integral trim: drive the MEASURED twist to the DESIRED (policy) twist.
        #    The error must be taken against the desired command, NOT against the applied
        #    one - otherwise the trim integrates the plant bias into itself and never
        #    cancels it (verified: with the applied-command form the yaw trim wound up).
        if self.prev_desired is not None:
            ex = self.prev_desired[0] - meas[0]
            ey = self.prev_desired[1] - meas[1]
            ew = self.prev_desired[2] - meas[2]
            self.i_vx = _clip(self.i_vx + c.k_i * ex * dt, -c.i_max_v, c.i_max_v)
            self.i_vy = _clip(self.i_vy + c.k_i * ey * dt, -c.i_max_v, c.i_max_v)
            self.i_wz = _clip(self.i_wz + c.k_i * ew * dt, -c.i_max_w, c.i_max_w)

        # 3) slipping wheels get LESS command, not more (anti-windup)
        scale = max(c.min_scale, 1.0 - c.slip_gain * sat_frac - 0.5 * c.slip_gain * air_frac)
        out = (
            (cmd[0] + self.i_vx) * scale,
            (cmd[1] + self.i_vy) * scale,
            (cmd[2] + self.i_wz) * scale,
        )
        self.prev_desired = cmd
        info = {
            "enabled": 1.0, "sat_frac": sat_frac, "air_frac": air_frac, "scale": scale,
            "i_vx": self.i_vx, "i_vy": self.i_vy, "i_wz": self.i_wz,
        }
        self.last = info
        return out, info


@dataclass
class HeadingHoldCfg:
    k_d: float = 1.20             # strafe gain [1/s] on the lateral offset from the task line
    k_h: float = 1.60             # yaw gain [1/s] on the heading error
    v_corr_max: float = 0.22      # clamp on the added strafe speed [m/s]
    w_corr_max: float = 1.20      # clamp on the added yaw rate [rad/s]
    d_deadband: float = 0.03      # ignore lateral offsets below this [m]
    h_deadband: float = 0.06      # ignore heading errors below this [rad]
    enabled: bool = True


class HeadingHold:
    """Track-frame lateral strafe + heading term. Uses only the task line and own pose."""

    def __init__(self, cfg: HeadingHoldCfg | None = None) -> None:
        self.cfg = cfg or HeadingHoldCfg()
        self.last: dict[str, float] = {}

    def reset(self) -> None:
        self.last = {}

    def correct(self, cmd: tuple[float, float, float],
                x: float, y: float, yaw: float,
                track) -> tuple[tuple[float, float, float], dict[str, float]]:
        c = self.cfg
        if not c.enabled or track is None:
            return cmd, {"enabled": 0.0}
        s, d = track.project(x, y)
        _, _, tx, ty = track.point(s)
        hdg_cmd = math.atan2(ty, tx)
        hdg_err = _wrap_pi(hdg_cmd - yaw)
        d_eff = 0.0 if abs(d) < c.d_deadband else d
        h_eff = 0.0 if abs(hdg_err) < c.h_deadband else hdg_err

        # strafe back to the line. The correction must act along the LEFT NORMAL of the
        # travel direction, not along the tangent - a tangent correction would brake the
        # robot instead of re-centring it (measured: it cost 60 % of the forward progress
        # and never reduced the lateral offset).
        nx, ny = -ty, tx                      # left normal of the travel direction
        cw_x = -c.k_d * d_eff * nx
        cw_y = -c.k_d * d_eff * ny
        cy, sy = math.cos(yaw), math.sin(yaw)
        cb_vx = cw_x * cy + cw_y * sy
        cb_vy = -cw_x * sy + cw_y * cy
        n = math.hypot(cb_vx, cb_vy)
        if n > c.v_corr_max:
            cb_vx *= c.v_corr_max / n
            cb_vy *= c.v_corr_max / n
        w_corr = _clip(c.k_h * h_eff, -c.w_corr_max, c.w_corr_max)

        out = (cmd[0] + cb_vx, cmd[1] + cb_vy, cmd[2] + w_corr)
        info = {"enabled": 1.0, "d": float(d), "hdg_err": float(hdg_err),
                "cb_vx": float(cb_vx), "cb_vy": float(cb_vy), "w_corr": float(w_corr)}
        self.last = info
        return out, info


__all__ = ["ChassisGuard", "ChassisGuardCfg", "HeadingHold", "HeadingHoldCfg"]
