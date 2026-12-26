"""Per-wheel anisotropic mecanum physics model for RoboMaster S1 v5.

How it matches a real mecanum robot without 48 unstable roller hinges:
  - In `robomaster_s1_v5_phys.xml`, the four wheel collision cylinders provide
    exact geometric support, suspension-free contact impulses, obstacle bumps,
    and low baseline sliding friction (so passive rollers do not lock strafing).
  - For every active wheel-ground contact, `MecanumMuJoCoDriver` reads the real
    contact normal force `F_n`, contact point `p`, surface normal `n`, and the
    effective surface friction `mu` (so an ice slab with `priority=1, friction=0.08`
    immediately cuts traction on only the wheels touching ice!).
  - It computes the 45-degree roller traction direction `d_i` (X-configuration)
    and applies a Coulomb-cone-clamped ground reaction force `f_i * d_i` at the
    actual contact point `p` via `mujoco.mj_applyFT`.
  - Never overwrites `qpos`; zero contact => zero drive force (airborne).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

# CAD-derived wheel dimensions (from meshes_v5/wheel_geometry.json).
WHEEL_RADIUS_M: float = 0.05754
HALF_WHEELBASE_M: float = 0.1100
HALF_TRACK_M: float = 0.09392
YAW_EFF_ARM_M: float = HALF_WHEELBASE_M + HALF_TRACK_M

WHEEL_NAMES: tuple[str, ...] = ("fl", "fr", "rl", "rr")
WHEEL_ACT_NAMES: tuple[str, ...] = tuple(f"act_wheel_{n}" for n in WHEEL_NAMES)
WHEEL_GEOM_NAMES: tuple[str, ...] = tuple(f"wheel_{n}_col" for n in WHEEL_NAMES)
# X-configuration mecanum roller thrust signs (s_i in d_i ~ e_x + s_i * e_y):
#   command +vy (strafe left): fl -, fr +, rl +, rr -
#   command +wz (CCW yaw):     fl -, fr +, rl -, rr +
# Verify: r_fl=(+L, +W), f_fl ~ (-1, -1) -> r x f_z = -L + W < 0 (Wait: let's check!)
# Let's derive cleanly:
#   wheel_fl at (+L, +W): wheel roller direction for +Y force must match -e_x + e_y
#   => d_fl = (-e_x + e_y)/sqrt(2), wait: if motor commands +vx, all 4 wheels push +e_x!
#   With d_i = (e_x + s_i * e_y)/sqrt(2):
#     +vx target -> all 4 push (+1, s_i) with equal f => sum F_x > 0, sum F_y = 0 (since sum s_i = 0)
#     Let s_fl=-1, s_fr=+1, s_rl=+1, s_rr=-1:
#       +vy: fl:-, fr:+, rl:+, rr:- =>
#         F_x = (-1+1+1-1) = 0, F_y = (+1+1+1+1) = +4!
#         tau_z = (+L*(+1)-W*(-1)) + (+L*(+1)-(-W)*(+1)) + (-L*(+1)-W*(+1)) + (-L*(+1)-(-W)*(-1)) = 0!
#       +wz: fl:-, fr:+, rl:-, rr:+ =>
#         F_x = (-1+1-1+1) = 0, F_y = (+1+1-1-1) = 0!
#         tau_z = fl: (+L*(+1) - W*(-1)) = +(L+W)
#                 fr: (+L*(+1) - (-W)*(+1)) = +(L+W)
#                 rl: (-L*(-1) - W*(-1)) = +(L+W)
#                 rr: (-L*(-1) - (-W)*(+1)) = +(L+W)  -> sum = +4(L+W) > 0 (pure CCW yaw!)
MECANUM_ROLLER_SIGNS: tuple[float, ...] = (-1.0, 1.0, 1.0, -1.0)
MECANUM_YAW_SIGNS: tuple[float, ...] = (-1.0, 1.0, -1.0, 1.0)


@dataclass
class MecanumParams:
    wheel_radius_m: float = WHEEL_RADIUS_M
    half_wheelbase_m: float = HALF_WHEELBASE_M
    half_track_m: float = HALF_TRACK_M
    roller_kp: float = 26.0  # N per (m/s) traction slope per wheel
    default_surface_mu: float = 1.0  # baseline rubber floor mu (overridden by priority=1 patches)
    mu_scale: float = 0.95  # safety factor inside Coulomb friction cone
    max_wheel_rad_s: float = 18.0
    max_vx_mps: float = 0.65
    max_vy_mps: float = 0.55
    max_wz_rps: float = 2.0
    # Slight passive lateral viscous damping from roller bearings when idle.
    passive_roller_damping: float = 0.15


def mecanum_wheel_targets(
    vx: float,
    vy: float,
    wz: float,
    params: MecanumParams | None = None,
) -> tuple[float, float, float, float]:
    """Inverse kinematics for four X-config mecanum wheels `(fl, fr, rl, rr)` in rad/s."""
    p = params or MecanumParams()
    arm = p.half_wheelbase_m + p.half_track_m
    r = p.wheel_radius_m
    # Matches d_i = (e_x + s_i * e_y) / sqrt(2) with s = (-1, +1, +1, -1).
    # Desired contact-point speed along +e_x is (vx - y_i * wz) and along +e_y is (vy + x_i * wz),
    # which simplifies to the standard X-config formula below:
    w_fl = (vx - vy - arm * wz) / r
    w_fr = (vx + vy + arm * wz) / r
    w_rl = (vx + vy - arm * wz) / r
    w_rr = (vx - vy + arm * wz) / r
    lim = p.max_wheel_rad_s
    return (
        max(-lim, min(lim, w_fl)),
        max(-lim, min(lim, w_fr)),
        max(-lim, min(lim, w_rl)),
        max(-lim, min(lim, w_rr)),
    )


def _effective_surface_mu(
    model: mujoco.MjModel,
    c: mujoco.MjContact,
    wheel_geom_id: int,
    default_mu: float,
) -> float:
    """Resolve effective surface friction mu for a wheel-surface contact.

    Because the wheel collision geom itself uses a tiny sliding friction
    (0.02) to keep passive rollers free, the ground geom's friction defines
    traction (e.g. rubber floor = 1.0, ice patch = 0.08).
    """
    other = int(c.geom2) if int(c.geom1) == wheel_geom_id else int(c.geom1)
    if other < 0:
        return default_mu
    return float(model.geom_friction[other, 0])


class MecanumMuJoCoDriver:
    """Apply body-frame `(vx, vy, wz)` onto an S1 v5 MuJoCo model/data instance."""

    def __init__(
        self,
        model: mujoco.MjModel,
        prefix: str = "",
        params: MecanumParams | None = None,
    ) -> None:
        self.model = model
        self.params = params or MecanumParams()
        self.base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}base_link")
        if self.base_body_id < 0:
            raise ValueError(f"Body '{prefix}base_link' not found in model.")
        self.wheel_act_ids = tuple(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{name}")
            for name in WHEEL_ACT_NAMES
        )
        self.wheel_geom_ids = tuple(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}{name}")
            for name in WHEEL_GEOM_NAMES
        )
        if any(i < 0 for i in self.wheel_act_ids) or any(i < 0 for i in self.wheel_geom_ids):
            raise ValueError(f"Missing wheel actuators/geoms for prefix={prefix!r}.")
        self._geom_to_wheel = {gid: idx for idx, gid in enumerate(self.wheel_geom_ids)}
        self._force_buf = np.zeros(6, dtype=np.float64)
        self._qfrc_buf = np.zeros(model.nv, dtype=np.float64)
        # Optional realistic wheel-motor dynamics (WS1). None = ideal direct drive (default,
        # unchanged behaviour). When set, ctrl AND roller traction use the lagged actual speed.
        self.motor_model = None

    def apply(
        self,
        data: mujoco.MjData,
        vx_cmd: float,
        vy_cmd: float,
        wz_cmd: float,
        diag: dict | None = None,
    ) -> dict[str, float]:
        """Drive wheel visuals + apply per-wheel Coulomb-clamped mecanum ground forces.

        When `diag` is a dict it is filled with per-wheel traction diagnostics (normal force,
        surface mu, desired vs actual roller speed, applied force, cone saturation). That is
        the simulation stand-in for "is the motor torque normal?": a wheel that is saturated
        or airborne cannot deliver the commanded roller speed, exactly like a real motor
        hitting its current limit.
        """
        p = self.params
        vx = max(-p.max_vx_mps, min(p.max_vx_mps, float(vx_cmd)))
        vy = max(-p.max_vy_mps, min(p.max_vy_mps, float(vy_cmd)))
        wz = max(-p.max_wz_rps, min(p.max_wz_rps, float(wz_cmd)))

        w_targets = mecanum_wheel_targets(vx, vy, wz, params=p)
        w_used = w_targets
        if self.motor_model is not None:
            w_used = self.motor_model.update(w_targets)
        for act_id, w in zip(self.wheel_act_ids, w_used, strict=True):
            data.ctrl[act_id] = w

        # Clear previous applied forces on this robot's base_link before accumulating.
        data.xfrc_applied[self.base_body_id, :] = 0.0

        # Aggregate real wheel-ground contact normal force and mean surface mu per wheel.
        wheel_fn = [0.0, 0.0, 0.0, 0.0]
        wheel_mu_w = [0.0, 0.0, 0.0, 0.0]
        wheel_pos_w = [np.zeros(3, dtype=np.float64) for _ in range(4)]
        wheel_n_w = [np.zeros(3, dtype=np.float64) for _ in range(4)]
        n_con = 0

        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            wi = self._geom_to_wheel.get(g1)
            wg = g1
            if wi is None:
                wi = self._geom_to_wheel.get(g2)
                wg = g2
            if wi is None:
                continue
            mujoco.mj_contactForce(self.model, data, ci, self._force_buf)
            fn = max(0.0, float(self._force_buf[0]))
            if fn <= 1e-6:
                continue
            # Contact frame row 0 points from geom1 -> geom2; orient normal pointing UP onto robot.
            n_vec = np.asarray(c.frame[0:3], dtype=np.float64)
            if g1 == wg:
                n_vec = -n_vec
            mu = _effective_surface_mu(self.model, c, wg, p.default_surface_mu)
            wheel_fn[wi] += fn
            wheel_mu_w[wi] += mu * fn
            wheel_pos_w[wi] += np.asarray(c.pos, dtype=np.float64) * fn
            wheel_n_w[wi] += n_vec * fn
            n_con += 1

        total_fn = sum(wheel_fn)
        if diag is not None:
            for wi in range(4):
                diag.setdefault(wi, {
                    "fn": 0.0, "mu": 0.0, "v_des": 0.0, "v_act": 0.0,
                    "f_roller": 0.0, "f_limit": 0.0, "saturated": False, "contact": False,
                })
        if total_fn <= 0.1:
            return {"contacts": 0.0, "fn_total": 0.0, "mean_mu": 0.0}

        rot = data.xmat[self.base_body_id].reshape(3, 3)
        body_x = rot[:, 0]
        body_com = data.xipos[self.base_body_id]
        subtree_com = data.subtree_com[self.base_body_id]
        ang_w = data.cvel[self.base_body_id, 0:3]
        lin_c = data.cvel[self.base_body_id, 3:6]

        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        f_total_w = np.zeros(3, dtype=np.float64)
        tau_total_w = np.zeros(3, dtype=np.float64)
        mu_sum = 0.0

        for wi in range(4):
            fn = wheel_fn[wi]
            if fn <= 1e-5:
                continue
            mu = wheel_mu_w[wi] / fn
            mu_sum += mu * fn
            cp = wheel_pos_w[wi] / fn
            n_vec = wheel_n_w[wi]
            n_norm = float(np.linalg.norm(n_vec))
            if n_norm < 1e-6:
                continue
            n_hat = n_vec / n_norm

            # Project chassis forward axis onto the local contact tangent plane.
            ex = body_x - float(np.dot(body_x, n_hat)) * n_hat
            ex_norm = float(np.linalg.norm(ex))
            if ex_norm < 1e-6:
                continue
            ex = ex / ex_norm
            ey = np.cross(n_hat, ex)

            # 45-degree roller thrust direction for wheel `wi`.
            d_hat = (ex + MECANUM_ROLLER_SIGNS[wi] * ey) * inv_sqrt2

            # Ground-frame velocity at the actual contact point (MuJoCo cvel is at subtree_com).
            v_cp = lin_c + np.cross(ang_w, cp - subtree_com)
            v_des_roller = w_used[wi] * p.wheel_radius_m * inv_sqrt2
            v_act_roller = float(np.dot(v_cp, d_hat))
            # Force along roller thrust direction, clamped strictly by wheel's friction cone.
            f_limit = p.mu_scale * mu * fn
            f_roller = p.roller_kp * (v_des_roller - v_act_roller)
            f_roller = max(-f_limit, min(f_limit, f_roller))
            if diag is not None:
                diag[wi] = {
                    "fn": float(fn), "mu": float(mu),
                    "v_des": float(v_des_roller), "v_act": float(v_act_roller),
                    "f_roller": float(f_roller), "f_limit": float(f_limit),
                    "saturated": bool(abs(f_roller) >= 0.999 * f_limit),
                    "contact": True,
                }

            f_w = f_roller * d_hat
            # Slight passive bearing damping perpendicular to thrust axis (prevents eternal drift).
            d_perp = (ey - MECANUM_ROLLER_SIGNS[wi] * ex) * inv_sqrt2
            f_damp = -p.passive_roller_damping * float(np.dot(v_cp, d_perp))
            f_damp = max(-0.2 * f_limit, min(0.2 * f_limit, f_damp))
            f_w = f_w + f_damp * d_perp

            f_total_w += f_w
            # xfrc_applied torque is referenced at body COM (`xipos`).
            tau_total_w += np.cross(cp - body_com, f_w)

        data.xfrc_applied[self.base_body_id, 0:3] = f_total_w
        data.xfrc_applied[self.base_body_id, 3:6] = tau_total_w
        return {
            "contacts": float(n_con),
            "fn_total": total_fn,
            "mean_mu": mu_sum / total_fn,
        }

    def body_state(self, data: mujoco.MjData) -> dict[str, float]:
        """Read true chassis pose and body-frame twist from MuJoCo state."""
        pos = data.xpos[self.base_body_id]
        rot = data.xmat[self.base_body_id].reshape(3, 3)
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        pitch = math.asin(max(-1.0, min(1.0, float(-rot[2, 0]))))
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        vel_b = rot.T @ data.cvel[self.base_body_id, 3:6]
        ang_b = rot.T @ data.cvel[self.base_body_id, 0:3]
        return {
            "x": float(pos[0]),
            "y": float(pos[1]),
            "z": float(pos[2]),
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "vbx": float(vel_b[0]),
            "vby": float(vel_b[1]),
            "vbz": float(vel_b[2]),
            "wbz": float(ang_b[2]),
        }


__all__ = [
    "HALF_TRACK_M",
    "HALF_WHEELBASE_M",
    "MECANUM_ROLLER_SIGNS",
    "MECANUM_YAW_SIGNS",
    "MecanumMuJoCoDriver",
    "MecanumParams",
    "WHEEL_ACT_NAMES",
    "WHEEL_GEOM_NAMES",
    "WHEEL_RADIUS_M",
    "mecanum_wheel_targets",
]
