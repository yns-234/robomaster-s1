"""Headless contact-penetration microtest for the RMUC rebuild (sub-task 02).

Purpose
-------
Measure, under MuJoCo headless stepping only (no viewer, no Renderer, no window),
the steady-state contact penetration depth and contact chatter for an S1-mass rigid
body and a 4-wheel chassis approximation, across several solref / solimp / margin /
condim combinations. The numbers produced here are the empirical basis for the
recommended contact table in `contact_params.json` and `reports/02_contact_params.md`.

Scope / hard rules (from CONTRACT.md)
------------------------------------
- Headless only: `mujoco.MjModel.from_xml_string` + `mujoco.MjData` + `mj_step`.
  No `mjviewer`, no `mujoco.Renderer`, no GPU rendering, no desktop window.
- Read-only w.r.t. the existing model code; this script builds its own minimal XML.
- Units: metres / radians, gravity -9.81, dt = 0.002 (matches the S1 scene).

Contact dist semantics (MuJoCo)
-------------------------------
`data.contact[i].dist` > 0 : gap (separation, metres)
`data.contact[i].dist` < 0 : penetration (metres, negative)
Penetration depth reported below = max(0, -min_dist).

Two spawn scenarios per combo / body kind:
  * `drop`  : body released from ~10-13 cm, measures the worst-case impact spike
              AND the settled steady state.
  * `rest`  : body placed exactly at its nominal rest height with zero velocity,
              measures the steady state a normal episode spawn actually sees.

Output
------
`microtest_results.json` written next to this script.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "microtest_results.json"

DT = 0.002
GRAVITY = "0 0 -9.81"
INTEGRATOR = "implicitfast"
N_STEPS = 1500          # 3.0 s at dt=0.002
WARMUP_STEPS = 600      # 1.2 s settle time, excluded from steady statistics
# S1 mass / geometry facts (from assets/robomaster/robomaster_s1_v5_phys.xml):
S1_TOTAL_MASS = 3.30
BASE_MASS = 2.16
WHEEL_MASS = 0.14
WHEEL_R = 0.057543
WHEEL_HALF_W = 0.019310
WHEEL_OFFSETS = (
    (0.110017, 0.093913, -0.015000),
    (0.109969, -0.093923, -0.015000),
    (-0.110000, 0.093927, -0.015000),
    (-0.110000, -0.093912, -0.015000),
)
# Expected rest COM heights (m) on a flat plane:
RIGID_EXPECT_Z = 0.065                       # box half-height
CHASSIS_EXPECT_Z = WHEEL_R + 0.015000        # wheel-centre height = 0.072543
RIGID_DROP_Z = 0.13
CHASSIS_DROP_Z = 0.10


# --------------------------------------------------------------------------- #
# Parameter combinations under test
# --------------------------------------------------------------------------- #
# Each combo applies its solref/solimp/margin/condim to BOTH the ground geom and
# the test body's contact geoms. MuJoCo combines equal-priority pair parameters by
# solmix-weighted averaging; keeping both sides consistent mirrors how a rebuilt
# scene would declare one contact policy per material class.
COMBOS: dict[str, dict] = {
    "C1_default": {
        "label": "MuJoCo implicit default (no override)",
        "friction": "1.0 0.005 0.0001",
        "solref": "0.02 1",
        "solimp": "0.9 0.95 0.001 0.5 2",
        "margin": 0.0,
        "condim": 3,
        "note": "Baseline: what phys_scenes_v2.py floor currently gets (geom-level defaults).",
    },
    "C2_s1_wheel": {
        "label": "Existing S1 wheel contact policy",
        "friction": "0.01 0.0005 0.0001",
        "solref": "0.015 1",
        "solimp": "0.95 0.99 0.001",
        "margin": 0.0,
        "condim": 3,
        "note": "Copied from the four wheel_*_col geoms in robomaster_s1_v5_phys.xml.",
    },
    "C3_stiff_margin1mm": {
        "label": "Stiff spring + 1 mm contact shell (standoff probe)",
        "friction": "1.0 0.005 0.0001",
        "solref": "0.008 1",
        "solimp": "0.95 0.99 0.001 0.5 2",
        "margin": 0.001,
        "condim": 3,
        "note": "timeconst 0.008 >= 2*dt=0.004; high impedance d_w=0.99; 1 mm pre-contact shell.",
    },
    "C6_stiff_margin0": {
        "label": "Stiff spring, no margin (candidate recommendation)",
        "friction": "1.0 0.005 0.0001",
        "solref": "0.008 1",
        "solimp": "0.95 0.99 0.001 0.5 2",
        "margin": 0.0,
        "condim": 3,
        "note": "Same stiff spring as C3 but margin=0: isolates the margin standoff effect.",
    },
    "C7_s1wheel_margin0.5mm": {
        "label": "S1-wheel stiffness + 0.5 mm shell",
        "friction": "1.0 0.005 0.0001",
        "solref": "0.015 1",
        "solimp": "0.95 0.99 0.001 0.5 2",
        "margin": 0.0005,
        "condim": 3,
        "note": "Small speculative-contact shell on the proven S1 wheel stiffness.",
    },
    "C4_hard_direct": {
        "label": "Hard spring, direct solref format (probe only)",
        "friction": "1.0 0.005 0.0001",
        "solref": "-600 30",
        "solimp": "0.95 0.99 0.001 0.5 2",
        "margin": 0.0,
        "condim": 3,
        "note": "Direct (-stiffness, -damping). Probe for stiffness ceiling / chatter risk.",
    },
    "C5_soft_counterexample": {
        "label": "Soft contact (counter-example, must NOT be used)",
        "friction": "1.0 0.005 0.0001",
        "solref": "0.04 1",
        "solimp": "0.5 0.6 0.001 0.5 2",
        "margin": 0.0,
        "condim": 3,
        "note": "Long timeconst + weak impedance: expected to sink / penetrate more; demonstrates the '调软取巧' cost.",
    },
}


# --------------------------------------------------------------------------- #
# Minimal XML builders
# --------------------------------------------------------------------------- #
def _ground_xml(c: dict) -> str:
    return (
        f'    <geom name="ground" type="plane" size="25 25 0.1" '
        f'contype="1" conaffinity="1" condim="{c["condim"]}" '
        f'friction="{c["friction"]}" solref="{c["solref"]}" solimp="{c["solimp"]}" '
        f'margin="{c["margin"]}" rgba="0.74 0.77 0.80 1"/>'
    )


def _rigid_body_xml(c: dict, drop_z: float) -> str:
    return (
        f'    <body name="rigid" pos="0 0 {drop_z}">\n'
        f'      <freejoint name="rigid_root"/>\n'
        f'      <inertial pos="0 0 0" mass="{S1_TOTAL_MASS}" diaginertia="0.011 0.022 0.0285"/>\n'
        f'      <geom name="rigid_col" type="box" size="0.120 0.094 0.065" '
        f'contype="1" conaffinity="1" condim="{c["condim"]}" '
        f'friction="{c["friction"]}" solref="{c["solref"]}" solimp="{c["solimp"]}" '
        f'margin="{c["margin"]}" rgba="0.15 0.85 0.25 0.25"/>\n'
        f'    </body>'
    )


def _chassis4_xml(c: dict, drop_z: float) -> str:
    lines = [
        f'    <body name="base_link" pos="0 0 {drop_z}">',
        f'      <freejoint name="root"/>',
        f'      <inertial pos="0 0 -0.005" mass="{BASE_MASS}" diaginertia="0.0110 0.0220 0.0285" quat="1 0 0 0"/>',
        f'      <geom name="base_col" type="box" pos="-0.002 0 0.002" size="0.162 0.072 0.042" '
        f'contype="1" conaffinity="1" condim="{c["condim"]}" friction="{c["friction"]}" '
        f'solref="{c["solref"]}" solimp="{c["solimp"]}" margin="{c["margin"]}"/>',
    ]
    for i, (wx, wy, wz) in enumerate(WHEEL_OFFSETS):
        lines.append(
            f'      <body name="wheel_{i}" pos="{wx:.5f} {wy:.5f} {wz:.5f}">')
        lines.append(
            f'        <joint name="wheel_{i}_joint" type="hinge" axis="0 1 0" damping="0.04" armature="0.002"/>')
        lines.append(
            f'        <inertial pos="0 0 0" mass="{WHEEL_MASS}" diaginertia="0.00018 0.00028 0.00018"/>')
        lines.append(
            f'        <geom name="wheel_{i}_col" type="cylinder" '
            f'size="{WHEEL_R:.5f} {WHEEL_HALF_W:.5f}" euler="1.5707963 0 0" priority="2" '
            f'contype="1" conaffinity="1" condim="{c["condim"]}" friction="{c["friction"]}" '
            f'solref="{c["solref"]}" solimp="{c["solimp"]}" margin="{c["margin"]}"/>')
        lines.append(f'      </body>')
    lines.append(f'    </body>')
    return "\n".join(lines)


def build_xml(c: dict, body_kind: str, scenario: str) -> str:
    if body_kind == "rigid":
        drop_z = RIGID_DROP_Z if scenario == "drop" else RIGID_EXPECT_Z
        body_xml = _rigid_body_xml(c, drop_z)
    else:
        drop_z = CHASSIS_DROP_Z if scenario == "drop" else CHASSIS_EXPECT_Z
        body_xml = _chassis4_xml(c, drop_z)
    return f"""
<mujoco model="pen_microtest_{body_kind}_{scenario}">
  <compiler angle="radian"/>
  <option timestep="{DT}" gravity="{GRAVITY}" integrator="{INTEGRATOR}"/>
  <worldbody>
    <light pos="0 0 8" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
{_ground_xml(c)}
{body_xml}
  </worldbody>
</mujoco>
"""


# --------------------------------------------------------------------------- #
# Run one combo / body kind / scenario
# --------------------------------------------------------------------------- #
def _warn_counts(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    """Collect MuJoCo per-warning counters (best-effort, headless)."""
    out: dict[str, int] = {}
    if not hasattr(data, "warning"):
        return out
    try:
        enum_names = {int(x): x.name for x in mujoco.mjtWarning}
        for code in range(int(model.nwarning) if hasattr(model, "nwarning") else len(data.warning)):
            n = int(data.warning[code].number)
            if n > 0:
                out[enum_names.get(code, f"WARN_{code}")] = n
    except Exception:  # pragma: no cover - defensive binding fallback
        pass
    return out


def run_one(combo_key: str, c: dict, body_kind: str, scenario: str) -> dict:
    xml = build_xml(c, body_kind, scenario)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    ground_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    if body_kind == "rigid":
        geom_names = ["rigid_col"]
        root_name = "rigid_root"
    else:
        geom_names = ["base_col", "wheel_0_col", "wheel_1_col", "wheel_2_col", "wheel_3_col"]
        root_name = "root"
    body_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in geom_names
    }
    body_ids.discard(-1)
    root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, root_name)
    qadr = int(model.jnt_qposadr[root_jid])
    vadr = int(model.jnt_dofadr[root_jid])

    # Rest scenario: explicit zero-velocity nominal spawn (forward already set pose).
    if scenario == "rest":
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

    dist_all: list[float] = []
    dist_steady: list[float] = []
    z_steady: list[float] = []
    vz_steady: list[float] = []
    ncon_steady: list[int] = []
    min_dist_all = 0.0
    embed_steps = 0

    for step in range(N_STEPS):
        mujoco.mj_step(model, data)
        dists = []
        for ci in range(int(data.ncon)):
            ct = data.contact[ci]
            g1, g2 = int(ct.geom1), int(ct.geom2)
            if (g1 == ground_id and g2 in body_ids) or (g2 == ground_id and g1 in body_ids):
                dists.append(float(ct.dist))
        if dists:
            dist_all.extend(dists)
            min_dist_all = min(min_dist_all, min(dists))
        if step >= WARMUP_STEPS:
            if dists:
                dist_steady.extend(dists)
                ncon_steady.append(len(dists))
                if min(dists) < -0.001:  # >1 mm penetration on any ground contact
                    embed_steps += 1
            z_steady.append(float(data.qpos[qadr + 2]))
            vz_steady.append(float(data.qvel[vadr + 2]))

    def _stats(xs: list[float]) -> dict:
        if not xs:
            return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
        a = np.asarray(xs, dtype=np.float64)
        return {
            "n": int(a.size),
            "mean": round(float(a.mean()), 6),
            "std": round(float(a.std()), 6),
            "min": round(float(a.min()), 6),
            "max": round(float(a.max()), 6),
        }

    dist_s = _stats(dist_steady)
    z_s = _stats(z_steady)
    vz_s = _stats(vz_steady)
    expect_z = RIGID_EXPECT_Z if body_kind == "rigid" else CHASSIS_EXPECT_Z
    mean_z = z_s["mean"]
    sink = round(expect_z - mean_z, 6) if mean_z is not None else None
    penetration_m = round(max(0.0, -min_dist_all), 6)
    steady_pen_m = round(max(0.0, -(dist_s["min"] if dist_s["min"] is not None else 0.0)), 6)

    return {
        "body_kind": body_kind,
        "scenario": scenario,
        "expected_rest_z_m": round(expect_z, 6),
        "rest_z_m": mean_z,
        "sink_m": sink,
        "steady_contact_dist": dist_s,
        "rest_z_stats": z_s,
        "vertical_velocity_stats": vz_s,
        "contacts_per_step_mean": round(float(np.mean(ncon_steady)), 3) if ncon_steady else 0.0,
        "max_penetration_all_m": penetration_m,
        "max_penetration_steady_m": steady_pen_m,
        "steady_steps_embedded_gt_1mm": embed_steps,
        "persistent_embed": bool(embed_steps > 0.5 * (N_STEPS - WARMUP_STEPS)),
        "sinking_warning": bool(sink is not None and sink > 0.001),
        "warnings": _warn_counts(model, data),
    }


def main() -> int:
    results: dict[str, dict] = {}
    for ck, c in COMBOS.items():
        results[ck] = {"config": {k: c[k] for k in
                      ("label", "friction", "solref", "solimp", "margin", "condim", "note")}}
        for body_kind in ("rigid", "chassis4"):
            results[ck][body_kind] = {
                "drop": run_one(ck, c, body_kind, "drop"),
                "rest": run_one(ck, c, body_kind, "rest"),
            }

    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "host": platform.node(),
            "mujoco_version": mujoco.__version__,
            "python": platform.python_version(),
            "dt": DT,
            "gravity": GRAVITY,
            "integrator": INTEGRATOR,
            "n_steps": N_STEPS,
            "warmup_steps": WARMUP_STEPS,
            "body_definition": {
                "rigid": "single freejoint box, mass 3.30 kg, half-size 0.120 x 0.094 x 0.065",
                "chassis4": "base_link mass 2.16 kg + 4 hinge wheels mass 0.14 kg, "
                            f"wheel r={WHEEL_R}, half-width={WHEEL_HALF_W}",
            },
            "dist_semantics": "dist>0 gap; dist<0 penetration (m). penetration_m = max(0, -min_dist).",
            "headless": True,
            "viewer_opened": False,
            "renderer_used": False,
        },
        "combos": {k: v["config"] for k, v in results.items()},
        "results": {k: {bk: v[bk] for bk in ("rigid", "chassis4")} for k, v in results.items()},
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[microtest] mujoco={mujoco.__version__} dt={DT} steps={N_STEPS}")
    for ck, v in results.items():
        for bk in ("rigid", "chassis4"):
            for sc in ("drop", "rest"):
                r = v[bk][sc]
                print(f"  {ck:24s} {bk:9s} {sc:5s} pen_max={r['max_penetration_all_m']*1000:7.3f} mm "
                      f"pen_steady={r['max_penetration_steady_m']*1000:7.3f} mm "
                      f"sink={r['sink_m']} rest_z={r['rest_z_m']} "
                      f"embed={r['persistent_embed']} sink_warn={r['sinking_warning']}")
    print(f"[microtest] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
