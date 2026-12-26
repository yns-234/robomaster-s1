r"""Validate robomaster_s1_v3.xml against robomaster_s1_v2.xml (interface, dynamics,
mass/inertia, collision proxies, bounding box, onboard camera visibility).

Usage:
    .venv-sim\Scripts\python.exe tools\robomaster\validate_s1_v3.py [--out DIR]

Writes `<out>/v3_validation.json` and `<out>/v3_camera_check.png`, prints a
readable PASS/FAIL table.  Exit code 0 iff every hard check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import mujoco

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tasks.robomaster.common.constants import (  # noqa: E402
    CAMERA_DIAG_FOV_DEG,
    CAMERA_POS_IN_HEAD,
    camera_fovy_from_diagonal_fov,
    camera_quat_pitch_down,
)

V2 = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v2.xml"
V3 = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v3.xml"


def _joint_table(m: mujoco.MjModel) -> dict:
    out = {}
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        out[name] = {
            "type": int(m.jnt_type[j]),
            "axis": [round(float(x), 6) for x in m.jnt_axis[j]],
            "limited": bool(m.jnt_limited[j]),
            "range": [round(float(x), 6) for x in m.jnt_range[j]],
            "qposadr": int(m.jnt_qposadr[j]),
            "dofadr": int(m.jnt_dofadr[j]),
            "damping": round(float(m.dof_damping[m.jnt_dofadr[j]]), 6),
            "armature": round(float(m.dof_armature[m.jnt_dofadr[j]]), 6),
            "frictionloss": round(float(m.dof_frictionloss[m.jnt_dofadr[j]]), 6),
        }
    return out


def _act_table(m: mujoco.MjModel) -> dict:
    out = {}
    for a in range(m.nu):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        out[name] = {
            "trnid_joint": int(m.actuator_trnid[a, 0]),
            "gaintype": int(m.actuator_gaintype[a]),
            "biastype": int(m.actuator_biastype[a]),
            "gainprm": [round(float(x), 6) for x in m.actuator_gainprm[a, :3]],
            "biasprm": [round(float(x), 6) for x in m.actuator_biasprm[a, :3]],
            "ctrlrange": [round(float(x), 6) for x in m.actuator_ctrlrange[a]],
            "forcerange": [round(float(x), 6) for x in m.actuator_forcerange[a]],
            "ctrllimited": bool(m.actuator_ctrllimited[a]),
            "forcelimited": bool(m.actuator_forcelimited[a]),
        }
    return out


def _body_table(m: mujoco.MjModel) -> dict:
    out = {}
    for b in range(1, m.nbody):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        out[name] = {
            "mass": round(float(m.body_mass[b]), 6),
            "inerta": [round(float(x), 6) for x in m.body_inertia[b]],
            "ipos": [round(float(x), 6) for x in m.body_ipos[b]],
            "pos": [round(float(x), 6) for x in m.body_pos[b]],
            "parent": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_parentid[b]))],
        }
    return out


def _geom_groups(m: mujoco.MjModel) -> dict:
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)]
    collision_like = [
        n for n in names
        if n and (n.startswith("chassis_box") or n.startswith("chassis_front")
                  or n in ("turret_base", "camera_head", "barrel")
                  or n.startswith("wheel_") and n.endswith(("_fl", "_fr", "_rl", "_rr")))
    ]
    return {"n": m.ngeom, "names_sample": names[:12], "v2_collision_names": collision_like}


def _aabb(m: mujoco.MjModel) -> dict:
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for g in range(m.ngeom):
        if m.geom_group[g] == 3:  # collision proxies (v3 only)
            continue
        # Skip scene-less: all geoms are robot geoms in these XMLs.
        center = d.geom_xpos[g]
        rot = d.geom_xmat[g].reshape(3, 3)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            half = np.abs(rot) @ m.geom_size[g]
        else:
            r = float(m.geom_rbound[g])
            half = np.array([r, r, r])
        lo = np.minimum(lo, center - half)
        hi = np.maximum(hi, center + half)
    return {"min": [round(float(x), 4) for x in lo],
            "max": [round(float(x), 4) for x in hi],
            "size_xyz_mm": [round(float(x) * 1000, 1) for x in (hi - lo)]}


def _camera_scene(xml: Path, w: int, h: int) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(xml))
    head = spec.body("gimbal_pitch_link")
    fovy = camera_fovy_from_diagonal_fov(CAMERA_DIAG_FOV_DEG, w, h)
    head.add_camera(name="front_camera", pos=list(CAMERA_POS_IN_HEAD),
                    quat=list(camera_quat_pitch_down(10.0)), fovy=fovy)
    spec.worldbody.add_geom(name="cc_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0.0, 0.0, 0.05], pos=[0.0, 2.0, 0.0],
                            rgba=[0.55, 0.58, 0.62, 1.0])
    # A few "obstacle" boxes in front: visible only if the camera is not blocked.
    for i, c in enumerate([(0.95, 0.42, 0.10), (0.12, 0.42, 0.90), (0.12, 0.72, 0.30), (0.88, 0.14, 0.14)]):
        spec.worldbody.add_geom(name=f"cc_marker{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=[0.10, 0.12, 0.22],
                                pos=[1.1 + 0.8 * i, -0.30 if i % 2 else 0.30, 0.22],
                                rgba=[*c, 1.0])
    spec.worldbody.add_light(name="cc_sun", pos=[0.0, 0.0, 3.0], dir=[0.1, 0.4, -1.0],
                             diffuse=[1.0, 1.0, 1.0], castshadow=False)
    return spec.compile()


def _render_cam(xml: Path, w: int, h: int, yaw: float = 0.0, pitch: float = 0.0) -> np.ndarray:
    model = _camera_scene(xml, w, h)
    data = mujoco.MjData(model)
    yid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
    pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    data.qpos[model.jnt_qposadr[yid]] = yaw
    data.qpos[model.jnt_qposadr[pid]] = pitch
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, h, w)
    r.update_scene(data, camera="front_camera")
    img = r.render()
    r.close()
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT.parent / "exports" / "robomaster_model_v3")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    m2 = mujoco.MjModel.from_xml_path(str(V2))
    m3 = mujoco.MjModel.from_xml_path(str(V3))

    rep: dict = {"v2": {}, "v3": {}, "checks": {}}
    for tag, m, xml in (("v2", m2, V2), ("v3", m3, V3)):
        rep[tag] = {
            "xml": str(xml),
            "nbody": int(m.nbody), "njnt": int(m.njnt), "nu": int(m.nu), "nq": int(m.nq),
            "nv": int(m.nv), "ngeom": int(m.ngeom),
            "total_mass_kg": round(float(m.body_mass.sum()), 4),
            "joints": _joint_table(m), "actuators": _act_table(m), "bodies": _body_table(m),
            "aabb_all_visual": _aabb(m),
        }

    c = rep["checks"]
    # 1) joint interface: identical names/types/axes/limits/damping/armature/ranges
    c["joints_identical"] = rep["v2"]["joints"] == rep["v3"]["joints"]
    # 2) actuators: identical gains/ranges after mapping by joint name
    j2 = {v["trnid_joint"]: k for k, v in rep["v2"]["actuators"].items()}
    j3 = {v["trnid_joint"]: k for k, v in rep["v3"]["actuators"].items()}
    c["actuator_names_by_joint_identical"] = j2 == j3
    act_ok = True
    for jid, name in j2.items():
        a2 = {k: v for k, v in rep["v2"]["actuators"][name].items() if k != "trnid_joint"}
        a3 = {k: v for k, v in rep["v3"]["actuators"][j3[jid]].items() if k != "trnid_joint"}
        act_ok &= a2 == a3
    c["actuator_params_identical"] = act_ok
    # 3) nq/nv/nu/nbody identical
    c["dof_counts_identical"] = all(rep["v2"][k] == rep["v3"][k] for k in ("nbody", "njnt", "nu", "nq", "nv"))
    # 4) mass: ~3.3 kg
    c["total_mass_v2_kg"] = rep["v2"]["total_mass_kg"]
    c["total_mass_v3_kg"] = rep["v3"]["total_mass_kg"]
    c["total_mass_about_3p3kg"] = abs(rep["v3"]["total_mass_kg"] - 3.30) <= 0.05
    # 5) cameras: visibility similarity v2 vs v3 onboard view
    w, h = 160, 90
    a2 = _render_cam(V2, w, h)
    a3 = _render_cam(V3, w, h)
    diff = float(np.abs(a2.astype("float32") - a3.astype("float32")).mean())
    # "blocked" heuristic: if the camera sits inside a solid box the whole frame is
    # one flat colour.  Measure the fraction of non-modal pixels in v3 vs v2.
    def _flat_frac(img: np.ndarray) -> float:
        q = (img.astype("int32") // 8)
        keys = q[..., 0] * 1024 + q[..., 1] * 32 + q[..., 2]
        vals, cnt = np.unique(keys, return_counts=True)
        return float(cnt.max() / keys.size)
    flat2, flat3 = _flat_frac(a2), _flat_frac(a3)
    c["camera_render_mean_abs_diff_v2_v3"] = round(diff, 2)
    c["camera_flat_fraction_v2"] = round(flat2, 3)
    c["camera_flat_fraction_v3"] = round(flat3, 3)
    c["camera_view_usable_v3"] = flat3 < 0.6 and diff < 60.0
    # render & save figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    ax[0].imshow(a2); ax[0].set_title("v2 onboard camera")
    ax[1].imshow(a3); ax[1].set_title(f"v3 onboard camera (mean|diff|={diff:.1f})")
    # third person view of v3
    r = mujoco.Renderer(m3, 360, 640)
    d3 = mujoco.MjData(m3)
    mujoco.mj_forward(m3, d3)
    cam3 = mujoco.MjvCamera()
    cam3.lookat[:] = [0.02, 0.0, 0.16]
    cam3.distance = 0.85
    cam3.azimuth = 135.0
    cam3.elevation = -18.0
    r.update_scene(d3, camera=cam3)
    ax[2].imshow(r.render()); ax[2].set_title("v3 overview")
    r.close()
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(args.out / "v3_camera_check.png", dpi=120)
    plt.close(fig)
    # 6) camera mount follows gimbal on v3
    b3 = _render_cam(V3, w, h, yaw=0.45, pitch=0.20)
    c["camera_follows_gimbal_diff"] = round(float(np.abs(b3.astype("float32") - a3.astype("float32")).mean()), 2)
    c["camera_follows_gimbal"] = bool(c["camera_follows_gimbal_diff"] > 5.0)
    # 7) collision proxy geoms v3 (expected names from v2)
    names3 = [mujoco.mj_id2name(m3, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m3.ngeom)]
    c["collision_proxies_v3"] = [n for n in names3 if n and (n.startswith("chassis_") or n in ("turret_base", "camera_head", "barrel") or n.startswith("wheel_"))]

    hard = ["joints_identical", "actuator_names_by_joint_identical", "actuator_params_identical",
            "dof_counts_identical", "total_mass_about_3p3kg", "camera_view_usable_v3",
            "camera_follows_gimbal"]
    rep["all_pass"] = all(bool(c[k]) for k in hard)
    (args.out / "v3_validation.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v3] total mass v2={rep['v2']['total_mass_kg']} kg -> v3={rep['v3']['total_mass_kg']} kg")
    print(f"[v3] bbox v3 {rep['v3']['aabb_all_visual']['size_xyz_mm']} mm  (v2 {rep['v2']['aabb_all_visual']['size_xyz_mm']} mm)")
    print(f"[v3] camera diff v2-v3={diff:.2f} flat2={flat2:.3f} flat3={flat3:.3f} follows_gimbal={c['camera_follows_gimbal']}")
    for k in hard:
        print(f"[v3] {'PASS' if c[k] else 'FAIL'} {k} = {c[k]}")
    print(f"[v3] ALL_PASS={rep['all_pass']}  -> {args.out / 'v3_validation.json'}")
    return 0 if rep["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())