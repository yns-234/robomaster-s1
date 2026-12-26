# -*- coding: utf-8 -*-
"""Dump world vertices of existing mesh geoms + test box-mesh distance behavior."""
import json, sys, os
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "integrate"))
import compose_field as CF

EXISTING = ["central_high", "field_skeleton", "ground_paint", "structures", "trap_road"]
modules = [(n, CF.MODULES_DIR / n / f"module_{n}.py") for n in EXISTING]
spec = json.loads((ROOT / "spec" / "field_spec.json").read_text(encoding="utf-8"))
xml, used = CF.build_xml(spec, modules)
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

targets = {"flyramp_body", "trap_red_frustum", "trap_blue_frustum",
           "road_bump_00", "central_ramp_pos", "central_ramp_neg", "central_platform"}
for g in range(model.ngeom):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
    if name not in targets:
        continue
    gtype = int(model.geom_type[g])
    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[g])
        vadr = int(model.mesh_vertadr[mid]); vnum = int(model.mesh_vertnum[mid])
        V = np.asarray(model.mesh_vert[vadr:vadr+vnum], dtype=float)
        R = np.asarray(data.geom_xmat[g]).reshape(3, 3)
        p = np.asarray(data.geom_xpos[g])
        W = V @ R.T + p
        print(f"\n== {name} mesh n={vnum}")
        for i, w in enumerate(W):
            print(f"  v{i}: [{w[0]:.3f},{w[1]:.3f},{w[2]:.3f}]")
    else:
        hs = np.asarray(model.geom_aabb[g][3:])
        p = np.asarray(data.geom_xpos[g])
        e = model.geom_quat[g]
        print(f"\n== {name} box center={p} half={hs} quat={e}")

# Test: box on flyramp low platform vs mesh distance
print("\n--- distance probe ---")
# find flyramp geom id
gid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g): g for g in range(model.ngeom)}
for tgt in ["flyramp_body", "trap_red_frustum"]:
    print(tgt, "gid", gid.get(tgt))
