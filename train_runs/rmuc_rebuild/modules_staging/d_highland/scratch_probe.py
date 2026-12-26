# -*- coding: utf-8 -*-
"""Scratch probe: dump world AABBs (checker method) of existing static geoms."""
import json, sys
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


def world_aabb(gid):
    if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if mid < 0:
            return None, None
        vadr = int(model.mesh_vertadr[mid]); vnum = int(model.mesh_vertnum[mid])
        V = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=float)
    else:
        hs = np.asarray(model.geom_aabb[gid][3:], dtype=float)
        V = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                     dtype=float) * hs
    R = np.asarray(data.geom_xmat[gid], dtype=float).reshape(3, 3)
    p = np.asarray(data.geom_xpos[gid], dtype=float)
    W = V @ R.T + p
    return W.min(axis=0), W.max(axis=0)


for g in range(model.ngeom):
    if int(model.geom_bodyid[g]) != 0:
        continue
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
    lo, hi = world_aabb(g)
    if lo is None:
        print(f"{name:28s} type={int(model.geom_type[gid] if False else model.geom_type[g])} no-bounds")
        continue
    print(f"{name:28s} type={int(model.geom_type[g])} "
          f"lo=[{lo[0]:7.3f},{lo[1]:7.3f},{lo[2]:7.3f}] "
          f"hi=[{hi[0]:7.3f},{hi[1]:7.3f},{hi[2]:7.3f}]")
