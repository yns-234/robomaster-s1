# -*- coding: utf-8 -*-
"""Static field verification + offscreen multi-angle render comparison (RMUC rebuild).

Purpose
-------
Acceptance tool for "visible geometry == collision geometry, no ghost obstacle,
no floating, no out-of-bounds, no clipping". It composes the field headless via
the existing ``tools/integrate/compose_field.py`` assembler, runs a battery of
static checks against the compiled ``MjModel``, and (optionally) renders several
view angles with the headless ``mujoco.Renderer``. **No desktop viewer / window is
created anywhere.**

This tool does NOT modify any existing modelling code.

Usage
-----
    python verify_field.py [--spec spec/field_spec.json]
                           [--out-json tools/verify/verify_report.json]
                           [--render-dir tools/verify/renders]
                           [--skip-render]

Checks
------
a. ghost_obstacle        : every entity static geom must have contype>=1 and
                           conaffinity>=1 (ground paint must be a texture, not
                           geometry).
b. vis_collision         : "draw-only" (visible but contype/conaffinity=0) and
                           "collide-only" (invisible alpha~0 but colliding)
                           geoms are reported; module-prefix split suspects.
c. floating              : static geom z_min <= 1e-6, or its world AABB
                           intersects another static geom.
d. out_of_bounds         : static geom AABB inside x[-14,14], y[-7.5,7.5];
                           fence geoms are exempted with an outer relaxation.
e. mesh_quality          : mesh vertex/face counts, closedness (every edge
                           shared by exactly 2 faces), degenerate faces,
                           signed volume / normal consistency.
f. contact_params        : friction/solref/solimp/margin/condim checked against
                           tools/phys_params/contact_params.json; deviations
                           are listed with numbers.
g. static_penetration    : static<->static contact overlap after mj_forward;
                           max penetration target < 1 mm.

Thresholds follow the hard acceptance contract: max penetration depth < 1 mm;
persistent embedding / any clipping = FAIL; no "looks fine" judgement.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import mujoco

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]                 # ...\rmuc_rebuild
SPEC_DEFAULT = ROOT / "spec" / "field_spec.json"
PARAMS_JSON = ROOT / "tools" / "phys_params" / "contact_params.json"
COMPOSE_PY = ROOT / "tools" / "integrate" / "compose_field.py"
RENDER_DIR_DEFAULT = ROOT / "tools" / "verify" / "renders"
OUT_JSON_DEFAULT = ROOT / "tools" / "verify" / "verify_report.json"

# Field bounds (CONTRACT §2), metres.
BOUND_X = (-14.0, 14.0)
BOUND_Y = (-7.5, 7.5)
FENCE_RELAX_M = 0.30          # fence geoms live outside the boundary
AABB_EPS_M = 1e-6
FLOAT_Z_EPS = 1e-6

# Hard acceptance thresholds (contract).
PEN_TARGET_M = 0.001          # max penetration depth must stay below 1 mm
DEEP_PEN_M = 0.005
DT_S = 0.002
MIN_SOLREF_TIMECONST = 2.0 * DT_S   # refsafe clamp: timeconst >= 2*dt

# Name heuristics.
FENCE_PREFIXES = ("fence_", "wall_fence", "wall_", "rail_", "barrier_", "guard_")
PAINT_NAME_HINTS = ("paint", "stripe", "zone", "line", "mark", "pattern",
                    "red_", "blue_", "white_", "yellow_", "patch")

GEOM_TYPE = {
    mujoco.mjtGeom.mjGEOM_PLANE: "plane",
    mujoco.mjtGeom.mjGEOM_HFIELD: "hfield",
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
    mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    mujoco.mjtGeom.mjGEOM_ELLIPSOID: "ellipsoid",
    mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
    mujoco.mjtGeom.mjGEOM_BOX: "box",
    mujoco.mjtGeom.mjGEOM_MESH: "mesh",
    mujoco.mjtGeom.mjGEOM_SDF: "sdf",
}


# --------------------------------------------------------------------------- #
# Composition (reuse the existing assembler; do not modify it)
# --------------------------------------------------------------------------- #
def _load_compose_module():
    spec = importlib.util.spec_from_file_location("compose_field", COMPOSE_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compose_field"] = mod
    spec.loader.exec_module(mod)
    return mod


def collect_modules() -> list[tuple[str, Path]]:
    """Glob ``modules/<name>/module_<name>.py`` from the correct rebuild root."""
    out: list[tuple[str, Path]] = []
    mod_dir = ROOT / "modules"
    if mod_dir.is_dir():
        for p in sorted(mod_dir.glob("*/module_*.py")):
            out.append((p.parent.name, p))
    return out


def compose(spec: dict):
    """Return (xml, model, data, modules_used, modules_found)."""
    compose = _load_compose_module()
    modules = collect_modules()
    xml, used = compose.build_xml(spec, modules)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return xml, model, data, used, [n for n, _ in modules]


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def geom_name(model: mujoco.MjModel, gid: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"


def _module_prefix(name: str) -> str:
    return name.split("_", 1)[0] if "_" in name else name


def geom_aabb(model: mujoco.MjModel, data: mujoco.MjData, gid: int):
    """World AABB (lo, hi) or None for plane/hfield/unsupported types."""
    gtype = int(model.geom_type[gid])
    if gtype in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD):
        return None
    pos = np.asarray(data.geom_xpos[gid], dtype=float)
    size = np.asarray(model.geom_size[gid], dtype=float)

    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        R = data.geom_xmat[gid].reshape(3, 3)
        half = np.abs(R) @ size
    elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(model.geom_dataid[gid])
        vaddr = int(model.mesh_vertadr[mid])
        vnum = int(model.mesh_vertnum[mid])
        verts = np.asarray(model.mesh_vert[vaddr:vaddr + vnum], dtype=float)
        R = data.geom_xmat[gid].reshape(3, 3)
        world = pos + verts @ R.T
        lo = world.min(axis=0)
        hi = world.max(axis=0)
        return lo, hi
    elif gtype in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE):
        r = float(size[0])
        half = np.array([r, r, r])
    elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        r, h = float(size[0]), float(size[1])
        half = np.array([r, r, h])
    else:  # ellipsoid / sdf: no cheap reliable AABB
        return None
    return pos - half, pos + half


def aabb_intersect(a, b, tol: float = AABB_EPS_M) -> bool:
    return bool(np.all(a[0] <= b[1] + tol) and np.all(b[0] <= a[1] + tol))


def is_fence(name: str) -> bool:
    return name.lower().startswith(FENCE_PREFIXES)


def classify(name: str) -> str:
    n = name.lower()
    if n == "floor" or "ground" in n or "floor" in n:
        return "ground_plane"
    if n.startswith("wheel") or "wheel_" in n:
        return "robot_wheel"
    if "chassis" in n or "bumper" in n or "base_col" in n or "turret" in n:
        return "robot_chassis"
    if "mover" in n:
        return "mover_prop"
    if "fence" in n or "wall" in n or "rail" in n or "barrier" in n:
        return "steel_fence"
    if "high" in n or "central" in n or "trap" in n or "island" in n:
        return "high_ground"
    if "ramp" in n or "fly" in n:
        return "ramp_surface"
    return "building_shell"


# --------------------------------------------------------------------------- #
# Raw XML geom attribute parsing (cross-check against compiled model)
# --------------------------------------------------------------------------- #
def parse_xml_geom_attrs(xml: str) -> dict[str, dict]:
    """name -> raw attrs declared in the source XML (before MuJoCo defaults)."""
    out: dict[str, dict] = {}
    for tag in re.findall(r"<geom\b[^>]*>", xml):
        attrs = dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', tag))
        nm = attrs.get("name")
        if nm:
            out[nm] = attrs
    return out


def parse_xml_assets(xml: str) -> dict[str, list[str]]:
    """Declared texture/material names and the material names referenced by geoms."""
    textures = re.findall(r'<texture\b[^>]*name="([^"]+)"', xml)
    materials = re.findall(r'<material\b[^>]*name="([^"]+)"', xml)
    referenced = re.findall(r'material="([^"]+)"', xml)
    return {"textures": textures, "materials": materials,
            "referenced_materials": referenced}


def _fnum(s: str | None, default: float) -> float:
    try:
        return float(s) if s is not None else default
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- #
# Mesh quality
# --------------------------------------------------------------------------- #
def mesh_quality(model: mujoco.MjModel, gid: int) -> dict:
    mid = int(model.geom_dataid[gid])
    vaddr = int(model.mesh_vertadr[mid])
    vnum = int(model.mesh_vertnum[mid])
    faddr = int(model.mesh_faceadr[mid])
    fnum = int(model.mesh_facenum[mid])
    verts = np.asarray(model.mesh_vert[vaddr:vaddr + vnum], dtype=float)
    faces = np.asarray(model.mesh_face[faddr:faddr + fnum], dtype=int)

    issues: list[str] = []
    # degenerate faces (zero area)
    degenerate = 0
    for f in faces:
        a, b, c = verts[f[0]], verts[f[1]], verts[f[2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a))
        if area < 1e-12:
            degenerate += 1
    if degenerate:
        issues.append(f"{degenerate} degenerate zero-area face(s)")

    # closedness: every undirected edge shared by exactly 2 faces
    edge_count: dict[tuple[int, int], int] = {}
    for f in faces:
        tri = [int(f[0]), int(f[1]), int(f[2])]
        for i in range(3):
            e = tuple(sorted((tri[i], tri[(i + 1) % 3])))
            edge_count[e] = edge_count.get(e, 0) + 1
    boundary = sum(1 for c in edge_count.values() if c == 1)
    nonmanifold = sum(1 for c in edge_count.values() if c > 2)
    closed = boundary == 0 and nonmanifold == 0
    if boundary:
        issues.append(f"{boundary} boundary edge(s) (mesh not closed)")
    if nonmanifold:
        issues.append(f"{nonmanifold} non-manifold edge(s) shared by >2 faces")

    # signed volume (orientation consistency proxy)
    volume = 0.0
    for f in faces:
        a, b, c = verts[f[0]], verts[f[1]], verts[f[2]]
        volume += float(np.dot(a, np.cross(b, c))) / 6.0
    if abs(volume) < 1e-9:
        issues.append("near-zero signed volume (flat or inverted mesh)")

    return {
        "mesh_id": mid,
        "n_vertices": int(vnum),
        "n_faces": int(fnum),
        "closed": bool(closed),
        "boundary_edges": int(boundary),
        "nonmanifold_edges": int(nonmanifold),
        "degenerate_faces": int(degenerate),
        "signed_volume_m3": round(volume, 9),
        "issues": issues,
    }


# --------------------------------------------------------------------------- #
# Contact parameter compliance
# --------------------------------------------------------------------------- #
def load_param_rules() -> dict:
    rules = json.loads(PARAMS_JSON.read_text(encoding="utf-8"))
    return rules["surfaces"]


def compliance_for_category(category: str, rules: dict) -> dict | None:
    alias = {
        "ground_plane": "field_floor_mat",
        "robot_wheel": "robot_wheel",
        "robot_chassis": "robot_chassis",
        "mover_prop": "mover_prop",
        "steel_fence": "steel_fence",
        "high_ground": "high_ground",
        "ramp_surface": "ramp_surface",
        "building_shell": "building_shell",
    }
    key = alias.get(category)
    return rules.get(key) if key else None


def check_contact_params(model: mujoco.MjModel, gids: list[int], rules: dict) -> dict:
    entries: list[dict] = []
    n_deviations = 0
    n_hard = 0
    for gid in gids:
        name = geom_name(model, gid)
        category = classify(name)
        rec = compliance_for_category(category, rules)
        friction = [float(v) for v in model.geom_friction[gid]]
        solref = [float(v) for v in model.geom_solref[gid]]
        solimp = [float(v) for v in model.geom_solimp[gid]]
        margin = float(model.geom_margin[gid])
        condim = int(model.geom_condim[gid])
        dev: list[str] = []
        hard: list[str] = []

        if rec is not None:
            rf = rec["friction"]["value"]
            rr = rec["solref"]["value"]
            ri = rec["solimp"]["value"]
            rm = float(rec["margin"]["value"])
            rc = int(rec["condim"]["value"])
            if abs(friction[0] - rf[0]) > 0.25:
                dev.append(f"friction_sliding {friction[0]:.3f} != recommended {rf[0]:.3f}")
            if abs(solref[0] - rr[0]) / rr[0] > 0.25:
                dev.append(f"solref timeconst {solref[0]:.4f} != recommended {rr[0]:.4f}")
            if abs(solimp[0] - ri[0]) > 0.05 or abs(solimp[1] - ri[1]) > 0.05:
                dev.append(f"solimp {[round(x,3) for x in solimp]} != recommended {ri}")
            if abs(margin - rm) > 1e-9:
                hard.append(f"margin {margin} != recommended 0 (contact shell may cause standoff)")
            if condim != rc:
                dev.append(f"condim {condim} != recommended {rc}")
        # Hard rules independent of category table.
        if solref[0] < MIN_SOLREF_TIMECONST - 1e-9:
            hard.append(f"solref timeconst {solref[0]:.4f} < 2*dt={MIN_SOLREF_TIMECONST}")
        if margin > 1e-9 and category != "mover_prop":
            hard.append(f"margin {margin} > 0 on a static surface")

        if hard:
            n_hard += 1
        if dev:
            n_deviations += 1
        entries.append({
            "name": name, "category": category,
            "friction": friction, "solref": solref, "solimp": solimp,
            "margin": margin, "condim": condim,
            "deviations": dev, "hard_violations": hard,
            "status": "FAIL" if hard else ("WARN" if dev else "PASS"),
        })

    status = "FAIL" if n_hard else ("WARN" if n_deviations else "PASS")
    return {"status": status, "n_checked": len(entries),
            "n_hard_violations": n_hard, "n_deviations": n_deviations,
            "entries": entries}


# --------------------------------------------------------------------------- #
# Check battery
# --------------------------------------------------------------------------- #
def run_checks(model: mujoco.MjModel, data: mujoco.MjData, xml: str,
               rules: dict) -> dict:
    static_gids = [g for g in range(model.ngeom)
                   if int(model.geom_bodyid[g]) == 0]
    raw = parse_xml_geom_attrs(xml)

    snapshots: list[dict] = []
    for gid in static_gids:
        name = geom_name(model, gid)
        gtype = int(model.geom_type[gid])
        aabb = geom_aabb(model, data, gid)
        snapshots.append({
            "gid": gid, "name": name, "type": GEOM_TYPE.get(gtype, str(gtype)),
            "module": _module_prefix(name),
            "contype": int(model.geom_contype[gid]),
            "conaffinity": int(model.geom_conaffinity[gid]),
            "rgba": [round(float(v), 4) for v in model.geom_rgba[gid]],
            "group": int(model.geom_group[gid]),
            "aabb_lo": [round(float(v), 4) for v in aabb[0]] if aabb else None,
            "aabb_hi": [round(float(v), 4) for v in aabb[1]] if aabb else None,
            "fence": is_fence(name),
        })

    # ---- a. ghost obstacle: entity geom must participate in collision ---- #
    ghost: list[dict] = []
    paint_as_geom: list[dict] = []
    for s in snapshots:
        if s["type"] == "plane":
            continue
        if s["contype"] == 0 or s["conaffinity"] == 0:
            ghost.append({"name": s["name"], "contype": s["contype"],
                          "conaffinity": s["conaffinity"], "type": s["type"],
                          "reason": "entity geom with contype/conaffinity=0 (draw-only ghost)"})
        low = s["name"].lower()
        if any(h in low for h in PAINT_NAME_HINTS) and s["type"] != "plane":
            paint_as_geom.append({"name": s["name"], "type": s["type"],
                                  "reason": "paint/line/zone hint in name but implemented as solid geometry"})
    check_ghost = {"status": "FAIL" if ghost else "PASS",
                   "n_checked": len(snapshots), "violations": ghost,
                   "paint_as_geometry": paint_as_geom}

    # ---- b. visible == collision consistency ---- #
    draw_only: list[dict] = []
    collide_only: list[dict] = []
    by_module: dict[str, list[dict]] = {}
    for s in snapshots:
        visible = s["rgba"][3] > 0.01
        collide = s["contype"] > 0 and s["conaffinity"] > 0
        by_module.setdefault(s["module"], []).append(s)
        if visible and not collide:
            draw_only.append({"name": s["name"], "rgba": s["rgba"],
                              "contype": s["contype"], "conaffinity": s["conaffinity"]})
        if not visible and collide:
            collide_only.append({"name": s["name"], "rgba": s["rgba"],
                                 "contype": s["contype"], "conaffinity": s["conaffinity"]})
    split_suspects: list[dict] = []
    for mod, items in by_module.items():
        collide_names = [i["name"] for i in items if i["contype"] > 0 and i["conaffinity"] > 0]
        noncollide_names = [i["name"] for i in items if not (i["contype"] > 0 and i["conaffinity"] > 0)]
        if collide_names and noncollide_names:
            split_suspects.append({"module": mod, "colliding": collide_names,
                                   "non_colliding": noncollide_names})
    check_vc = {"status": "FAIL" if (draw_only or collide_only) else "PASS",
                "n_checked": len(snapshots),
                "draw_only": draw_only, "collide_only": collide_only,
                "module_split_suspects": split_suspects}

    # ---- c. floating check ---- #
    floating: list[dict] = []
    aabbs = {s["gid"]: geom_aabb(model, data, s["gid"]) for s in snapshots}
    for s in snapshots:
        if s["type"] == "plane":
            continue
        a = aabbs[s["gid"]]
        if a is None:
            continue
        if a[0][2] <= FLOAT_Z_EPS:
            continue
        supported = False
        for t in snapshots:
            if t["gid"] == s["gid"] or t["type"] == "plane":
                continue
            b = aabbs[t["gid"]]
            if b is not None and aabb_intersect(a, b):
                supported = True
                break
        if not supported:
            floating.append({"name": s["name"], "z_min": round(float(a[0][2]), 4),
                             "aabb_lo": [round(float(v), 4) for v in a[0]],
                             "aabb_hi": [round(float(v), 4) for v in a[1]]})
    check_float = {"status": "FAIL" if floating else "PASS",
                   "n_checked": len(snapshots) - sum(1 for s in snapshots if s["type"] == "plane"),
                   "violations": floating}

    # ---- d. out of bounds ---- #
    oob: list[dict] = []
    for s in snapshots:
        if s["type"] == "plane":
            continue
        a = aabbs[s["gid"]]
        if a is None:
            continue
        relax = FENCE_RELAX_M if s["fence"] else 0.0
        lo, hi = a
        # A geom that lies entirely inside the fence wall band (field bounds expanded by the
        # fence thickness) and never touches the open interior is part of the fence assembly
        # (e.g. the light strips embedded in the fence wall). Such geoms get the same outer
        # relaxation as the fence itself; anything that intrudes into the interior keeps 0.
        fence_attached = (not s["fence"]) and (
            hi[0] <= BOUND_X[1] + FENCE_RELAX_M + AABB_EPS_M and lo[0] >= BOUND_X[0] - FENCE_RELAX_M - AABB_EPS_M
            and hi[1] <= BOUND_Y[1] + FENCE_RELAX_M + AABB_EPS_M and lo[1] >= BOUND_Y[0] - FENCE_RELAX_M - AABB_EPS_M
            and (hi[0] <= BOUND_X[0] + AABB_EPS_M or lo[0] >= BOUND_X[1] - AABB_EPS_M
                 or hi[1] <= BOUND_Y[0] + AABB_EPS_M or lo[1] >= BOUND_Y[1] - AABB_EPS_M))
        if fence_attached:
            relax = FENCE_RELAX_M
        outside = (lo[0] < BOUND_X[0] - relax - AABB_EPS_M or hi[0] > BOUND_X[1] + relax + AABB_EPS_M
                   or lo[1] < BOUND_Y[0] - relax - AABB_EPS_M or hi[1] > BOUND_Y[1] + relax + AABB_EPS_M)
        if outside:
            oob.append({"name": s["name"], "fence": s["fence"],
                        "fence_attached": bool(fence_attached),
                        "aabb_lo": [round(float(v), 4) for v in lo],
                        "aabb_hi": [round(float(v), 4) for v in hi],
                        "relax_m": relax})
    check_bounds = {"status": "FAIL" if oob else "PASS",
                    "bounds": {"x": list(BOUND_X), "y": list(BOUND_Y),
                               "fence_relax_m": FENCE_RELAX_M},
                    "violations": oob}

    # ---- e. mesh quality ---- #
    meshes: list[dict] = []
    for s in snapshots:
        if s["type"] == "mesh":
            mq = mesh_quality(model, s["gid"])
            mq["name"] = s["name"]
            meshes.append(mq)
    mesh_fail = [m for m in meshes if not m["closed"] or m["degenerate_faces"]]
    check_mesh = {"status": "FAIL" if mesh_fail else "PASS",
                  "n_meshes": len(meshes), "meshes": meshes,
                  "note": "Full mesh self-intersection (triangle-triangle) is not "
                          "computed; closedness / degenerate faces / signed volume "
                          "are the simplified proxies per contract §3."}

    # ---- f. contact parameters ---- #
    check_params = check_contact_params(model, static_gids, rules)

    # ---- g. static-static penetration after mj_forward ---- #
    pen_pairs: list[dict] = []
    min_dist = 0.0
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        if int(model.geom_bodyid[g1]) != 0 or int(model.geom_bodyid[g2]) != 0:
            continue
        dist = float(c.dist)
        min_dist = min(min_dist, dist)
        if dist < 0.0:
            pen_pairs.append({"geom1": geom_name(model, g1), "geom2": geom_name(model, g2),
                              "dist_m": round(dist, 6), "penetration_mm": round(-dist * 1000, 4)})
    max_pen = -min_dist if min_dist < 0 else 0.0
    check_pen = {"status": "FAIL" if max_pen >= PEN_TARGET_M else "PASS",
                 "target_max_penetration_m": PEN_TARGET_M,
                 "min_contact_dist_m": round(min_dist, 6),
                 "max_penetration_depth_m": round(max_pen, 6),
                 "n_static_static_contacts": int(data.ncon),
                 "penetrating_pairs": pen_pairs}

    # ---- asset usage (informational: declared but unreferenced textures) ---- #
    assets = parse_xml_assets(xml)
    unreferenced_mat = [m for m in assets["materials"] if m not in assets["referenced_materials"]]
    asset_usage = {
        "textures_declared": assets["textures"],
        "materials_declared": assets["materials"],
        "materials_referenced": assets["referenced_materials"],
        "unreferenced_materials": unreferenced_mat,
        "note": "A declared-but-unreferenced material means the corresponding "
                "texture (e.g. ground paint) is not bound to any geom yet.",
    }

    checks = {
        "a_ghost_obstacle": check_ghost,
        "b_vis_collision_consistency": check_vc,
        "c_floating": check_float,
        "d_out_of_bounds": check_bounds,
        "e_mesh_quality": check_mesh,
        "f_contact_params": check_params,
        "g_static_penetration": check_pen,
    }
    fail_reasons = [k for k, v in checks.items() if v["status"] == "FAIL"]
    return {"checks": checks, "geoms": snapshots, "asset_usage": asset_usage,
            "verdict": "FAIL" if fail_reasons else "PASS",
            "fail_reasons": fail_reasons}


# --------------------------------------------------------------------------- #
# Offscreen rendering (mujoco.Renderer, no desktop window)
# --------------------------------------------------------------------------- #
VIEWS = [
    {"key": "topdown", "file": "view_topdown_az0_el-90.png",
     "lookat": [0.0, 0.0, 0.0], "distance": 34.0, "elevation": -90.0, "azimuth": 0.0,
     "desc": "俯视（正交顶视，el=-90°）"},
    {"key": "front", "file": "view_front_el0_az0.png",
     "lookat": [0.0, 0.0, 0.0], "distance": 32.0, "elevation": 0.0, "azimuth": 0.0,
     "desc": "正视（+x 端水平看向中心，el=0°）"},
    {"key": "iso45", "file": "view_iso_el35_az45.png",
     "lookat": [0.0, 0.0, 0.0], "distance": 30.0, "elevation": 35.264, "azimuth": 45.0,
     "desc": "45° 轴测（el=35.3°, az=45°）"},
    {"key": "red_end", "file": "view_red_end_az180.png",
     "lookat": [0.0, 0.0, 0.0], "distance": 32.0, "elevation": 8.0, "azimuth": 180.0,
     "desc": "红方端（-x 方向看向中心）"},
    {"key": "blue_end", "file": "view_blue_end_az0.png",
     "lookat": [0.0, 0.0, 0.0], "distance": 32.0, "elevation": 8.0, "azimuth": 0.0,
     "desc": "蓝方端（+x 方向看向中心）"},
    {"key": "closeup_center", "file": "view_closeup_center.png",
     "lookat": [0.0, 0.0, 0.2], "distance": 9.0, "elevation": 30.0, "azimuth": 45.0,
     "desc": "近景·中央任务线"},
    {"key": "closeup_redbase", "file": "view_closeup_redbase.png",
     "lookat": [-12.6, 0.0, 0.2], "distance": 6.0, "elevation": 20.0, "azimuth": 180.0,
     "desc": "近景·红方基地"},
]


def render_views(model: mujoco.MjModel, data: mujoco.MjData, render_dir: Path) -> dict:
    render_dir.mkdir(parents=True, exist_ok=True)
    images: list[dict] = []
    try:
        renderer = mujoco.Renderer(model, 360, 640)
        for v in VIEWS:
            cam = mujoco.MjvCamera()
            cam.lookat = np.array(v["lookat"], dtype=float)
            cam.distance = float(v["distance"])
            cam.elevation = float(v["elevation"])
            cam.azimuth = float(v["azimuth"])
            renderer.update_scene(data, camera=cam)
            arr = renderer.render()
            out = render_dir / v["file"]
            from PIL import Image
            Image.fromarray(arr).save(out)
            images.append({"key": v["key"], "file": v["file"], "abs_path": str(out),
                           "desc": v["desc"], "shape": list(arr.shape),
                           "lookat": v["lookat"], "distance": v["distance"],
                           "elevation": v["elevation"], "azimuth": v["azimuth"]})
        return {"ok": True, "method": "headless mujoco.Renderer (no desktop window)",
                "images": images}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}",
                "note": "Offscreen rendering unavailable; static checks still reported.",
                "images": images}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Static field verification + offscreen render compare.")
    ap.add_argument("--spec", default=str(SPEC_DEFAULT))
    ap.add_argument("--out-json", default=str(OUT_JSON_DEFAULT))
    ap.add_argument("--render-dir", default=str(RENDER_DIR_DEFAULT))
    ap.add_argument("--skip-render", action="store_true",
                    help="Skip offscreen rendering even if the Renderer is available.")
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    rules = load_param_rules()
    xml, model, data, used, found = compose(spec)

    result = run_checks(model, data, xml, rules)

    render_report = {"ok": None, "images": []}
    if not args.skip_render:
        render_report = render_views(model, data, Path(args.render_dir))
    else:
        render_report = {"ok": None, "skipped": True, "note": "--skip-render set."}

    report = {
        "tool": "verify_field v1 (headless; mujoco.Renderer offscreen only, no desktop window)",
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "python": sys.executable,
            "mujoco_version": mujoco.__version__,
            "numpy_version": np.__version__,
            "spec": str(Path(args.spec)),
            "spec_status": spec.get("_meta", {}).get("status", "unknown"),
            "modules_used": used,
            "modules_found": found,
            "ngeom_total": int(model.ngeom),
        },
        "thresholds": {
            "penetration_target_m": PEN_TARGET_M,
            "deep_penetration_m": DEEP_PEN_M,
            "bound_x": list(BOUND_X),
            "bound_y": list(BOUND_Y),
            "fence_relax_m": FENCE_RELAX_M,
            "floating_z_eps_m": FLOAT_Z_EPS,
        },
        "verdict": result["verdict"],
        "fail_reasons": result["fail_reasons"],
        "checks": result["checks"],
        "geoms": result["geoms"],
        "asset_usage": result["asset_usage"],
        "render": render_report,
    }

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(out),
        "verdict": report["verdict"],
        "fail_reasons": report["fail_reasons"],
        "ngeom": model.ngeom,
        "modules_used": used,
        "render_ok": render_report.get("ok"),
        "render_images": len(render_report.get("images", [])),
    }, ensure_ascii=False, indent=2))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
