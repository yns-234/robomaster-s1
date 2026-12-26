"""Shared acceptance checker for the Wave-3 detail modules (headless, CPU only).

It composes the field twice - once with the five Wave-1/2 modules only, once with
those five plus ONE detail module - and then verifies every hard rule that the
detail modules must satisfy before the Organizer integrates them:

  C1  every new geom is real collision: contype=1, conaffinity=1, margin=0
  C2  every new geom stays inside the field envelope and above the ground
  C3  every new geom is grounded or supported (touches the floor or another geom)
  C4  no new geom intrudes into a task-corridor keep-clear zone
  C5  no new geom penetrates an existing static geom by more than 1 mm
      (true signed distance via mujoco.mj_geomDistance; AABB fallback for mesh pairs,
       which MuJoCo's distance query does not support - see attach_declarations.json)
  C6  no new geom opens a robot-trapping narrow gap (< 0.30 m between two
      trapping-capable solids; 0.30-0.40 m and unreachable pairs are warnings that
      must be justified in the module report)
  C7  naming: unique names, all new geoms carry the module prefix
  C8  mesh assets used by new geoms are closed, manifold and have positive volume
  C9  the Wave-1/2 field is untouched (same geom names, same world AABBs)

Usage:
  python tools/detail_check/detail_check.py \
      --module modules/d_fence/module_d_fence.py --prefix dfence_ \
      --out modules/d_fence/selfcheck_d_fence.json

Optional: modules/<dir>/attach_declarations.json
  {"pairs": [{"a": "dhigh_strip_01", "b": "trap_red_frustum",
              "max_overlap_m": 0.02, "reason": "surface-mounted on the 43 deg face"}]}
  Declared pairs are surface mounts on a mesh/slanted face that the AABB fallback
  cannot resolve; they are still reported, and the overlap must stay <= max_overlap_m.

Exit code 0 = PASS, 1 = FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]                      # ...\rmuc_rebuild
sys.path.insert(0, str(ROOT / "tools" / "integrate"))
import compose_field as CF                                        # noqa: E402

EXISTING = ["central_high", "field_skeleton", "ground_paint", "structures", "trap_road"]
TOL = 1e-3                       # 1 mm geometric tolerance
ENV_X, ENV_Y, ENV_ZMAX = 14.17, 7.67, 4.0
DISTMAX = 10.0
TRAP_ZMAX = 0.10                 # a solid must reach 10 cm to be able to trap
TRAP_REACH_Z = 0.45              # robot can only reach below 45 cm

# --- keep-clear zones (metres, world frame) ---------------------------------- #
# Derived from the three RMUC task scenes in phys_scenes_v2.build_rmuc_scenes()
# (2026-12-22 correction: NO tunnel, every line runs on the ground OUTSIDE the
# central high ground):
#   101 rmuc_a_north_bypass      : rect x[-6.0, 12.0]  y0 =  6.95  (north ground corridor)
#   102 rmuc_b_south_road        : rect x[-5.5,  5.5]  y0 = -6.85  (south road corridor)
#   103 rmuc_c_full_field_north  : rect x[-12.0, 12.0] y0 =  6.95  (full-field north line)
# The robot envelope is 0.30 x 0.24 x 0.30 m, so the swept band is y0 +/- 0.12 plus a
# safety margin; nothing may be added inside it. The south corridor also carries the
# six official 11 mm road bumps, which the robot drives over.
KEEP_CLEAR = [
    ("Z1_north_corridor", (-12.20, 6.55, 0.00), (12.20, 7.45, 0.60)),
    ("Z2_south_corridor", (-12.20, -7.45, 0.00), (12.20, -6.55, 0.60)),
]


def world_aabb(model, data, gid):
    """World-space AABB from the real geometry (mesh vertices when it is a mesh)."""
    if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if mid < 0:
            return None, None
        vadr = int(model.mesh_vertadr[mid])
        vnum = int(model.mesh_vertnum[mid])
        V = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=float)
    else:
        hs = np.asarray(model.geom_aabb[gid][3:], dtype=float)
        V = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                     dtype=float) * hs
    R = np.asarray(data.geom_xmat[gid], dtype=float).reshape(3, 3)
    p = np.asarray(data.geom_xpos[gid], dtype=float)
    W = V @ R.T + p
    return W.min(axis=0), W.max(axis=0)


def build(modules):
    spec = json.loads((ROOT / "spec" / "field_spec.json").read_text(encoding="utf-8"))
    xml, used = CF.build_xml(spec, modules)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, used, xml


def geom_table(model, data):
    rows = {}
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) != 0:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        lo, hi = world_aabb(model, data, g)
        rows[name] = {
            "gid": g,
            "type": int(model.geom_type[g]),
            "lo": lo, "hi": hi,
            "contype": int(model.geom_contype[g]),
            "conaffinity": int(model.geom_conaffinity[g]),
            "margin": float(model.geom_margin[g]),
            "solref": [round(float(x), 5) for x in model.geom_solref[g]],
            "solimp": [round(float(x), 5) for x in model.geom_solimp[g]],
            "friction": [round(float(x), 5) for x in model.geom_friction[g]],
            "mesh_id": int(model.geom_dataid[g]),
        }
    return rows


def aabb_sep_overlap(lo1, hi1, lo2, hi2):
    """Return (separation, overlap_depth) for two AABBs."""
    gaps = [max(lo1[i] - hi2[i], lo2[i] - hi1[i]) for i in range(3)]
    ov = [min(hi1[i], hi2[i]) - max(lo1[i], lo2[i]) for i in range(3)]
    if all(o > 0 for o in ov):
        return 0.0, min(ov)
    return max(gaps), 0.0


def pair_distance(model, data, t1, t2):
    """Signed distance between two geoms: negative = penetration.

    Uses mujoco.mj_geomDistance (exact for primitive pairs). MuJoCo does not
    support the distance query for mesh pairs, so those fall back to the AABB
    estimate and are flagged as approximate.
    """
    ft = np.zeros(6)
    try:
        v = float(mujoco.mj_geomDistance(model, data, t1["gid"], t2["gid"], DISTMAX, ft))
    except Exception:
        v = DISTMAX
    if v >= DISTMAX - 1e-9:
        if t1["lo"] is None or t2["lo"] is None:
            return None, True
        sep, ov = aabb_sep_overlap(t1["lo"], t1["hi"], t2["lo"], t2["hi"])
        return (-ov if ov > 0 else sep), True
    return v, False


def mesh_checks(model, mesh_ids):
    out = []
    for mid in sorted(set(mesh_ids)):
        if mid < 0:
            continue
        vadr = int(model.mesh_vertadr[mid]); vnum = int(model.mesh_vertnum[mid])
        fadr = int(model.mesh_faceadr[mid]); fnum = int(model.mesh_facenum[mid])
        V = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=float)
        F = np.asarray(model.mesh_face[fadr:fadr + fnum], dtype=int)
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid) or f"mesh{mid}"
        edges = {}
        for tri in F:
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = (min(a, b), max(a, b))
                edges[key] = edges.get(key, 0) + 1
        bad_edges = sum(1 for c in edges.values() if c != 2)
        vol = 0.0
        for tri in F:
            a, b, c = V[tri[0]], V[tri[1]], V[tri[2]]
            vol += float(np.dot(a, np.cross(b, c))) / 6.0
        out.append({"mesh": name, "nvert": vnum, "nface": fnum,
                    "non_manifold_edges": bad_edges, "volume_m3": round(vol, 6),
                    "pass": bool(vnum > 0 and fnum > 0 and bad_edges == 0 and vol > 0)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True, help="path to the detail module file")
    ap.add_argument("--prefix", required=True, help="required geom-name prefix, e.g. dfence_")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-no-geoms", action="store_true",
                    help="texture/light-only module: skip geom checks, still check C9")
    ap.add_argument("--also", action="append", default=[],
                    help="extra already-landed detail module file(s) to treat as part of the "
                         "baseline (repeatable); use it to catch cross-module overlaps/gaps")
    ap.add_argument("--declarations", default=None,
                    help="path to attach_declarations.json (default: next to the module)")
    args = ap.parse_args()

    mod_path = Path(args.module).resolve()
    mod_name = mod_path.parent.name
    existing = [(n, CF.MODULES_DIR / n / f"module_{n}.py") for n in EXISTING]
    for n, p in existing:
        if not p.exists():
            print(f"[detail_check] missing existing module {p}", file=sys.stderr)
            return 2

    decl_path = Path(args.declarations) if args.declarations else mod_path.parent / "attach_declarations.json"
    declared = {}
    if decl_path.exists():
        try:
            for row in json.loads(decl_path.read_text(encoding="utf-8")).get("pairs", []):
                key = tuple(sorted((row["a"], row["b"])))
                declared[key] = row
        except Exception as exc:                                   # noqa: BLE001
            print(f"[detail_check] could not read {decl_path}: {exc!r}", file=sys.stderr)
            return 2

    for extra in args.also:
        ep = Path(extra).resolve()
        existing.append((ep.parent.name, ep))

    base_model, base_data, base_used, _ = build(existing)
    base = geom_table(base_model, base_data)

    full = existing + [(mod_name, mod_path)]
    model, data, used, xml = build(full)
    table = geom_table(model, data)

    new_names = sorted(set(table) - set(base))
    checks = {}

    # ---- C9 existing field untouched ---------------------------------------- #
    changed = []
    for n, r in base.items():
        if n not in table:
            changed.append({"geom": n, "issue": "disappeared"})
            continue
        if r["lo"] is None or table[n]["lo"] is None:
            continue
        if float(np.max(np.abs(np.asarray(r["lo"]) - np.asarray(table[n]["lo"])))) > 1e-6 \
           or float(np.max(np.abs(np.asarray(r["hi"]) - np.asarray(table[n]["hi"])))) > 1e-6:
            changed.append({"geom": n, "issue": "moved_or_resized"})
    checks["C9_existing_field_untouched"] = {"pass": not changed, "changed": changed}

    # ---- C7 naming ----------------------------------------------------------- #
    bad_prefix = [n for n in new_names if not n.startswith(args.prefix)]
    checks["C7_naming"] = {"pass": not bad_prefix, "required_prefix": args.prefix,
                           "bad_names": bad_prefix, "n_new_geoms": len(new_names)}

    if args.allow_no_geoms and not new_names:
        for k in ("C1_collision", "C2_envelope", "C3_support", "C4_keep_clear",
                  "C5_no_overlap", "C6_narrow_gap", "C8_meshes"):
            checks[k] = {"pass": True, "note": "module emits no geoms (texture/lights only)"}
        rep = {"module": mod_name, "module_path": str(mod_path), "modules_used": used,
               "n_geom_total": int(model.ngeom), "n_new_geoms": 0,
               "n_lights": int(model.nlight), "checks": checks,
               "verdict": "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"}
        Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[detail_check] {mod_name}: no geoms, verdict={rep['verdict']}")
        return 0 if rep["verdict"] == "PASS" else 1

    # ---- C1 collision -------------------------------------------------------- #
    bad = [n for n in new_names
           if table[n]["contype"] != 1 or table[n]["conaffinity"] != 1 or table[n]["margin"] != 0.0]
    checks["C1_collision"] = {
        "pass": not bad, "bad": bad,
        "snapshot": {n: {"contype": table[n]["contype"], "conaffinity": table[n]["conaffinity"],
                         "margin": table[n]["margin"], "solref": table[n]["solref"],
                         "solimp": table[n]["solimp"], "friction": table[n]["friction"]}
                     for n in new_names},
    }

    # ---- C2 envelope --------------------------------------------------------- #
    bad = []
    for n in new_names:
        lo, hi = table[n]["lo"], table[n]["hi"]
        if lo is None:
            bad.append({"geom": n, "issue": "no_bounds"})
            continue
        if lo[0] < -ENV_X or hi[0] > ENV_X or lo[1] < -ENV_Y or hi[1] > ENV_Y \
           or lo[2] < -TOL or hi[2] > ENV_ZMAX:
            bad.append({"geom": n, "lo": [round(float(v), 4) for v in lo],
                        "hi": [round(float(v), 4) for v in hi]})
    checks["C2_envelope"] = {"pass": not bad, "envelope": {"x": ENV_X, "y": ENV_Y, "zmax": ENV_ZMAX},
                             "bad": bad}

    others = [n for n in table if n not in new_names and n != "floor"]

    # ---- C3 support ---------------------------------------------------------- #
    floating = []
    for n in new_names:
        lo, hi = table[n]["lo"], table[n]["hi"]
        if lo is None:
            continue
        if lo[2] <= TOL:
            continue
        supported = False
        for m in list(others) + [x for x in new_names if x != n]:
            d, _approx = pair_distance(model, data, table[n], table[m])
            if d is not None and d <= TOL:
                supported = True
                break
        if not supported:
            floating.append({"geom": n, "z_min": round(float(lo[2]), 4)})
    checks["C3_support"] = {"pass": not floating, "floating": floating}

    # ---- C4 keep clear ------------------------------------------------------- #
    hits = []
    for n in new_names:
        lo, hi = table[n]["lo"], table[n]["hi"]
        if lo is None:
            continue
        for zname, zlo, zhi in KEEP_CLEAR:
            if all(min(hi[i], zhi[i]) - max(lo[i], zlo[i]) > TOL for i in range(3)):
                hits.append({"geom": n, "zone": zname})
    checks["C4_keep_clear"] = {"pass": not hits, "zones": [
        {"name": z[0], "lo": list(z[1]), "hi": list(z[2])} for z in KEEP_CLEAR], "hits": hits}

    # ---- C5 overlap / C6 narrow gap ------------------------------------------ #
    overlaps, declared_mounts, narrow_fail, narrow_warn = [], [], [], []
    for n in new_names:
        t1 = table[n]
        if t1["lo"] is None:
            continue
        for m in list(others) + [x for x in new_names if x > n]:
            t2 = table[m]
            if t2["lo"] is None:
                continue
            d, approx = pair_distance(model, data, t1, t2)
            if d is None:
                continue
            key = tuple(sorted((n, m)))
            if d < -TOL:
                row = {"a": n, "b": m, "penetration_m": round(float(-d), 4),
                       "approximate": bool(approx)}
                decl = declared.get(key)
                if decl is not None and float(-d) <= float(decl.get("max_overlap_m", 0.02)) + TOL:
                    row["declared_reason"] = decl.get("reason", "")
                    declared_mounts.append(row)
                else:
                    overlaps.append(row)
                continue
            if d <= TOL:
                continue                      # touching / attached: allowed
            trap_capable = (t1["hi"][2] >= TRAP_ZMAX and t2["hi"][2] >= TRAP_ZMAX
                           and min(t1["lo"][2], t2["lo"][2]) <= TRAP_REACH_Z)
            row = {"a": n, "b": m, "gap_m": round(float(d), 4), "approximate": bool(approx)}
            if trap_capable and d < 0.30:
                narrow_fail.append(row)
            elif d < 0.40:
                narrow_warn.append(row)
    checks["C5_no_overlap"] = {"pass": not overlaps, "overlaps": overlaps,
                              "declared_surface_mounts": declared_mounts}
    checks["C6_narrow_gap"] = {"pass": not narrow_fail, "fail_pairs": narrow_fail,
                               "warn_pairs": narrow_warn,
                               "note": "warn_pairs must each be justified in the module report"}

    # ---- C8 meshes ----------------------------------------------------------- #
    meshes = mesh_checks(model, [table[n]["mesh_id"] for n in new_names])
    checks["C8_meshes"] = {"pass": all(m["pass"] for m in meshes), "meshes": meshes}

    verdict = "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"
    rep = {
        "module": mod_name,
        "module_path": str(mod_path),
        "modules_used": used,
        "n_geom_total": int(model.ngeom),
        "n_geom_existing": len(base),
        "n_new_geoms": len(new_names),
        "new_geom_names": new_names,
        "n_lights": int(model.nlight),
        "declarations_file": str(decl_path) if declared else None,
        "checks": checks,
        "verdict": verdict,
    }
    Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[detail_check] {mod_name}: new_geoms={len(new_names)} "
          f"lights={model.nlight} verdict={verdict}")
    for k, c in checks.items():
        if not c["pass"]:
            print(f"  FAIL {k}: {json.dumps(c, ensure_ascii=False)[:800]}")
    if declared_mounts:
        print(f"  NOTE declared surface mounts: {len(declared_mounts)}")
    if narrow_warn:
        print(f"  WARN C6 gaps to justify: {len(narrow_warn)}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
