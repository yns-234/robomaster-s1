"""Compose the RMUC battlefield from `spec/field_spec.json` + the per-module emitters.

Headless only (no viewer, no GPU). Used by the Organizer for integration and by the
verification sub-tasks for static checks.

Usage:
  python compose_field.py --spec ...\\spec\\field_spec.json --out-xml field.xml --report compose_report.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # ...\rmuc_rebuild
MODULES_DIR = ROOT / "modules"
CONTACT_PARAMS = ROOT / "tools" / "phys_params" / "contact_params.json"
SIM_DT = 0.002


def load_module(path: Path):
    name = path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def collect_modules() -> list[tuple[str, Path]]:
    out = []
    for p in sorted(MODULES_DIR.glob("*/module_*.py")):
        out.append((p.parent.name, p))
    return out


def floor_attrs() -> str:
    """Contact attributes for the official PVC floor (from the calibrated table)."""
    default = ('contype="1" conaffinity="1" condim="3" friction="0.85 0.005 0.0001" '
               'solref="0.008 1" solimp="0.95 0.99 0.001 0.5 2" margin="0"')
    try:
        cp = json.loads(CONTACT_PARAMS.read_text(encoding="utf-8"))
        surf = cp["surfaces"]["field_floor_mat"]
        fr = " ".join(str(v) for v in surf["friction"]["value"])
        sr = " ".join(str(v) for v in surf["solref"]["value"])
        si = " ".join(str(v) for v in surf["solimp"]["value"])
        return (f'contype="{surf["contype"]["value"]}" conaffinity="{surf["conaffinity"]["value"]}" '
                f'condim="{surf["condim"]["value"]}" friction="{fr}" solref="{sr}" solimp="{si}" '
                f'margin="{surf["margin"]["value"]}"')
    except Exception:
        return default


def collect(spec: dict, modules: list[tuple[str, Path]] | None = None) -> dict:
    """Return {'assets','geoms','bodies','lights','modules'} assembled from every module."""
    assets: list[str] = []
    geoms: list[str] = []
    bodies: list[str] = []
    lights: list[str] = []
    used: list[str] = []
    for name, path in (modules if modules is not None else collect_modules()):
        mod = load_module(path)
        if not hasattr(mod, "emit"):
            continue
        res = mod.emit(spec) or {}
        geoms.extend(res.get("geoms", []))
        bodies.extend(res.get("bodies", []))
        assets.extend(res.get("assets", []))
        lights.extend(res.get("lights", []))
        if hasattr(mod, "emit_assets"):
            assets.extend(mod.emit_assets(spec) or [])
        used.append(name)
    return {"assets": assets, "geoms": geoms, "bodies": bodies, "lights": lights,
            "modules": used}


def build_xml(spec: dict, modules: list[tuple[str, Path]] | None = None) -> tuple[str, list[str]]:
    parts = collect(spec, modules)
    field = spec.get("field", {})
    fr = field.get("floor_rgba", [0.74, 0.77, 0.80, 1.0])
    hx = float(field.get("len_x", 28.0)) / 2.0
    hy = float(field.get("wid_y", 15.0)) / 2.0
    mat = ' material="rmuc_floor_mat"' if any("rmuc_floor_mat" in a for a in parts["assets"]) else ""
    asset_xml = ("  <asset>\n" + "\n".join(parts["assets"]) + "\n  </asset>") if parts["assets"] else ""
    xml = f"""
<mujoco model="rmuc_field">
  <compiler angle="radian"/>
  <option timestep="{SIM_DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
{asset_xml}
  <worldbody>
    <light pos="0 0 12" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
{chr(10).join(parts["lights"])}
    <geom name="floor" type="plane" size="{hx:.4f} {hy:.4f} 0.1" {floor_attrs()}
          rgba="{fr[0]} {fr[1]} {fr[2]} {fr[3]}"{mat}/>
{chr(10).join(parts["geoms"])}
{chr(10).join(parts["bodies"])}
  </worldbody>
</mujoco>
"""
    return xml, parts["modules"]


def static_report(model, data) -> dict:
    rows = []
    for i in range(model.ngeom):
        if model.geom_bodyid[i] != 0:
            continue
        pos = np.array(data.geom_xpos[i])
        size = np.array(model.geom_size[i])
        gtype = int(model.geom_type[i])
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            half = np.abs(data.geom_xmat[i].reshape(3, 3)) @ size
        elif gtype == mujoco.mjtGeom.mjGEOM_PLANE:
            half = np.array([size[0], size[1], 0.0])
        else:
            r = float(np.max(size))
            half = np.array([r, r, r])
        rows.append({
            "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}",
            "type": gtype,
            "pos": [round(float(v), 4) for v in pos],
            "aabb_min": [round(float(v), 4) for v in (pos - half)],
            "aabb_max": [round(float(v), 4) for v in (pos + half)],
            "contype": int(model.geom_contype[i]),
            "conaffinity": int(model.geom_conaffinity[i]),
            "margin": float(model.geom_margin[i]),
            "friction": [round(float(v), 5) for v in model.geom_friction[i]],
            "solref": [round(float(v), 5) for v in model.geom_solref[i]],
            "solimp": [round(float(v), 5) for v in model.geom_solimp[i]],
        })
    plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
    floating = [r["name"] for r in rows if r["aabb_min"][2] > 1e-6 and r["type"] != plane]
    ghost = [r["name"] for r in rows if r["contype"] == 0 or r["conaffinity"] == 0]
    return {"n_static_geoms": len(rows), "geoms": rows,
            "floating_suspects": floating, "non_colliding_statics": ghost}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "spec" / "field_spec.json"))
    ap.add_argument("--out-xml", default=str(ROOT / "tools" / "integrate" / "field_composed.xml"))
    ap.add_argument("--report", default=str(ROOT / "tools" / "integrate" / "compose_report.json"))
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    xml, used = build_xml(spec)
    Path(args.out_xml).write_text(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rep = static_report(model, data)
    rep["modules_used"] = used
    rep["modules_found"] = [n for n, _ in collect_modules()]
    rep["ngeom_total"] = int(model.ngeom)
    Path(args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[compose] modules={used} ngeom={model.ngeom} "
          f"floating_suspects={len(rep['floating_suspects'])} "
          f"non_colliding_statics={len(rep['non_colliding_statics'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
