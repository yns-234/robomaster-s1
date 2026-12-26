# -*- coding: utf-8 -*-
"""Probe available libraries in the sim venv. Temporary, own file."""
import sys, json, importlib

report = {"python": sys.version, "executable": sys.executable}

for mod in ["numpy", "mujoco", "PIL"]:
    try:
        m = importlib.import_module(mod)
        report[mod] = {"ok": True, "version": getattr(m, "__version__", "?")}
    except Exception as e:
        report[mod] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

# Check mujoco offscreen renderer availability hint
try:
    import mujoco
    m = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><geom type="plane" size="1 1 0.01"/></worldbody></mujoco>
    """)
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d)
    r = mujoco.Renderer(m, 64, 64)
    r.update_scene(d)
    img = r.render()
    report["renderer"] = {"ok": True, "shape": list(img.shape)}
except Exception as e:
    report["renderer"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

print(json.dumps(report, ensure_ascii=False, indent=2))
