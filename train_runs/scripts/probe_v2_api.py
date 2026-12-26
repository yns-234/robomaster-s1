"""One-off API probe for WS4 scenes_v2: MuJoCo version, MjSpec hfield support,
mocap/kinematic options, offscreen renderer. Run with .venv-sim python.
"""
from __future__ import annotations
import json
import sys

import mujoco
import numpy as np

out = {"mujoco": mujoco.__version__, "python": sys.version.split()[0]}

spec_methods = [m for m in dir(mujoco.MjSpec) if not m.startswith("_")]
out["MjSpec_methods"] = spec_methods

# Heightfield support?
out["has_add_hfield"] = hasattr(mujoco.MjSpec, "add_hfield")
if hasattr(mujoco.MjSpec, "add_hfield"):
    s = mujoco.MjSpec()
    try:
        hf = s.add_hfield()
        out["hfield_type"] = type(hf).__name__
        out["hfield_attrs"] = [a for a in dir(hf) if not a.startswith("_")]
    except Exception as e:
        out["hfield_add_error"] = repr(e)

# Try a minimal hfield XML with inline elevation data (MuJoCo 3.x supports 'content'?)
xml_try = """
<mujoco>
  <asset>
    <hfield name="hf" nrow="8" ncol="8" size="1 1 0.05 0.01"/>
  </asset>
  <worldbody>
    <geom type="hfield" hfield="hf" pos="0 0 0"/>
  </worldbody>
</mujoco>
"""
try:
    m = mujoco.MjModel.from_xml_string(xml_try)
    out["hfield_no_file_compile"] = "ok"
except Exception as e:
    out["hfield_no_file_compile"] = repr(e)[:200]

# hfield from PNG file
try:
    from PIL import Image
    import tempfile, os
    elev = (np.random.default_rng(0).random((16, 16)) * 65535).astype(np.uint16)
    p = os.path.join(tempfile.gettempdir(), "probe_hf.png")
    Image.fromarray(elev).save(p)
    xml_png = f"""
<mujoco>
  <asset><hfield name="hf" file="{p}" size="1 1 0.05 0.01"/></asset>
  <worldbody><geom type="hfield" hfield="hf" pos="0 0 0"/></worldbody>
</mujoco>
"""
    m = mujoco.MjModel.from_xml_string(xml_png)
    out["hfield_png_compile"] = "ok"
    out["hfield_nrow"] = int(m.hfield_nrow[0])
except Exception as e:
    out["hfield_png_compile"] = repr(e)[:200]

# MjSpec hfield elevation set + compile
if hasattr(mujoco.MjSpec, "add_hfield"):
    try:
        s = mujoco.MjSpec()
        hf = s.add_hfield()
        hf.name = "hf"
        hf.nrow = 16
        hf.ncol = 16
        hf.size = [1.0, 1.0, 0.05, 0.01]
        data = np.linspace(0, 1, 256, dtype=np.float32)
        if hasattr(hf, "set_data"):
            hf.set_data(data)
            out["hfield_set_data"] = "ok"
        elif hasattr(hf, "data"):
            hf.data = data
            out["hfield_data_attr"] = "ok"
        g = s.worldbody.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_HFIELD
        g.hfieldname = "hf"
        m = s.compile()
        out["hfield_spec_compile"] = "ok"
    except Exception as e:
        out["hfield_spec_compile"] = repr(e)[:300]

# Renderer offscreen
try:
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom type='plane' size='1 1 .1'/></worldbody></mujoco>")
    r = mujoco.Renderer(m, height=64, width=64)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r.update_scene(d)
    img = r.render()
    out["renderer_ok"] = True
    out["render_shape"] = list(img.shape)
    r.close()
except Exception as e:
    out["renderer_ok"] = False
    out["renderer_error"] = repr(e)[:300]

# slide joint + position actuator sanity (moving obstacle mechanism)
xml_slide = """
<mujoco>
  <worldbody>
    <geom type="plane" size="5 5 .1"/>
    <body name="slider" pos="0 0 0.1">
      <joint name="sx" type="slide" axis="0 1 0" damping="20"/>
      <geom type="box" size=".05 .15 .05" mass="1.0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a_sx" joint="sx" kp="200" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""
try:
    m = mujoco.MjModel.from_xml_string(xml_slide)
    d = mujoco.MjData(m)
    for i in range(200):
        d.ctrl[0] = 0.5 * np.sin(0.05 * i)
        mujoco.mj_step(m, d)
    out["slide_actuator_ok"] = True
    out["slide_final_qpos"] = round(float(d.qpos[0]), 4)
except Exception as e:
    out["slide_actuator_ok"] = False
    out["slide_error"] = repr(e)[:200]

print(json.dumps(out, indent=2))