"""Probe: can we set hfield elevation via model.hfield_data after compile (no file)?
Also test inline elevation XML attribute, and a sphere resting on a sloped hfield.
"""
from __future__ import annotations
import json
import mujoco
import numpy as np

out = {}

# Approach A: hfield asset no file, then write model.hfield_data
xml = """
<mujoco>
  <asset><hfield name="hf" nrow="32" ncol="32" size="1.0 1.0 0.06 0.02"/></asset>
  <worldbody>
    <geom type="hfield" hfield="hf" pos="0 0 0" friction="1.0 0.005 0.0001"/>
    <body name="ball" pos="0 0 0.4">
      <freejoint/>
      <geom type="sphere" size="0.05" mass="0.2"/>
    </body>
  </worldbody>
</mujoco>
"""
try:
    m = mujoco.MjModel.from_xml_string(xml)
    out["hfield_data_len"] = int(m.hfield_data.size)
    out["hfield_nrow_ncol"] = [int(m.hfield_nrow[0]), int(m.hfield_ncol[0])]
    # Build a smooth bump: elevation in [0,1]
    nr, nc = int(m.hfield_nrow[0]), int(m.hfield_ncol[0])
    xs = np.linspace(-1, 1, nc)
    ys = np.linspace(-1, 1, nr)
    X, Y = np.meshgrid(xs, ys)
    elev = 0.5 + 0.5 * np.exp(-(X**2 + Y**2) / 0.3)  # center high
    elev = np.clip(elev, 0, 1).astype(np.float32)
    m.hfield_data[:] = elev.ravel()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(1500):
        mujoco.mj_step(m, d)
    ball_z = float(d.qpos[2])
    out["A_ball_rest_z"] = round(ball_z, 4)
    out["A_expected_center_top"] = round(0.06 * 1.0 + 0.05, 4)  # size_z*max_elev + radius
    out["A_ok"] = abs(ball_z - (0.06 + 0.05)) < 0.02
except Exception as e:
    out["A_error"] = repr(e)[:300]

# Approach B: inline elevation attribute in XML
try:
    nr = nc = 8
    elev = np.linspace(0, 1, nr * nc)
    elev_str = " ".join(f"{v:.4f}" for v in elev)
    xml_b = f"""
<mujoco>
  <asset><hfield name="hf" nrow="{nr}" ncol="{nc}" size="1 1 0.05 0.01" elevation="{elev_str}"/></asset>
  <worldbody><geom type="hfield" hfield="hf"/></worldbody>
</mujoco>
"""
    m = mujoco.MjModel.from_xml_string(xml_b)
    out["B_inline_elevation"] = "ok"
except Exception as e:
    out["B_inline_elevation"] = repr(e)[:200]

print(json.dumps(out, indent=2))