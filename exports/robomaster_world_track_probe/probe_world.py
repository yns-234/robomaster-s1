"""Probe: 20 prefixed S1 copies + grid terrain in one MuJoCo model, offscreen camera speed."""
from __future__ import annotations
import copy
import math
import pathlib
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

REPO = pathlib.Path(r"D:\robomaster project\jumper-main\jumper-main")
V4 = REPO / "assets" / "robomaster" / "robomaster_s1_v4_cad.xml"
MESH_DIR = (REPO / "assets" / "robomaster" / "meshes_v4").as_posix()
OUT = pathlib.Path(__file__).resolve().parent


def prefix_element(el: ET.Element, prefix: str) -> None:
    for node in el.iter():
        if "name" in node.attrib:
            node.attrib["name"] = f"{prefix}_{node.attrib['name']}"
        if node.tag in ("body",) and "name" not in node.attrib:
            node.attrib["name"] = f"{prefix}_body"
        if node.tag == "geom" and "name" not in node.attrib:
            node.attrib["name"] = f"{prefix}_geom"


def build_probe_xml() -> pathlib.Path:
    src_root = ET.parse(V4).getroot()
    root = ET.Element("mujoco", {"model": "probe20"})
    comp = copy.deepcopy(src_root.find("compiler"))
    comp.set("meshdir", MESH_DIR)
    root.append(comp)
    root.append(copy.deepcopy(src_root.find("default")))
    asset = copy.deepcopy(src_root.find("asset"))
    root.append(asset)

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", {"name": "sun", "directional": "true", "pos": "0 0 10", "dir": "-0.2 0.2 -1", "diffuse": "0.8 0.85 0.9"})
    ET.SubElement(wb, "geom", {"name": "ground", "type": "plane", "pos": "0 0 0", "size": "30 30 0.1", "rgba": "0.10 0.16 0.24 1", "contype": "0", "conaffinity": "0"})
    base_body = src_root.find("worldbody").find("body")
    assert base_body is not None
    grid_pos = []
    for i in range(20):
        r, c = divmod(i, 5)
        gx, gy = c * 3.2, r * 2.6
        grid_pos.append((gx, gy))
        carrier = ET.SubElement(wb, "body", {"name": f"e{i:02d}_carrier", "pos": f"{gx} {gy} 0"})
        body = copy.deepcopy(base_body)
        prefix_element(body, f"e{i:02d}")
        body.set("name", f"e{i:02d}_base_link")
        carrier.append(body)
        # add camera inside pitch body
        pitch = None
        for el in body.iter("body"):
            if el.attrib.get("name", "").endswith("gimbal_pitch_link"):
                pitch = el
                break
        assert pitch is not None
        th = math.radians(10.0)
        x_axis = np.array([0.0, -1.0, 0.0])
        y_axis = np.array([math.sin(th), 0.0, math.cos(th)])
        z_axis = np.array([-math.cos(th), 0.0, math.sin(th)])
        rot = np.column_stack([x_axis, y_axis, z_axis])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(rot).ravel())
        ET.SubElement(pitch, "camera", {
            "name": f"e{i:02d}_cam", "pos": "0.068 0 0.050",
            "quat": f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}",
            "fovy": "80.7",
        })
        # small visual marker for each env on the ground
        ET.SubElement(wb, "geom", {
            "name": f"e{i:02d}_pad", "type": "box",
            "pos": f"{gx} {gy} 0.005", "size": "0.8 0.8 0.01",
            "rgba": "0.18 0.30 0.44 1", "contype": "0", "conaffinity": "0",
        })

    # actuators for all copies
    act_src = src_root.find("actuator")
    actuator = ET.SubElement(root, "actuator")
    for i in range(20):
        for a in act_src:
            na = copy.deepcopy(a)
            old_joint = na.attrib.get("joint", "")
            na.set("name", f"e{i:02d}_{na.attrib['name']}")
            na.set("joint", f"e{i:02d}_{old_joint}")
            actuator.append(na)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    out = OUT / "probe20.xml"
    tree.write(out, encoding="utf-8", xml_declaration=False)
    return out


def main() -> None:
    t0 = time.time()
    xml = build_probe_xml()
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    print(f"compiled in {time.time()-t0:.2f}s nq={m.nq} nv={m.nv} nbody={m.nbody} ngeom={m.ngeom} ncam={m.ncam} nu={m.nu}")
    # verify names/actuators
    for i in (0, 19):
        yaw_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"e{i:02d}_gimbal_yaw")
        assert yaw_id >= 0
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"e{i:02d}_cam") >= 0
    # set targets (small motion) for 200 steps
    t1 = time.time()
    for k in range(100):
        d.ctrl[:] = 0.0
        mujoco.mj_step(m, d)
    print(f"100 steps in {(time.time()-t1)*1000:.1f}ms, finite={np.isfinite(d.qpos).all()}")
    # camera render speed test at 64x36
    cam_names = [f"e{i:02d}_cam" for i in range(20)]
    cam_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in cam_names]
    t2 = time.time()
    rend = mujoco.Renderer(m, height=36, width=64)
    for rep in range(3):
        for cid in cam_ids:
            rend.update_scene(d, camera=cid)
            img = rend.render()
            assert img.shape == (36, 64, 3)
    rend.close()
    dt = (time.time() - t2) / 3.0
    print(f"20 cameras 64x36: {dt*1000:.1f} ms/frame-set -> {1.0/dt:.1f} Hz; one render {(dt/20)*1000:.2f} ms")
    # public camera render test
    rend = mujoco.Renderer(m, height=900, width=1400)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (6.4, 3.9, 0.0)
    cam.distance = 16.5
    cam.azimuth = 135
    cam.elevation = -42
    rend.update_scene(d, camera=cam)
    img = rend.render()
    rend.close()
    from PIL import Image
    Image.fromarray(img).save(OUT / "probe20_overview.png")
    print("overview saved", OUT / "probe20_overview.png")


if __name__ == "__main__":
    main()