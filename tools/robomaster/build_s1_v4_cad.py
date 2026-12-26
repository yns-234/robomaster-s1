"""Build the v4 CAD-accurate RoboMaster S1 MuJoCo model from the real CATIA
assembly extracted via ysh3d.com's public eDrawings previewer.

Pipeline
--------
1. Read the 116 raw CAD mesh leaves + assembly transforms (extract_ysh3d_cad_meshes.py).
2. Re-express parts in robot-link frames:
     base_link         <- Body + 4 wheel products (4 x 12 mecanum rollers)
     gimbal_yaw_link   <- U arm, origin/rotation axis at U-arm bottom seat-ring centre (0, 0, 35) mm
                          (legacy CATIA mesh frame origin -27.3038 mm is compensated on geoms)
     gimbal_pitch_link <- Gun turret + 2 antennas, origin at pitch pivot
                          (-28.1017, 0, 119.2583) mm, un-posed by the 6.62 deg
                          assembly pitch stored in the CATIA product matrix.
3. Bucket parts by material, weld vertices, decimate with headless Blender
   (collapse, target ~100k tris total, source 516,536 tris) -> binary STL.
4. Generate small emissive accent meshes (4 chassis armor rings -- one centred
   ring per armor face: front/rear/left/right -- + turret side rings) that sit
   on the measured CAD surface; the body/turret/wheels themselves are 100% CATIA geometry.
5. Emit assets/robomaster/robomaster_s1_v4_cad.xml with the v2-compatible
   5-joint / 5-actuator / 3-body interface and 3.30 kg mass split.

Run:
  .venv-sim\\Scripts\\python.exe tools\\robomaster\\build_s1_v4_cad.py
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import tempfile

import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW_ROOT = REPO_ROOT.parent.parent / "exports" / "robomaster_model_cad"
RAW_DIR = RAW_ROOT / "raw_nodes"
META_JSON = RAW_ROOT / "meshes_meta.json"
ASSET_DIR = REPO_ROOT / "assets" / "robomaster"
MESH_DIR = ASSET_DIR / "meshes_v4"
OUT_XML = ASSET_DIR / "robomaster_s1_v4_cad.xml"
BLENDER = pathlib.Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
BLENDER_SCRIPT = REPO_ROOT / "tools" / "robomaster" / "blender_decimate_s1.py"

# Pivots measured from the CATIA product matrices + seat-ring geometry (metres, base frame = CAD frame)
# Real yaw hinge axis = geometric centre of the U-arm bottom seat ring (x=0, y=0, z=35 mm).
# The CATIA placement origin (-27.3038, 0, 35) mm is only the legacy mesh frame origin;
# it stays the frame of uarm.stl so mesh assets need not be regenerated, and the offset
# is compensated on the direct children below.
YAW_ORIGIN = np.array([0.0, 0.0, 0.035])
YAW_MESH_ORIGIN = np.array([-0.027303848266601562, 0.0, 0.035])
YAW_CHILD_OFFSET = YAW_MESH_ORIGIN - YAW_ORIGIN  # (-0.027303848, 0, 0)
PITCH_PIVOT = np.array([-0.028101734161376953, 0.0, 0.11925828552246094])
YAW_TO_PITCH = PITCH_PIVOT - YAW_ORIGIN  # (-0.028101734, 0, 0.084258286)


def load_all():
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    metas = meta["meshes"]
    byid = {m["id"]: m for m in metas}
    tree = {r["id"]: r for r in meta["tree"]}
    raw = {}
    for m in metas:
        raw[m["id"]] = np.load(RAW_DIR / f"{m['id']}.npy").astype(np.float64)
    return metas, byid, tree, raw


def norm_faces(m: dict, arr: np.ndarray, R_norm: np.ndarray) -> np.ndarray:
    """Return (M,3,3) triangles in the link frame of mesh node m."""
    top = m["top"]
    if top.startswith("U arm"):
        q = arr - YAW_MESH_ORIGIN
    elif top.startswith("Gun turret") or top.startswith("Antanea"):
        q = (arr - PITCH_PIVOT) @ R_norm.T
    else:
        q = arr
    return q.reshape(-1, 3, 3)


# ---------------------------------------------------------------------------
# Decimation buckets: name -> (material, target triangles, node ids, face filter)
# ---------------------------------------------------------------------------
BUCKETS = [
    ("base_shell",       "s1_body_dark",    21000, [32], None),
    ("base_trim",        "s1_body_gray",     5200, [7, 12, 17, 22, 27], None),
    ("wheels_rubber",    "s1_wheel_rubber", 19000, "wheel_rubber", None),
    ("wheels_metal",     "s1_wheel_metal",  32000, "wheel_metal", None),
    ("uarm",             "s1_gimbal_gray",   5200, [574, 579, 584], None),
    ("turret_shell",     "s1_gimbal_gray",   7200, [590, 595, 610], "turret_shell_630"),
    ("turret_barrel",    "s1_barrel",        1700, [], "turret_barrel_630"),
    ("turret_dark",      "s1_gimbal_dark",   5600, [620, 625], None),
    ("camera_bezel",     "s1_camera_bezel",  9999, [605], None),
    ("camera_lens",      "s1_lens",          9999, [600], None),
    ("muzzle",           "s1_muzzle",        9999, [615], None),
    ("antenna",          "s1_antenna",       2700, [636, 642], None),
]


def collect_bucket_faces(name, node_ids, filter_kind, metas, byid, raw, R_norm):
    """Return list of triangle arrays (M,3,3) in link frame."""
    chunks = []
    if filter_kind == "turret_shell_630":
        tri = norm_faces(byid[630], raw[630], R_norm)
        cen = tri.mean(axis=1)
        barrel = (cen[:, 0] > 0.064) & (np.abs(cen[:, 2]) < 0.033) & (np.abs(cen[:, 1]) < 0.028)
        chunks.append(tri[~barrel])
        for nid in node_ids:
            chunks.append(norm_faces(byid[nid], raw[nid], R_norm))
        return chunks
    if filter_kind == "turret_barrel_630":
        tri = norm_faces(byid[630], raw[630], R_norm)
        cen = tri.mean(axis=1)
        barrel = (cen[:, 0] > 0.064) & (np.abs(cen[:, 2]) < 0.033) & (np.abs(cen[:, 1]) < 0.028)
        return [tri[barrel]]
    if isinstance(node_ids, str):
        # wheel meshes: 8460-vertex leaves = rubber outer, 16752-vertex = hub/metal core
        want_n = 8460 if node_ids == "wheel_rubber" else 16752
        for m in metas:
            if m["top"].startswith("Product") and m["n"] == want_n:
                chunks.append(norm_faces(m, raw[m["id"]], R_norm))
        return chunks
    for nid in node_ids:
        chunks.append(norm_faces(byid[nid], raw[nid], R_norm))
    return chunks


def weld_and_write_obj(chunks: list[np.ndarray], path: pathlib.Path) -> tuple[int, int]:
    tri = np.concatenate(chunks, axis=0).astype(np.float64)
    flat = tri.reshape(-1, 3)
    key = np.round(flat * 1e6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    # preserve first-seen order for stable output
    order = np.argsort(first)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    first_sorted = first[order]
    verts = flat[first_sorted]
    inv = remap[inv]
    faces = inv.reshape(-1, 3)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[ok]
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("# S1 v4 CAD bucket (source: ysh3d.com project 542976 eDrawings assembly)\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in faces + 1:
            f.write(f"f {t[0]} {t[1]} {t[2]}\n")
    return len(verts), len(faces)


# ---------------------------------------------------------------------------
# Accent geometry (armor rings, plates, turret rings) generated as closed meshes
# ---------------------------------------------------------------------------
def rounded_rect_loop(hw: float, hh: float, r: float, seg: int = 8) -> np.ndarray:
    hw = max(hw, 1e-5); hh = max(hh, 1e-5); r = float(min(max(r, 1e-5), hw, hh))
    corners = [(hw - r, hh - r, 0.0), (-(hw - r), hh - r, math.pi / 2),
               (-(hw - r), -(hh - r), math.pi), (hw - r, -(hh - r), 1.5 * math.pi)]
    pts = []
    for cx, cy, a0 in corners:
        for k in range(seg + 1):
            a = a0 + (math.pi / 2) * k / seg
            pts.append([cx + r * math.cos(a), cy + r * math.sin(a)])
    return np.array(pts)


def ring_mesh(outer: np.ndarray, inner: np.ndarray, thickness: float) -> trimesh.Trimesh:
    """Closed extruded ribbon between two CCW loops with equal point counts."""
    n = len(outer); zf = thickness / 2; zb = -thickness / 2
    verts = []
    for z in (zf, zb):
        for loop in (outer, inner):
            verts.extend([[p[0], p[1], z] for p in loop])
    # index layout: F_out [0..n), F_in [n..2n), B_out [2n..3n), B_in [3n..4n)
    Fo, Fi, Bo, Bi = 0, n, 2 * n, 3 * n
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[Fo + i, Fo + j, Fi + j], [Fo + i, Fi + j, Fi + i]]        # front +Z
        faces += [[Bo + i, Bi + j, Bo + j], [Bo + i, Bi + i, Bi + j]]        # back -Z
        faces += [[Fo + i, Bo + j, Fo + j], [Fo + i, Bo + i, Bo + j]]        # outer wall
        faces += [[Fi + i, Fi + j, Bi + j], [Fi + i, Bi + j, Bi + i]]        # inner wall
    tm = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    trimesh.repair.fix_normals(tm)
    return tm


def disc_mesh(poly: np.ndarray, thickness: float) -> trimesh.Trimesh:
    """Closed extruded convex polygon (fan triangulated)."""
    n = len(poly); zf = thickness / 2; zb = -thickness / 2
    cx, cy = poly.mean(axis=0)
    verts = [[cx, cy, zf], [cx, cy, zb]] + [[p[0], p[1], zf] for p in poly] + [[p[0], p[1], zb] for p in poly]
    F0, B0 = 0, 1; Fp = 2; Bp = 2 + n
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[F0, Fp + i, Fp + j], [B0, Bp + j, Bp + i]]
        faces += [[Fp + i, Bp + i, Bp + j], [Fp + i, Bp + j, Fp + j]]
    tm = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    trimesh.repair.fix_normals(tm)
    return tm


def make_accents(out_dir: pathlib.Path):
    """Create armor ring/plate and turret ring OBJ meshes (centred at origin, +Z normal)."""
    a, b, r, w, t = 0.032, 0.019, 0.010, 0.0045, 0.0020
    outer = rounded_rect_loop(a, b, r)
    inner = rounded_rect_loop(a - w, b - w, max(r - w, 0.002))
    ring = ring_mesh(outer, inner, t)
    ring.export(out_dir / "armor_ring.obj")
    plate = disc_mesh(rounded_rect_loop(a - w * 0.85, b - w * 0.85, max(r - w, 0.002)), 0.0012)
    plate.export(out_dir / "armor_plate.obj")
    # circular gimbal side ring (annulus): surrounds the U-arm outer pivot cap
    # (measured on U-arm outer face |y|=0.088: centre x=0.005, z=0.095, r=0.0232)
    R_out, R_in, seg, tt = 0.0290, 0.0242, 72, 0.0022
    ang = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    o = np.column_stack([R_out * np.cos(ang), R_out * np.sin(ang)])
    i = np.column_stack([R_in * np.cos(ang), R_in * np.sin(ang)])
    tring = ring_mesh(o, i, tt)
    tring.export(out_dir / "turret_ring.obj")
    return {"armor_ring": ring, "armor_plate": plate, "turret_ring": tring}


def mat_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).ravel())
    return tuple(float(x) for x in q)


def qstr(q) -> str:
    return f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"


def surface_values(body_tri: np.ndarray) -> dict:
    """Measure outer skin coordinates of the CAD body at the 6 armor locations."""
    pts = body_tri.reshape(-1, 3)
    def front(y0):
        s = pts[(np.abs(pts[:, 1] - y0) < 0.036) & (np.abs(pts[:, 2] + 0.002) < 0.026)]
        return float(np.percentile(s[:, 0], 99.0))
    def rear(y0):
        s = pts[(np.abs(pts[:, 1] - y0) < 0.036) & (np.abs(pts[:, 2] + 0.002) < 0.026)]
        return float(np.percentile(s[:, 0], 1.0))
    def side(x0):
        s = pts[(np.abs(pts[:, 0] - x0) < 0.044) & (np.abs(pts[:, 2] + 0.002) < 0.026)]
        return float(np.percentile(np.abs(s[:, 1]), 99.0))
    return {"front": front(0.070), "rear": rear(0.070), "side": side(0.0)}


def main():
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    metas, byid, tree, raw = load_all()
    pitch_net = np.array(tree[586]["net"], dtype=np.float64).reshape(4, 4, order="F")
    R_orig = pitch_net[:3, :3]
    R_norm = R_orig.T

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="s1_v4_bucket_"))
    manifest = []
    bucket_stats = {}
    body_tri = None
    for name, material, target_tris, node_ids, filter_kind in BUCKETS:
        old = collect_bucket_faces
        if name == "base_shell":
            chunks = [norm_faces(byid[32], raw[32], R_norm)]
            body_tri = np.concatenate(chunks, axis=0)
            norm = lambda: None
        elif filter_kind == "turret_shell_630" or filter_kind == "turret_barrel_630":
            chunks = collect_bucket_faces(name, node_ids, filter_kind, metas, byid, raw, R_norm)
        else:
            chunks = collect_bucket_faces(name, node_ids, filter_kind, metas, byid, raw, R_norm)
        src_obj = tmp_dir / f"{name}.obj"
        nverts, ntris = weld_and_write_obj(chunks, src_obj)
        ratio = min(1.0, target_tris / max(ntris, 1))
        manifest.append({"name": name, "src": str(src_obj), "dst": str(MESH_DIR / f"{name}.stl"),
                         "ratio": ratio, "material": material})
        bucket_stats[name] = {"source_vertices": nverts, "source_tris": ntris,
                              "target_tris": min(target_tris, ntris), "ratio": ratio,
                              "material": material}
        print(f"[build] bucket {name:14s} raw_tris={ntris:7d} target={min(target_tris, ntris):6d} ratio={ratio:.3f}", flush=True)

    # Accent meshes
    make_accents(MESH_DIR)
    surf = surface_values(body_tri)
    print("[build] CAD armor surfaces:", {k: round(v, 4) for k, v in surf.items()}, flush=True)

    # Run Blender decimation
    manifest_path = tmp_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"[build] running Blender decimation for {len(manifest)} buckets ...", flush=True)
    r = subprocess.run([str(BLENDER), "--background", "--factory-startup", "--python", str(BLENDER_SCRIPT), "--", str(manifest_path)],
                       capture_output=True, text=True, encoding="utf-8", errors="ignore")
    for line in (r.stdout or "").splitlines():
        if line.startswith("[blender]") or "Error" in line or "Traceback" in line:
            print(line, flush=True)
    if r.returncode != 0:
        print(r.stdout[-4000:]); print(r.stderr[-4000:]); raise RuntimeError("Blender decimation failed")

    # Verify exported bounds for each bucket (source vs decimated)
    tmp_objs = {it["name"]: it["src"] for it in manifest}
    for it in manifest:
        src = trimesh.load(tmp_objs[it["name"]], process=False, force="mesh")
        dst = trimesh.load(it["dst"], process=False, force="mesh")
        bs, bd = src.bounds, dst.bounds
        err = float(np.max(np.abs(bs - bd)))
        ntr = len(dst.faces)
        bucket_stats[it["name"]]["out_tris"] = int(ntr)
        bucket_stats[it["name"]]["bbox_err_mm"] = round(err * 1000, 3)
        print(f"[build] verify {it['name']:14s} out_tris={ntr:6d} bbox_err={err*1000:.2f} mm", flush=True)

    # -----------------------------------------------------------------------
    # Compose XML
    # -----------------------------------------------------------------------
    base_min_z = min(float(raw[m["id"]][:, 2].min()) for m in metas
                     if m["top"].startswith("Body") or m["top"].startswith("Product"))
    base_z = -base_min_z
    print(f"[build] base_link pos z = {base_z:.6f}")

    # Materials (PBR-ish; emission on cyan markings)
    materials = {
        "s1_body_dark":     dict(rgba="0.045 0.050 0.060 1", metallic="0.35", roughness="0.52"),
        "s1_body_gray":     dict(rgba="0.115 0.125 0.145 1", metallic="0.30", roughness="0.50"),
        "s1_wheel_rubber":  dict(rgba="0.060 0.062 0.068 1", metallic="0.0",  roughness="0.88"),
        "s1_wheel_metal":   dict(rgba="0.205 0.215 0.235 1", metallic="0.55", roughness="0.48"),
        "s1_gimbal_gray":   dict(rgba="0.300 0.315 0.340 1", metallic="0.35", roughness="0.44"),
        "s1_gimbal_dark":   dict(rgba="0.085 0.092 0.108 1", metallic="0.40", roughness="0.48"),
        "s1_barrel":        dict(rgba="0.075 0.082 0.095 1", metallic="0.55", roughness="0.40"),
        "s1_camera_bezel":  dict(rgba="0.165 0.175 0.190 1", metallic="0.40", roughness="0.40"),
        "s1_lens":          dict(rgba="0.008 0.012 0.020 1", metallic="0.10", roughness="0.06"),
        "s1_muzzle":        dict(rgba="0.980 0.400 0.035 1", metallic="0.10", roughness="0.38", emission="0.45"),
        "s1_antenna":       dict(rgba="0.060 0.065 0.075 1", metallic="0.15", roughness="0.62"),
        "s1_cyan":          dict(rgba="0.030 0.780 1.000 1", metallic="0.0",  roughness="0.25", emission="0.95"),
        "s1_armor_glass":   dict(rgba="0.030 0.085 0.125 1", metallic="0.25", roughness="0.22"),
    }
    mat_xml = "\n".join(
        "    <material " + f'name="{n}" ' + " ".join(f'{k}="{v}"' for k, v in d.items()) + "/>"
        for n, d in materials.items()
    )
    mesh_names = [n for n, *_ in BUCKETS]
    mesh_xml = "\n".join(f'    <mesh name="{n}" file="{n}.stl"/>' for n in mesh_names)
    mesh_xml += '\n    <mesh name="armor_ring" file="armor_ring.obj"/>'
    mesh_xml += '\n    <mesh name="armor_plate" file="armor_plate.obj"/>'
    mesh_xml += '\n    <mesh name="gimbal_ring" file="turret_ring.obj"/>'

    # Orientation matrices for armor panels: local X=width, local Y=height, local Z=outward normal.
    def R_cols(x, y, z):
        M = np.column_stack([x, y, z]).astype(np.float64)
        assert abs(np.linalg.det(M) - 1.0) < 1e-6
        return M
    q_front = mat_to_quat(R_cols([0, 1, 0], [0, 0, 1], [1, 0, 0]))
    q_rear = mat_to_quat(R_cols([0, -1, 0], [0, 0, 1], [-1, 0, 0]))
    q_left = mat_to_quat(R_cols([-1, 0, 0], [0, 0, 1], [0, 1, 0]))
    q_right = mat_to_quat(R_cols([1, 0, 0], [0, 0, 1], [0, -1, 0]))

    def armor_geoms(prefix: str) -> str:
        out = []
        z = -0.002
        # 1 front armor panel: ONE cyan LED ring centred on the CAD armor plate (y = 0, z = -0.002)
        x = surf["front"] + 0.0006
        out.append(f'      <geom name="{prefix}_armor_front_glass" type="mesh" mesh="armor_plate" material="s1_armor_glass" pos="{x:.5f} 0.00000 {z:.5f}" quat="{qstr(q_front)}" mass="0"/>')
        out.append(f'      <geom name="{prefix}_armor_front_led" type="mesh" mesh="armor_ring" material="s1_cyan" pos="{x + 0.0011:.5f} 0.00000 {z:.5f}" quat="{qstr(q_front)}" mass="0"/>')
        # 1 rear armor panel: ONE cyan LED ring centred on the CAD armor plate (y = 0, z = -0.002)
        x = surf["rear"] - 0.0006
        out.append(f'      <geom name="{prefix}_armor_rear_glass" type="mesh" mesh="armor_plate" material="s1_armor_glass" pos="{x:.5f} 0.00000 {z:.5f}" quat="{qstr(q_rear)}" mass="0"/>')
        out.append(f'      <geom name="{prefix}_armor_rear_led" type="mesh" mesh="armor_ring" material="s1_cyan" pos="{x - 0.0011:.5f} 0.00000 {z:.5f}" quat="{qstr(q_rear)}" mass="0"/>')
        # 2 side panels (1 per side, already one ring centred at x = 0)
        for side, ysign, q in (("l", 1, q_left), ("r", -1, q_right)):
            y = ysign * (surf["side"] + 0.0006)
            x = 0.0
            z = -0.002
            out.append(f'      <geom name="{prefix}_armor_side_{side}_glass" type="mesh" mesh="armor_plate" material="s1_armor_glass" pos="{x:.5f} {y:.5f} {z:.5f}" quat="{qstr(q)}" mass="0"/>')
            out.append(f'      <geom name="{prefix}_armor_side_{side}_led" type="mesh" mesh="armor_ring" material="s1_cyan" pos="{x:.5f} {y + ysign * 0.0011:.5f} {z:.5f}" quat="{qstr(q)}" mass="0"/>')
        return "\n".join(out)

    # Gimbal side cyan rings: measured on the U-arm outer face (|y|=0.088), the CAD
    # pivot cap is a circle centred (x=0.005, z=0.095) with radius 0.0232 (yaw frame).
    upts = np.concatenate([norm_faces(byid[i], raw[i], R_norm) for i in (574, 579, 584)], axis=0).reshape(-1, 3)
    cap_y = float(np.max(np.abs(upts[:, 1])))
    side_pts = upts[(np.abs(np.abs(upts[:, 1]) - cap_y) < 0.0015) & (upts[:, 2] > 0.03) & (upts[:, 2] < 0.14)]
    A = np.column_stack([2 * side_pts[:, 0], 2 * side_pts[:, 2], np.ones(len(side_pts))])
    bvec = side_pts[:, 0] ** 2 + side_pts[:, 2] ** 2
    sol = np.linalg.lstsq(A, bvec, rcond=None)[0]
    cap_cx, cap_cz = float(sol[0]), float(sol[1])
    cap_r = float(np.percentile(np.sqrt((side_pts[:, 0] - cap_cx) ** 2 + (side_pts[:, 1] * 0 + side_pts[:, 2] - cap_cz) ** 2), 98))
    print(f"[build] U-arm pivot cap y={cap_y:.4f} centre=({cap_cx:.4f},{cap_cz:.4f}) r={cap_r:.4f}")
    q_left_y = mat_to_quat(R_cols([-1, 0, 0], [0, 0, 1], [0, 1, 0]))   # +Y normal, X->-X, Y->Z
    q_right_y = mat_to_quat(R_cols([1, 0, 0], [0, 0, 1], [0, -1, 0]))   # -Y normal
    uarm_ring_xml = (
        f'        <geom name="uarm_ring_l" type="mesh" mesh="gimbal_ring" material="s1_cyan" '
        f'pos="{cap_cx + YAW_CHILD_OFFSET[0]:.5f} {cap_y + 0.0012:.5f} {cap_cz + YAW_CHILD_OFFSET[2]:.5f}" quat="{qstr(q_left_y)}" mass="0"/>\n'
        f'        <geom name="uarm_ring_r" type="mesh" mesh="gimbal_ring" material="s1_cyan" '
        f'pos="{cap_cx + YAW_CHILD_OFFSET[0]:.5f} {-cap_y - 0.0012:.5f} {cap_cz + YAW_CHILD_OFFSET[2]:.5f}" quat="{qstr(q_right_y)}" mass="0"/>'
    )

    # Camera lens anchor in pitch-link frame (measured from CAD nodes 600/605)
    lens_tri = norm_faces(byid[605], raw[605], R_norm)
    lens_pts = lens_tri.reshape(-1, 3)
    lens_center = 0.5 * (lens_pts.min(0) + lens_pts.max(0))
    lens_x = float(lens_pts.max(axis=0)[0])
    print("[build] CAD lens center local:", np.round(lens_center, 5), "front x", round(lens_x, 5))

    # Inertials (mass distribution kept from previous 3.30 kg split; estimates from part bounds)
    xml = f'''<mujoco model="robomaster_s1_v4_cad">
  <!--
    RoboMaster S1 v4 — CAD-accurate shell built from the public CATIA assembly on
    ysh3d.com project 542976 (DJI RoboMaster S1.CATProduct, 22.17 MB) via its
    embedded eDrawings Web Viewer.  Source geometry: 116 mesh bodies, 516,536 tris;
    decimated in Blender to ~{sum(v.get("out_tris", 0) for v in bucket_stats.values())} tris across 12 STL buckets.

    Link kinematics / interface: identical to v2 & v3
      base_x, base_y (world slides), base_yaw (world yaw hinge +Z),
      gimbal_yaw (U-arm, +Z), gimbal_pitch (turret + antennas, +Y).
      Five actuators: act_bx, act_by, act_byaw, act_gyaw, act_gpitch.
    CAD pivots measured from product matrices (m):
      yaw pivot   = (0.000000, 0, 0.035)  [U-arm bottom seat-ring centre; fixed]
      yaw mesh frame origin = (-0.027304, 0, 0.035)  [legacy CATIA placement origin,
        compensated on uarm/ring geoms + pitch child so zero-pose geometry is unchanged]
      pitch pivot = (-0.028102, 0, 0.119258), un-posed by 6.62 deg assembly pitch.
    Camera lens bezel centre (pitch-link frame): ({lens_center[0]:.5f}, {lens_center[1]:.5f}, {lens_center[2]:.5f}), lens front x = {lens_x:.5f}.
    constants.py CAMERA_POS_IN_HEAD = (0.068, 0.0, 0.050): 1 mm ahead of the lens front and
    1 mm above the bezel top (z=0.049) so the CAD barrel stays at the bottom of the 10 deg FOV.
    Total mass 3.30 kg (base 2.72 + yaw 0.33 + pitch 0.25); inertials are box/bounds estimates.
  -->
  <compiler angle="radian" autolimits="true" meshdir="meshes_v4"/>

  <default>
    <geom contype="0" conaffinity="0" condim="1"/>
    <joint damping="1.0" armature="0.01"/>
  </default>

  <asset>
{mat_xml}
{mesh_xml}
  </asset>

  <worldbody>
    <body name="base_link" pos="0 0 {base_z:.6f}">
      <joint name="base_x" type="slide" axis="1 0 0" limited="false" damping="2.0"/>
      <joint name="base_y" type="slide" axis="0 1 0" limited="false" damping="2.0"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1" limited="false" damping="0.8"/>
      <inertial pos="0.000 0.000 -0.005" mass="2.72" diaginertia="0.0150 0.0290 0.0376" quat="1 0 0 0"/>
      <geom name="base_shell" type="mesh" mesh="base_shell" material="s1_body_dark" mass="0"/>
      <geom name="base_trim" type="mesh" mesh="base_trim" material="s1_body_gray" mass="0"/>
      <geom name="wheels_rubber" type="mesh" mesh="wheels_rubber" material="s1_wheel_rubber" mass="0"/>
      <geom name="wheels_metal" type="mesh" mesh="wheels_metal" material="s1_wheel_metal" mass="0"/>
{armor_geoms("base")}

      <body name="gimbal_yaw_link" pos="{YAW_ORIGIN[0]:.9f} 0 {YAW_ORIGIN[2]:.9f}">
        <joint name="gimbal_yaw" type="hinge" axis="0 0 1" limited="true"
               range="-4.712389 4.712389" damping="0.5"/>
        <inertial pos="{0.001 + YAW_CHILD_OFFSET[0]:.9f} 0.000 {0.060 + YAW_CHILD_OFFSET[2]:.9f}" mass="0.33" diaginertia="0.0010 0.0012 0.0005" quat="1 0 0 0"/>
        <geom name="uarm" type="mesh" mesh="uarm" material="s1_gimbal_gray" pos="{YAW_CHILD_OFFSET[0]:.9f} 0 {YAW_CHILD_OFFSET[2]:.9f}" mass="0"/>
{uarm_ring_xml}

        <body name="gimbal_pitch_link" pos="{YAW_TO_PITCH[0]:.9f} 0 {YAW_TO_PITCH[2]:.9f}">
          <joint name="gimbal_pitch" type="hinge" axis="0 1 0" limited="true"
                 range="-0.418879 0.715585" damping="0.4"/>
          <inertial pos="0.015 0.000 0.012" mass="0.25" diaginertia="0.0007 0.0016 0.0012" quat="1 0 0 0"/>
          <geom name="turret_shell" type="mesh" mesh="turret_shell" material="s1_gimbal_gray" mass="0"/>
          <geom name="turret_barrel" type="mesh" mesh="turret_barrel" material="s1_barrel" mass="0"/>
          <geom name="turret_dark" type="mesh" mesh="turret_dark" material="s1_gimbal_dark" mass="0"/>
          <geom name="camera_bezel" type="mesh" mesh="camera_bezel" material="s1_camera_bezel" mass="0"/>
          <geom name="camera_lens" type="mesh" mesh="camera_lens" material="s1_lens" mass="0"/>
          <geom name="muzzle" type="mesh" mesh="muzzle" material="s1_muzzle" mass="0"/>
          <geom name="antenna" type="mesh" mesh="antenna" material="s1_antenna" mass="0"/>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <velocity name="act_bx" joint="base_x" kv="40.0" ctrlrange="-0.36 0.5" forcerange="-30 30"/>
    <velocity name="act_by" joint="base_y" kv="40.0" ctrlrange="-0.40 0.40" forcerange="-30 30"/>
    <velocity name="act_byaw" joint="base_yaw" kv="15.0" ctrlrange="-1.5 1.5" forcerange="-10 10"/>
    <position name="act_gyaw" joint="gimbal_yaw" kp="8.0" ctrlrange="-4.363323 4.363323" forcerange="-5 5"/>
    <position name="act_gpitch" joint="gimbal_pitch" kp="8.0" ctrlrange="-0.349066 0.610865" forcerange="-5 5"/>
  </actuator>
</mujoco>
'''
    OUT_XML.write_text(xml, encoding="utf-8")
    manifest_out = {
        "source": {
            "site": "https://ysh3d.com/project/542976",
            "viewer": "https://oss.ysh3d.com:8443/apifiles/2024-01/20/k2rlmljotnvk8xw4/index.html",
            "title": "DJI机甲大师Robomaster S1_CATIA",
            "mesh_bodies": len(metas),
            "source_tris": int(sum(m["n"] for m in metas) // 3),
        },
        "frames": {
            "yaw_origin": YAW_ORIGIN.tolist(),
            "yaw_mesh_origin": YAW_MESH_ORIGIN.tolist(),
            "yaw_child_offset": YAW_CHILD_OFFSET.tolist(),
            "pitch_pivot": PITCH_PIVOT.tolist(),
            "yaw_to_pitch": YAW_TO_PITCH.tolist(),
            "unpose_pitch_deg": float(math.degrees(math.atan2(R_orig[2, 0], R_orig[0, 0]))),
            "base_link_z": base_z,
            "camera_lens_center": lens_center.tolist(),
            "camera_lens_front_x": lens_x,
            "camera_pos_in_head": [0.068, 0.0, 0.050],
            "armor_surface": surf,
            "uarm_cap": {"y": cap_y, "cx": cap_cx, "cz": cap_cz, "r": cap_r},
        },
        "buckets": bucket_stats,
        "total_out_tris": int(sum(v.get("out_tris", 0) for v in bucket_stats.values())),
    }
    (RAW_ROOT / "v4_build_manifest.json").write_text(json.dumps(manifest_out, indent=1), encoding="utf-8")
    print("[build] wrote", OUT_XML)
    print("[build] total decimated tris:", manifest_out["total_out_tris"])
    print("[build] camera_pos_in_head =", manifest_out["frames"]["camera_pos_in_head"])


if __name__ == "__main__":
    main()