#!/usr/bin/env python3
"""Probe trimesh capabilities + watertightness of the CAD meshes (read-only)."""
from __future__ import annotations

import pathlib

import trimesh

MESH_DIR = pathlib.Path(r"D:\robomaster project\jumper-main\jumper-main\assets\robomaster\meshes_v4")

for name in ["base_shell.stl", "base_trim.stl", "uarm.stl", "turret_shell.stl", "turret_dark.stl",
             "turret_barrel.stl", "antenna.stl", "camera_bezel.stl", "muzzle.stl",
             "turret_ring.obj", "armor_plate.obj", "armor_ring.obj"]:
    p = MESH_DIR / name
    m = trimesh.load(p, force="mesh")
    print(f"{name:22s} verts={len(m.vertices):6d} faces={len(m.faces):6d} "
          f"watertight={m.is_watertight} volume={m.volume:.6f} bounds={m.bounds.round(4).tolist()}")

print("has proximity:", hasattr(trimesh.proximity, "closest_point"))
try:
    import rtree  # noqa: F401
    print("rtree: True")
except Exception as e:
    print("rtree: False", e)
