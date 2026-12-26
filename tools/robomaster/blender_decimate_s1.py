"""Headless Blender helper: decimate triangle buckets and export binary STL.

Invoked by ``build_s1_v4_cad.py``:
  blender --background --factory-startup --python blender_decimate_s1.py -- manifest.json

manifest.json = [{"src": "...obj", "dst": "...stl", "ratio": 0.4, "target_tris": 20000}, ...]
Coordinates are kept identical (Z-up, metres): OBJ import/STL export axes are both Y-forward / Z-up.
"""
from __future__ import annotations

import json
import sys

import bpy


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def process(item: dict) -> None:
    reset_scene()
    bpy.ops.wm.obj_import(
        filepath=item["src"],
        forward_axis="Y",
        up_axis="Z",
        use_split_objects=False,
        use_split_groups=False,
        validate_meshes=True,
    )
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not objs:
        raise RuntimeError(f"no mesh imported from {item['src']}")
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active

    ratio = float(item.get("ratio", 1.0))
    src_tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    if ratio < 0.999:
        mod = obj.modifiers.new(name="decimate_cad", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.005, min(1.0, ratio))
        mod.use_collapse_triangulate = True
        mod.use_symmetry = False
        bpy.ops.object.modifier_apply(modifier=mod.name)
    # Triangulate any residual quads/ngons
    if any(len(p.vertices) != 3 for p in obj.data.polygons):
        tm = obj.modifiers.new(name="tri", type="TRIANGULATE")
        bpy.ops.object.modifier_apply(modifier=tm.name)

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.stl_export(
        filepath=item["dst"],
        export_selected_objects=True,
        ascii_format=False,
        forward_axis="Y",
        up_axis="Z",
        global_scale=1.0,
        apply_modifiers=True,
    )
    out_tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    print(f"[blender] {item['name']}: {src_tris} -> {out_tris} tris (ratio={ratio:.3f}) -> {item['dst']}", flush=True)


def main() -> None:
    argv = sys.argv
    manifest_path = argv[argv.index("--") + 1]
    manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
    for i, item in enumerate(manifest):
        print(f"[blender] ({i+1}/{len(manifest)}) {item['name']}", flush=True)
        process(item)


if __name__ == "__main__":
    main()