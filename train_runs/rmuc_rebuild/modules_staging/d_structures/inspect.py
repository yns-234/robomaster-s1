# -*- coding: utf-8 -*-
import json, io, sys
p = r"D:\robomaster project\train_runs\rmuc_rebuild\modules_staging\d_structures\selfcheck_d_structures.json"
d = json.load(io.open(p, encoding="utf-8"))
c = d["checks"]
for k in ("C3_support", "C5_no_overlap", "C6_narrow_gap"):
    ch = c[k]
    print("==", k, "pass=", ch["pass"])
    if k == "C3_support":
        for f in ch["floating"]:
            print("  FLOAT", f)
    if k == "C5_no_overlap":
        for o in ch["overlaps"]:
            print("  OVERLAP", o)
        for o in ch.get("declared_surface_mounts", []):
            print("  DECLARED", o)
    if k == "C6_narrow_gap":
        for f in ch["fail_pairs"]:
            print("  FAIL", f["a"], f["b"], f["gap_m"])
        print("  warn count:", len(ch["warn_pairs"]))
        for w in ch["warn_pairs"]:
            print("  WARN", w["a"], w["b"], w["gap_m"])
print("verdict", d["verdict"], "n_new", d["n_new_geoms"])
