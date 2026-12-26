#!/usr/bin/env python3
"""Switch the S1 model used by the project from v5 to the v6 yaw-fix variant.

DRY RUN BY DEFAULT -- nothing is written unless --apply is given.  On --apply
every touched file is first copied to a timestamped .bak next to itself, and
only the literal file name `robomaster_s1_v5_phys.xml` is replaced.

Do NOT run this while another team is evaluating with v5; run it only after the
field-rebuild team has finished with phys_scenes_v2.py.

Usage:
  python switch_s1_xml.py                 # dry run, prints what would change
  python switch_s1_xml.py --apply         # back up + rewrite
  python switch_s1_xml.py --revert --apply  # restore the .bak copies made by a previous --apply
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import time

REPO = pathlib.Path(r"D:\robomaster project\jumper-main\jumper-main")
OLD = "robomaster_s1_v5_phys.xml"
NEW = "robomaster_s1_v6_yawfix.xml"

TARGETS = [
    REPO / "tasks" / "robomaster" / "common" / "assets.py",
    REPO / "tools" / "robomaster" / "world_track_phys" / "phys_scenes_v2.py",
    REPO / "tools" / "robomaster" / "world_track_phys" / "phys_rl_env.py",
    REPO / "tools" / "robomaster" / "world_track_phys" / "verify_phys_scenes.py",
    REPO / "tools" / "robomaster" / "verify_s1_v5_phys.py",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    if not (REPO / "assets" / "robomaster" / NEW).exists():
        print(f"[switch] ERROR: {NEW} not found; nothing to do")
        return 2

    changed = 0
    for path in TARGETS:
        if not path.exists():
            print(f"[switch] SKIP (missing): {path}")
            continue
        if args.revert:
            baks = sorted(path.parent.glob(path.name + ".*.bak"))
            if not baks:
                print(f"[switch] no backup for {path}")
                continue
            bak = baks[-1]
            print(f"[switch] {'RESTORE' if args.apply else 'would restore'} {bak} -> {path}")
            if args.apply:
                shutil.copy2(bak, path)
                changed += 1
            continue
        txt = path.read_text(encoding="utf-8")
        if OLD not in txt:
            print(f"[switch] SKIP (no reference): {path}")
            continue
        n = txt.count(OLD)
        print(f"[switch] {'PATCH' if args.apply else 'would patch'} {path} ({n} occurrence(s))")
        if args.apply:
            bak = path.with_name(f"{path.name}.{time.strftime('%Y%m%d_%H%M%S')}.bak")
            shutil.copy2(path, bak)
            path.write_text(txt.replace(OLD, NEW), encoding="utf-8")
            print(f"[switch]   backup -> {bak}")
            changed += 1

    print(f"[switch] done; files {'changed' if args.apply else 'that would change'}: {changed}")
    if not args.apply:
        print("[switch] this was a DRY RUN; re-run with --apply to write")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
