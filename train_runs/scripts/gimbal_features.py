r"""Collect silhouette features per shape across angles/distances; tune classify_shape."""
from __future__ import annotations
import sys, math
from pathlib import Path
import numpy as np
REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT = REPO / "tools" / "robomaster" / "world_track_phys"
sys.path.insert(0, str(WT)); sys.path.insert(0, str(REPO))
from gimbal_model import GimbalTrackEnv
from gimbal_vision import ShapeDetector
from gimbal_control import expert_action

def collect(n_per_shape=70):
    env = GimbalTrackEnv(seed=3, render=True, dr=True)
    det = ShapeDetector()
    rows = {s: [] for s in ("sphere", "box", "cylinder")}
    for shape in rows:
        got = 0
        sd = 0
        while got < n_per_shape:
            sd += 1
            env.reset(seed=1000 + sd, shape=shape, traj="orbit", speed=1.0)
            det.set_hint(env.hint_rgb)
            # advance to a random time so the spin/angle varies
            nadv = int(np.random.default_rng(sd).integers(0, 120))
            for _ in range(nadv):
                env.step(expert_action(env))
            rgb = env.render()
            d = det.detect(rgb)
            gu, gv, vis = env.gt_pixel()
            if d.found and vis and math.hypot(d.cx-gu, d.cy-gv) < 10:
                rows[shape].append((d.circularity, d.aspect, d.solidity, d.extent))
                got += 1
    env.close()
    return rows

def stats(rows):
    for s, r in rows.items():
        a = np.array(r)
        print(f"\n{s} (n={len(a)}):")
        for i, name in enumerate(("circ", "aspect", "solid", "extent")):
            print(f"  {name:7s} min={a[:,i].min():.2f} p25={np.percentile(a[:,i],25):.2f} "
                  f"med={np.median(a[:,i]):.2f} p75={np.percentile(a[:,i],75):.2f} max={a[:,i].max():.2f}")

def rule(circ, asp, sol, ext):
    # candidate tuned rule
    if circ >= 0.86 and asp <= 1.25:
        return "sphere"
    if asp >= 1.55:
        return "cylinder"
    if ext >= 0.62 and sol >= 0.90 and circ < 0.86:
        return "box"
    if circ >= 0.80:
        return "sphere"
    return "cylinder" if asp >= 1.3 else "box"

def accuracy(rows):
    classes = ("sphere", "box", "cylinder")
    conf = {a: {b: 0 for b in classes} for a in classes}
    for s, r in rows.items():
        for (circ, asp, sol, ext) in r:
            conf[s][rule(circ, asp, sol, ext)] += 1
    tot = sum(len(r) for r in rows.values())
    correct = sum(conf[c][c] for c in classes)
    print(f"\noverall accuracy = {correct}/{tot} = {correct/tot:.3f}")
    print("confusion (row=true, col=pred):")
    print("          " + " ".join(f"{c:>9s}" for c in classes))
    for a in classes:
        print(f"  {a:8s} " + " ".join(f"{conf[a][b]:9d}" for b in classes))

if __name__ == "__main__":
    rows = collect()
    stats(rows)
    accuracy(rows)