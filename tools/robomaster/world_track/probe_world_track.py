"""Probe: compile the 20-lane world, open the real passive viewer, render onboard cameras offscreen.

Usage: .venv-sim\\Scripts\\python.exe tools\\robomaster\\world_track\\probe_world_track.py --out <dir>
"""
from __future__ import annotations

import argparse
import math
import pathlib
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

from wt_common import CAM_FOVY_DEG, REPO_ROOT, StadiumTrack, sample_object  # noqa: E402
from wt_model import LaneSpec, build_world_xml, grid_slots  # noqa: E402
from wt_scenes import get_scene  # noqa: E402
from wt_terrain import LaneTerrain  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT.parent / "exports" / "robomaster_world_track" / "probe"))
    ap.add_argument("--hold", type=float, default=4.0)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = get_scene(1)
    track = StadiumTrack(cfg.L, cfg.R, cfg.width)
    terr = LaneTerrain(track, cfg.segments)
    foot_w = cfg.L + 2 * cfg.R + cfg.width + 0.3
    foot_d = 2 * cfg.R + cfg.width + 0.3
    slots, sx, sy = grid_slots(foot_w, foot_d, cfg.gap)
    rng = np.random.default_rng(7)
    lanes = []
    for i, slot in enumerate(slots):
        tgt = sample_object(rng, r_range=cfg.r_range)
        dist = [sample_object(rng) for _ in range(cfg.n_distractors)]
        lanes.append(LaneSpec(idx=i, slot=slot, target=tgt, distractors=dist))

    t0 = time.time()
    xml = build_world_xml(terr, lanes)
    xml_path = out / "probe_world.xml"
    xml_path.write_text(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    print(f"[probe] xml={len(xml)/1e6:.2f}MB compile={time.time()-t0:.2f}s nbody={model.nbody} ngeom={model.ngeom} "
          f"njoint={model.njnt} nu={model.nu} nmocap={model.nmocap} ncam={model.ncam} nq={model.nq} nv={model.nv}")
    print(f"[probe] grid slots sx={sx:.2f} sy={sy:.2f} span=({3*sx:.1f},{4*sy:.1f}) cam_fovy={CAM_FOVY_DEG:.2f}")
    mujoco.mj_forward(model, data)

    aspect = 1.55
    half_x = 3 * sx / 2 + 2.3
    half_y = 4 * sy / 2 + 1.5
    cam_dist = max(half_x / (0.4142 * aspect), half_y / 0.4142) * 1.08
    print(f"[probe] cam_dist={cam_dist:.1f}")
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.0, 0.1]
        viewer.cam.distance = cam_dist
        viewer.cam.azimuth = 90.0
        viewer.cam.elevation = -68.0
        ts = []
        for _ in range(10):
            t = time.time(); viewer.sync(); ts.append(time.time() - t)
        print(f"[probe] viewer.sync mean={np.mean(ts)*1e3:.1f}ms max={np.max(ts)*1e3:.1f}ms is_running={viewer.is_running()}")

        try:
            renderer = mujoco.Renderer(model, height=72, width=128)
            cams = [f"r{i:02d}_front_camera" for i in range(20)]
            tr = []
            img = None
            for k in range(3):
                for c in cams:
                    t = time.time()
                    renderer.update_scene(data, camera=c)
                    img = renderer.render()
                    tr.append(time.time() - t)
            print(f"[probe] Renderer OK: 20 cams x 3 passes, per-render mean={np.mean(tr)*1e3:.1f}ms max={np.max(tr)*1e3:.1f}ms "
                  f"img={img.shape} mean_rgb={img.mean():.1f}")
            from PIL import Image
            Image.fromarray(img).save(out / "probe_onboard_r19.png")
            renderer.close()
        except Exception as e:  # noqa: BLE001
            print(f"[probe] Renderer FAILED: {type(e).__name__}: {e}")

        t = time.time()
        for _ in range(100):
            for _ in range(10):
                mujoco.mj_step(model, data)
            viewer.sync()
        dt = time.time() - t
        print(f"[probe] 100 control steps (1000 mj_step + 100 sync): {dt:.3f}s -> {dt/100*1e3:.1f} ms/step ({10/dt:.1f} steps/s)")

        cs = HERE.parent / "capture_window_shot.ps1"
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(cs), "-Out", str(out / "probe_window.png")],
                           capture_output=True, text=True)
        print("[probe] capture_window_shot:", r.stdout.strip(), r.stderr.strip()[:300])
        time.sleep(max(0.5, args.hold - 2.0))
        viewer.sync()


if __name__ == "__main__":
    main()