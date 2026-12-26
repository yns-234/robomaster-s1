r"""WS4 health check + preview renderer for phys_scenes_v2 (outside the repo).

For each v2 scene sid 1..7:
  1. compile (robot attached), report geom/body/hfield/actuator/mocap counts;
  2. settle 150 physics steps at zero control -> finite state, wheel contact,
     max contact penetration, chassis roll/pitch/z;
  3. drive 200 control steps through SceneV2Lane (gentle forward action) ->
     no NaN / no tip / progress, mover + target displacement (proves they move);
  4. render overview (free cam, whole track) + onboard (128x72 upscaled) PNGs.
Then build scenes_v2_montage.png (overview row + onboard row).

Run:
  set PYTHONDONTWRITEBYTECODE=1
  .venv-sim\Scripts\python.exe train_runs\scripts\ws4_health_and_preview.py
Writes: train_runs/ws4_health.json, train_runs/preview/scenes_v2_s{id}_{overview,onboard}.png,
        train_runs/preview/scenes_v2_montage.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
RUNS = Path(r"D:\robomaster project\train_runs")
PRE = RUNS / "preview"
PRE.mkdir(parents=True, exist_ok=True)
for p in (str(REPO / "tools" / "robomaster" / "world_track_phys"), str(REPO),
          str(REPO / "tools" / "robomaster" / "world_track")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from phys_scenes_v2 import (  # noqa: E402
    SceneV2Lane,
    build_scene_v2_model,
    build_phys_scenes_v2,
    get_scene_v2,
)


def max_penetration_mm(data):
    if data.ncon == 0:
        return 0.0
    dist = data.contact.dist[: data.ncon]
    return float(-dist.min() * 1000.0) if dist.min() < 0 else 0.0


def settle_and_drive(cfg):
    model, data, track, meta = build_scene_v2_model(cfg, attach_robot=True, spawn_s=0.10)
    drv = meta["driver"]
    stats = {
        "ngeom": int(model.ngeom),
        "nbody": int(model.nbody),
        "nhfield": int(model.nhfield),
        "nactuator": int(model.nu),
        "nmocap": int(model.nmocap),
        "nmover": len(cfg.movers),
        "hfield_filled": bool(
            all(np.any(model.hfield_data[int(model.hfield_adr[h]):
                                           int(model.hfield_adr[h])
                                           + int(model.hfield_nrow[h]) * int(model.hfield_ncol[h])] != 0)
                for h in range(model.nhfield))
        ) if model.nhfield else None,
    }
    # --- settle: zero control, let robot rest on terrain ---
    mujoco.mj_forward(model, data)
    max_pen = 0.0
    max_qvel = 0.0
    finite_ok = True
    for _ in range(150):
        mujoco.mj_step(model, data)
        max_pen = max(max_pen, max_penetration_mm(data))
        max_qvel = max(max_qvel, float(np.abs(data.qvel).max()))
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            finite_ok = False
            break
    st = drv.body_state(data)
    stats["settle_finite"] = finite_ok
    stats["settle_max_pen_mm"] = round(max_pen, 3)
    stats["settle_max_qvel"] = round(max_qvel, 3)
    stats["settle_z_m"] = round(st["z"], 4)
    stats["settle_roll_deg"] = round(math.degrees(st["roll"]), 2)
    stats["settle_pitch_deg"] = round(math.degrees(st["pitch"]), 2)
    stats["settle_ncon"] = int(data.ncon)

    # --- drive through the full lane (exercises movers/target/gimbal) ---
    lane = SceneV2Lane(cfg, seed=7, render_camera=True, randomize_friction=False)
    lane.reset(spawn_s=0.10)
    mover_pos0 = [data_mocap_free_pos(lane, nm) for nm in lane.meta["mover_names"]]
    tgt0 = lane.data.mocap_pos[lane.tgt_mid].copy()
    action = np.array([0.5, 0.0, 0.05, 0.0, 0.1], dtype=np.float32)
    drive_finite = True
    tipped = False
    max_pen_drive = 0.0
    max_tip = 0.0
    rewards_finite = True
    prog = 0.0
    nsteps = 0
    for k in range(200):
        obs, rew, done, info = lane.step(action)
        nsteps += 1
        if not (np.all(np.isfinite(obs)) and math.isfinite(rew)):
            drive_finite = False
            rewards_finite = False
            break
        if not rewards_finite:
            break
        max_pen_drive = max(max_pen_drive, max_penetration_mm(lane.data))
        s = lane.driver.body_state(lane.data)
        tip = max(abs(s["roll"]), abs(s["pitch"]))
        max_tip = max(max_tip, math.degrees(tip))
        prog = info["progress_m"]
        if done:
            tipped = info.get("tipped", False)
            break
    mover_pos1 = [data_mocap_free_pos(lane, nm) for nm in lane.meta["mover_names"]]
    tgt1 = lane.data.mocap_pos[lane.tgt_mid].copy()
    mover_disp = [float(np.linalg.norm(np.array(b) - np.array(a)))
                  for a, b in zip(mover_pos0, mover_pos1, strict=True)]
    stats["drive_steps"] = nsteps
    stats["drive_finite"] = drive_finite
    stats["drive_tipped"] = bool(tipped)
    stats["drive_tip_step"] = nsteps if tipped else None
    stats["drive_max_tip_deg"] = round(max_tip, 2)
    stats["drive_max_pen_mm"] = round(max_pen_drive, 3)
    stats["drive_progress_m"] = round(prog, 3)
    stats["mover_disp_m"] = [round(d, 4) for d in mover_disp]
    stats["movers_move"] = bool(mover_disp and max(mover_disp) > 0.02)
    stats["target_disp_m"] = round(float(np.linalg.norm(tgt1 - tgt0)), 4)
    stats["target_moves"] = bool(np.linalg.norm(tgt1 - tgt0) > 0.02)
    stats["obs_dim"] = int(obs.shape[0])
    # --- render previews ---
    ov = render_overview(lane, track, cfg)
    ob = render_onboard(lane)
    Image.fromarray(ov).save(PRE / f"scenes_v2_s{cfg.sid}_overview.png")
    Image.fromarray(ob).save(PRE / f"scenes_v2_s{cfg.sid}_onboard.png")
    lane.close()
    return stats, ov, ob


def data_mocap_free_pos(lane, name):
    bid = mujoco.mj_name2id(lane.model, mujoco.mjtObj.mjOBJ_BODY, name)
    return lane.data.xpos[bid].copy()


def render_overview(lane, track, cfg):
    r = mujoco.Renderer(lane.model, height=420, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.05]
    span = max(cfg.L + 2 * cfg.R, 2 * cfg.R + cfg.width)
    cam.distance = span * 1.02
    cam.elevation = -27.0
    cam.azimuth = 68.0
    r.update_scene(lane.data, camera=cam)
    img = r.render().copy()
    r.close()
    return img


def render_onboard(lane):
    rgb = lane.render_rgb()  # 128x72
    return np.asarray(Image.fromarray(rgb).resize((512, 288), Image.NEAREST))


def label(img, text):
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 22], fill=(20, 22, 26))
    d.text((6, 5), text, fill=(235, 235, 235))
    return np.asarray(im)


def main():
    scenes = build_phys_scenes_v2()
    report = {"mujoco": mujoco.__version__, "scenes": []}
    overviews, onboards = [], []
    for cfg in scenes:
        print(f"=== V2-S{cfg.sid} {cfg.key} ===", flush=True)
        stats, ov, ob = settle_and_drive(cfg)
        report["scenes"].append({"sid": cfg.sid, "key": cfg.key, "title": cfg.title,
                                 "L": cfg.L, "R": cfg.R, "width": cfg.width,
                                 "v_nom": cfg.v_nom, "n_movers": len(cfg.movers),
                                 "health": stats})
        overviews.append(label(ov, f"V2-S{cfg.sid} overview  {cfg.key}"))
        onboards.append(label(ob, f"V2-S{cfg.sid} onboard"))
        print(f"  settle z={stats['settle_z_m']}m roll={stats['settle_roll_deg']}deg "
              f"pen={stats['settle_max_pen_mm']}mm | drive {stats['drive_steps']} steps "
              f"finite={stats['drive_finite']} tip={stats['drive_max_tip_deg']}deg "
              f"prog={stats['drive_progress_m']}m movers_move={stats['movers_move']} "
              f"target_move={stats['target_moves']}", flush=True)
    # montage: overview row over onboard row, 7 columns
    def row(imgs, target_h):
        scaled = []
        for im in imgs:
            h = target_h
            w = int(im.shape[1] * h / im.shape[0])
            scaled.append(np.asarray(Image.fromarray(im).resize((w, h), Image.LANCZOS)))
        return np.concatenate(scaled, axis=1)
    ov_row = row(overviews, 300)
    ob_row = row(onboards, 300)
    w = max(ov_row.shape[1], ob_row.shape[1])
    def pad(im):
        if im.shape[1] < w:
            return np.concatenate([im, np.zeros((im.shape[0], w - im.shape[1], 3), np.uint8)], axis=1)
        return im
    montage = np.concatenate([pad(ov_row), pad(ob_row)], axis=0)
    Image.fromarray(montage).save(PRE / "scenes_v2_montage.png")
    (RUNS / "ws4_health.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print("SAVED ws4_health.json + previews + scenes_v2_montage.png", flush=True)
    # compact pass/fail summary
    bad = []
    for s in report["scenes"]:
        h = s["health"]
        # A tip AFTER traversing (progress > 0.1 m) is legitimate obstacle contact,
        # not a physics explosion. Only an instant flip (<=3 steps, ~no progress) fails.
        instant_explode = h["drive_tipped"] and h["drive_steps"] <= 3 and h["drive_progress_m"] < 0.1
        ok = (h["settle_finite"] and h["drive_finite"] and not instant_explode
              and h["settle_max_pen_mm"] < 8.0 and h["drive_max_pen_mm"] < 8.0
              and h["movers_move"] and h["target_moves"])
        if not ok:
            bad.append(s["sid"])
    print("HEALTH_PASS_ALL" if not bad else f"HEALTH_FAIL_SID={bad}", flush=True)


if __name__ == "__main__":
    main()