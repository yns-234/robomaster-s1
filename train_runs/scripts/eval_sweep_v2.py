"""Closed-loop evaluation sweep of the S1 vision student over v2 scenes 1..7.

For every scene the script:
  * builds a fresh `SceneV2VecEnv` (8 envs, onboard camera on, motor/camera DR on);
  * attaches one real MuJoCo passive-viewer desktop window through the reused
    `train_visible._attach`; the env is closed before the next scene opens;
  * runs the student closed-loop for 120 steps with the exact forward path used in
    `train_phys_rl.train_distill` (imgs/255, target prototype, proprio; DR render /
    proprio handling mirrors render_ln / prop_ln there);
  * saves one pure-Python screenshot per scene to `train_runs/preview/sweep_v2_s{sid}.png`;
  * accumulates progress / tracking-error / wall-hit / tip metrics and writes a
    summary JSON (`--out-report`, default `train_runs/ws5_sweep_v2_report.json`),
    including per-scene metrics, across-scene means and the worst-scene annotation.

Usage:
  python eval_sweep_v2.py --student-ckpt <student_best.pt>
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# --------------------------------------------------------------------------- paths
try:
    from _paths import TRAIN_RUNS, REPO
except ImportError:  # imported as a module from another script's sys.path entry
    from train_runs.scripts._paths import TRAIN_RUNS, REPO
WT_PHYS = REPO / "tools" / "robomaster" / "world_track_phys"
WT_DIR = REPO / "tools" / "robomaster" / "world_track"
SCRIPTS = TRAIN_RUNS / "scripts"
for _p in (str(WT_PHYS), str(REPO), str(WT_DIR), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_phys_rl as T
import train_visible as V
from camera_model import CameraConfig
from motor_model import MotorConfig
from phys_models import PhysVisionStudent
from phys_rl_env import ACTION_DIM, PROPRIO_DIM
from phys_scenes_v2 import SceneV2VecEnv
from phys_visual_dr import (
    SensorDR,
    SensorDRConfig,
    VisualDR,
    VisualDRConfig,
)
from wt_encoder import AppearanceEncoder

DEFAULT_STUDENT = TRAIN_RUNS / "student_v3_complex" / "student_s1" / "student_best.pt"
DEFAULT_ENCODER = (
    TRAIN_RUNS.parent / "exports" / "robomaster_world_track"
    / "appearance_encoder" / "encoder.pt"
)
DEFAULT_REPORT = TRAIN_RUNS / "ws5_sweep_v2_report.json"
DEFAULT_SHOT_DIR = TRAIN_RUNS / "preview"

METRIC_KEYS = (
    "progress_mean_m", "progress_min_m", "err_mean_deg", "err_median_deg",
    "err_p95_deg", "worst_env_err_deg", "wall_hit_steps", "tip_events",
    "fail_events", "envs_failed",
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--student-ckpt", default=str(DEFAULT_STUDENT))
    ap.add_argument("--encoder-ckpt", default=str(DEFAULT_ENCODER))
    ap.add_argument("--out-report", default=str(DEFAULT_REPORT))
    ap.add_argument("--shot-dir", default=str(DEFAULT_SHOT_DIR))
    ap.add_argument("--scenes", type=int, nargs="+", default=list(range(1, 8)),
                    help="v2 scene ids to evaluate (default 1..7)")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    # Motor / camera DR are on by default for this sweep; pass --no-motor-dr /
    # --no-camera-dr to disable. Vision / sensor DR mirror train_distill flags.
    ap.add_argument("--motor-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--camera-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--visual-dr", action="store_true")
    ap.add_argument("--sensor-dr", action="store_true")
    ap.add_argument("--bg-dr", action="store_true",
                    help="randomize the camera background (sky/void/gray/solid/gradient)")
    ap.add_argument("--bg-mode", default=None,
                    choices=["sky", "void", "gray", "solid", "gradient"],
                    help="force one background mode for every episode (robustness probe)")
    return ap.parse_args()


def _restore_lights(model) -> None:
    """Reset photometric lighting to the clean baseline (mirrors train_distill)."""
    model.light_diffuse[:] = 0.9
    model.light_ambient[:] = 0.12
    model.light_dir[:] = [0.0, 0.0, -1.0]


def _grab_screenshot(sid: int, shot_dir: Path) -> str | None:
    """Capture one MuJoCo desktop window with pure Python (ctypes enum + PIL).

    2026-12-22 修正：
    * 枚举重试（最多 ~8 s），避免窗口刚创建/标题未刷新时误报 "no MuJoCo window"；
    * 主证据改为**全屏截图**（ImageGrab.grab()），保证画面里一定包含真实窗口；
      同时用 DWM extended frame bounds 另存一张窗口裁剪图（若可用）。
    """
    from PIL import ImageGrab

    import ctypes
    import time
    u32 = ctypes.windll.user32
    dwm = ctypes.windll.dwmapi

    wins: list = []
    for _ in range(16):
        wins = [w for w in V._enum_windows() if "mujoco" in w[1].lower()]
        if wins:
            break
        time.sleep(0.5)
    if not wins:
        print(f"[sweep] no MuJoCo window found for scene {sid}", flush=True)
        return None
    _hwnd, _title, bbox = wins[0]
    shot_dir.mkdir(parents=True, exist_ok=True)
    path = shot_dir / f"sweep_v2_s{sid}.png"
    # Bring the MuJoCo window to the front first: ImageGrab captures the screen
    # region, so an overlapping app window would otherwise pollute the evidence.
    u32.ShowWindow(_hwnd, 9)  # SW_RESTORE
    u32.keybd_event(0x12, 0, 0, 0)  # Alt down -> bypass foreground lock
    u32.SetForegroundWindow(_hwnd)
    u32.keybd_event(0x12, 0, 2, 0)  # Alt up
    time.sleep(0.6)
    full = ImageGrab.grab()
    full.save(path)
    # 附加：按 DWM 真实边框裁剪一张窗口图（失败不影响主证据）
    try:
        from ctypes import wintypes
        fr = wintypes.RECT()
        if dwm.DwmGetWindowAttribute(_hwnd, 9, ctypes.byref(fr),
                                     ctypes.sizeof(fr)) == 0:
            box = (max(0, fr.left), max(0, fr.top),
                   min(full.width, fr.right), min(full.height, fr.bottom))
            if box[2] - box[0] > 64 and box[3] - box[1] > 64:
                full.crop(box).save(shot_dir / f"sweep_v2_s{sid}_win.png")
    except Exception as exc:  # noqa: BLE001
        print(f"[sweep] window-crop shot skipped: {exc}", flush=True)
    return str(path)


def evaluate_scene(sid: int, args: argparse.Namespace, dev: torch.device,
                   encoder: AppearanceEncoder, student: PhysVisionStudent) -> dict:
    motor = MotorConfig(enable=True) if args.motor_dr else None
    camera = CameraConfig(enable=True) if args.camera_dr else None
    env = SceneV2VecEnv(
        scene_id=sid, num_envs=args.num_envs, seed=args.seed,
        render_camera=True, motor=motor, camera=camera,
    )
    # One real visible window per scene; env.close() (wrapped by _attach) tears it
    # down before the next scene opens.
    env = V._attach(env, 1)

    vdr = (VisualDR(VisualDRConfig(enable=True, bg_random=args.bg_dr), seed=args.seed + 7)
           if args.visual_dr else None)
    sdrs = (
        [SensorDR(SensorDRConfig(enable=True), seed=args.seed + 100 + i)
         for i in range(env.num_envs)]
        if args.sensor_dr else None
    )
    ep_params = [vdr.sample_episode() for _ in env.lanes] if vdr else None
    if vdr and args.bg_mode:
        for p in ep_params:
            p["bg_mode"] = args.bg_mode

    def render_ln(i: int) -> np.ndarray:
        return vdr.render(env.lanes[i], ep_params[i]) if vdr else env.lanes[i].render_rgb()

    def prop_ln(i: int) -> np.ndarray:
        p = env.lanes[i].proprio_obs()
        return sdrs[i].apply(p) if sdrs else p

    def resample(i: int) -> None:
        if vdr:
            ep_params[i] = vdr.sample_episode()
        if sdrs:
            sdrs[i].reset_episode()

    try:
        _obs = env.reset()
        if vdr:
            for ln in env.lanes:
                _restore_lights(ln.model)
        protos = [T._enroll_proto(ln, encoder, dev) for ln in env.lanes]
        for i in range(env.num_envs):
            resample(i)

        prog = np.zeros(env.num_envs, dtype=np.float64)
        errs: list[list[float]] = [[] for _ in range(env.num_envs)]
        tips = 0
        wall_hits = 0
        fails = 0
        first_fail = [None] * env.num_envs

        with torch.no_grad():
            for step_i in range(args.steps):
                imgs_u8 = np.stack(
                    [render_ln(i).transpose(2, 0, 1) for i in range(env.num_envs)], axis=0,
                )
                props = np.stack([prop_ln(i) for i in range(env.num_envs)], axis=0)
                p_arr = np.stack(protos, axis=0)
                s_act = student(
                    torch.from_numpy(imgs_u8).to(dev, dtype=torch.float32) / 255.0,
                    torch.from_numpy(p_arr).to(dev),
                    torch.from_numpy(props).to(dev),
                ).cpu().numpy()
                _obs, _, dones, infos = env.step(s_act)
                for i, inf in enumerate(infos):
                    prog[i] = max(prog[i], inf["progress_m"])
                    errs[i].append(inf["comp_err_deg"])
                    if inf["hit_wall"]:
                        wall_hits += 1
                    if inf.get("failed"):
                        fails += 1
                        if first_fail[i] is None:
                            first_fail[i] = step_i
                    if inf["tipped"]:
                        tips += 1
                    if dones[i]:
                        protos[i] = T._enroll_proto(env.lanes[i], encoder, dev)

        all_errs = np.concatenate([np.array(e) for e in errs])
        lane_means = np.array([np.mean(e) for e in errs])
        metrics = {
            "scene_id": sid,
            "num_envs": env.num_envs,
            "steps": args.steps,
            "progress_mean_m": round(float(prog.mean()), 3),
            "progress_min_m": round(float(prog.min()), 3),
            "err_mean_deg": round(float(all_errs.mean()), 3),
            "err_median_deg": round(float(np.median(all_errs)), 3),
            "err_p95_deg": round(float(np.percentile(all_errs, 95)), 3),
            "worst_env_err_deg": round(float(lane_means.max()), 3),
            "wall_hit_steps": int(wall_hits),
            "tip_events": int(tips),
            # official-field hard rule (only non-zero on scenes with terminate_on_contact)
            "fail_events": int(fails),
            "envs_failed": int(sum(1 for f in first_fail if f is not None)),
            "first_fail_step_mean": (round(float(np.mean([f for f in first_fail if f is not None])), 1)
                                     if any(f is not None for f in first_fail) else None),
        }
        metrics["shot"] = _grab_screenshot(sid, Path(args.shot_dir))
        return metrics
    finally:
        try:
            env.close()
        except Exception as exc:  # noqa: BLE001
            print(f"[sweep] scene {sid} env.close() raised: {exc!r}", flush=True)


def _worst_scene(scenes: dict[str, dict]) -> dict:
    """Annotate the worst scene by worst_env_err_deg (tie-break on err_mean_deg)."""
    worst_key = max(
        scenes,
        key=lambda k: (scenes[k]["worst_env_err_deg"], scenes[k]["err_mean_deg"]),
    )
    return {
        "id": worst_key,
        "scene_id": scenes[worst_key]["scene_id"],
        "worst_env_err_deg": scenes[worst_key]["worst_env_err_deg"],
        "err_mean_deg": scenes[worst_key]["err_mean_deg"],
        "reason": "maximum worst_env_err_deg across swept scenes",
    }


def main() -> None:
    args = parse_args()
    dev = torch.device(args.device)

    e_ckpt = torch.load(args.encoder_ckpt, map_location=dev, weights_only=False)
    encoder = AppearanceEncoder(emb_dim=int(e_ckpt.get("emb_dim", 32))).to(dev)
    encoder.load_state_dict(e_ckpt["state_dict"])
    encoder.eval()

    student = PhysVisionStudent(
        proto_dim=encoder.emb_dim, proprio_dim=PROPRIO_DIM, act_dim=ACTION_DIM,
    ).to(dev)
    s_ckpt = torch.load(args.student_ckpt, map_location=dev, weights_only=False)
    student.load_state_dict(s_ckpt["state_dict"])
    student.eval()

    # Heartbeat thread is reused for external monitoring; screenshots per scene
    # are captured deterministically by _grab_screenshot, not by the loop.
    threading.Thread(target=V._heartbeat_loop, daemon=True).start()

    scenes: dict[str, dict] = {}
    for sid in args.scenes:
        print(f"[sweep] evaluating scene {sid} ...", flush=True)
        try:
            scenes[f"s{sid}"] = evaluate_scene(sid, args, dev, encoder, student)
        except Exception as exc:  # noqa: BLE001
            scenes[f"s{sid}"] = {"scene_id": sid, "error": repr(exc)}
            print(f"[sweep] scene {sid} failed: {exc!r}", flush=True)

    ok = {k: v for k, v in scenes.items() if "error" not in v}
    means: dict[str, float] = {}
    if ok:
        for key in METRIC_KEYS:
            means[key] = round(float(np.mean([v[key] for v in ok.values()])), 3)

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "config": vars(args),
        "scenes": scenes,
        "means_across_scenes": means,
        "worst_scene": _worst_scene(ok) if ok else None,
    }
    out_path = Path(args.out_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[sweep] report written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
