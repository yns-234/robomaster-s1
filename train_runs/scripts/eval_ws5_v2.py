"""WS5-v2: does the camera-based chassis safety layer help the student on complex terrain?

The v1 corridor test showed the safety layer is inert in a narrow corridor (walls span the
full frame, so the compact-blob gate never fires) and only discrete obstacles trigger it.
Scene v2 is the real test bed: boxes, gravel, ice, dynamic movers, narrow bridges.

Three configurations are compared on the same seeds / same student:
  off       - the student drives alone (no safety layer)
  hsv       - the v1 floor model (fixed green/tan thresholds)
  adaptive  - the self-calibrating floor model (Lab z-score, EMA, anomaly guard)

Output: train_runs/ws5_v2_report.json + a per-config summary printed to stdout.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

TRAIN_RUNS = Path(r"D:\robomaster project\train_runs")
REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT_PHYS = REPO / "tools" / "robomaster" / "world_track_phys"
for _p in (str(WT_PHYS), str(REPO), str(REPO / "tools" / "robomaster" / "world_track"),
           str(TRAIN_RUNS / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_phys_rl as T  # noqa: E402
from camera_model import CameraConfig  # noqa: E402
from chassis_vision import ChassisVision, ChassisVisionConfig  # noqa: E402
from motor_model import MotorConfig  # noqa: E402
from phys_models import PhysVisionStudent  # noqa: E402
from phys_rl_env import PROPRIO_DIM  # noqa: E402
from phys_scenes_v2 import SceneV2VecEnv  # noqa: E402
from phys_visual_dr import SensorDR, SensorDRConfig, VisualDR, VisualDRConfig  # noqa: E402
from wt_encoder import AppearanceEncoder  # noqa: E402

DEFAULT_STUDENT = TRAIN_RUNS / "student_v5_focus" / "student_best.pt"
DEFAULT_ENCODER = (
    TRAIN_RUNS.parent / "exports" / "robomaster_world_track" / "appearance_encoder" / "encoder.pt"
)
DEFAULT_OUT = TRAIN_RUNS / "ws5_v2_report.json"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--student-ckpt", default=str(DEFAULT_STUDENT))
    ap.add_argument("--encoder-ckpt", default=str(DEFAULT_ENCODER))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--scenes", type=int, nargs="+", default=[2, 5, 6, 7])
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--modes", nargs="+", default=["off", "hsv", "adaptive"])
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
    model.light_diffuse[:] = 0.9
    model.light_ambient[:] = 0.12
    model.light_dir[:] = [0.0, 0.0, -1.0]


def run_scene(sid: int, mode: str, args: argparse.Namespace, dev: torch.device,
              encoder: AppearanceEncoder, student: PhysVisionStudent) -> dict:
    motor = MotorConfig(enable=True) if args.motor_dr else None
    camera = CameraConfig(enable=True) if args.camera_dr else None
    env = SceneV2VecEnv(scene_id=sid, num_envs=args.num_envs, seed=args.seed,
                        render_camera=True, motor=motor, camera=camera)
    vdr = (VisualDR(VisualDRConfig(enable=True, bg_random=args.bg_dr), seed=args.seed + 7)
           if args.visual_dr else None)
    sdrs = ([SensorDR(SensorDRConfig(enable=True), seed=args.seed + 100 + i)
             for i in range(env.num_envs)] if args.sensor_dr else None)
    ep_params = [vdr.sample_episode() for _ in env.lanes] if vdr else None
    if vdr and args.bg_mode:
        for p in ep_params:
            p["bg_mode"] = args.bg_mode

    if mode == "off":
        vis = None
    else:
        cfg = ChassisVisionConfig(enable=True, adaptive_floor=(mode == "adaptive"))
        vis = ChassisVision(cfg)

    def render_ln(i: int) -> np.ndarray:
        return vdr.render(env.lanes[i], ep_params[i]) if vdr else env.lanes[i].render_rgb()

    def prop_ln(i: int) -> np.ndarray:
        p = env.lanes[i].proprio_obs()
        return sdrs[i].apply(p) if sdrs else p

    obs = env.reset()
    if vdr:
        for ln in env.lanes:
            _restore_lights(ln.model)
    protos = [T._enroll_proto(ln, encoder, dev) for ln in env.lanes]
    for i in range(env.num_envs):
        if sdrs:
            sdrs[i].reset_episode()

    prog = np.zeros(env.num_envs, dtype=np.float64)
    errs: list[list[float]] = [[] for _ in range(env.num_envs)]
    interventions = 0
    vx_slowdowns = 0
    yaw_injections = 0
    tips = 0
    wall_hits = 0

    with torch.no_grad():
        for _ in range(args.steps):
            imgs_u8 = np.stack([render_ln(i).transpose(2, 0, 1) for i in range(env.num_envs)], axis=0)
            props = np.stack([prop_ln(i) for i in range(env.num_envs)], axis=0)
            p_arr = np.stack(protos, axis=0)
            act = student(
                torch.from_numpy(imgs_u8).to(dev, dtype=torch.float32) / 255.0,
                torch.from_numpy(p_arr).to(dev),
                torch.from_numpy(props).to(dev),
            ).cpu().numpy()
            if vis is not None:
                for i in range(env.num_envs):
                    raw = act[i]
                    mod = vis.corrective(imgs_u8[i].transpose(1, 2, 0), raw)
                    if not np.allclose(mod[:3], raw[:3]):
                        interventions += 1
                        if mod[0] < raw[0] - 1e-6:
                            vx_slowdowns += 1
                        if abs(mod[2] - raw[2]) > 1e-6:
                            yaw_injections += 1
                    act[i] = mod
            obs, _, dones, infos = env.step(act)
            for i, inf in enumerate(infos):
                prog[i] = max(prog[i], inf["progress_m"])
                errs[i].append(inf["comp_err_deg"])
                if inf["hit_wall"]:
                    wall_hits += 1
                if inf["tipped"]:
                    tips += 1
                if dones[i]:
                    protos[i] = T._enroll_proto(env.lanes[i], encoder, dev)
                    if vdr:
                        _restore_lights(env.lanes[i].model)
                        ep_params[i] = vdr.sample_episode()
    env.close()

    flat = np.concatenate([np.array(e) for e in errs])
    n_calls = args.steps * env.num_envs
    return {
        "scene_id": sid,
        "mode": mode,
        "progress_mean_m": round(float(prog.mean()), 3),
        "progress_min_m": round(float(prog.min()), 3),
        "err_mean_deg": round(float(flat.mean()), 3),
        "err_p95_deg": round(float(np.percentile(flat, 95)), 3),
        "wall_hit_steps": int(wall_hits),
        "tip_events": int(tips),
        "intervention_rate": round(interventions / max(n_calls, 1), 4),
        "vx_slowdown_rate": round(vx_slowdowns / max(n_calls, 1), 4),
        "yaw_injection_rate": round(yaw_injections / max(n_calls, 1), 4),
    }


def main() -> None:
    args = parse_args()
    dev = torch.device(args.device)
    e_ckpt = torch.load(args.encoder_ckpt, map_location=dev, weights_only=False)
    encoder = AppearanceEncoder(emb_dim=int(e_ckpt.get("emb_dim", 32))).to(dev)
    encoder.load_state_dict(e_ckpt["state_dict"])
    encoder.eval()
    s_ckpt = torch.load(args.student_ckpt, map_location=dev, weights_only=False)
    student = PhysVisionStudent(proto_dim=encoder.emb_dim, proprio_dim=PROPRIO_DIM, act_dim=5).to(dev)
    student.load_state_dict(s_ckpt["state_dict"])
    student.eval()

    report = {
        "student_ckpt": str(args.student_ckpt),
        "steps": args.steps,
        "num_envs": args.num_envs,
        "scenes": args.scenes,
        "results": [],
    }
    for mode in args.modes:
        for sid in args.scenes:
            m = run_scene(sid, mode, args, dev, encoder, student)
            report["results"].append(m)
            print(f"[ws5-v2] {m}", flush=True)

    summary = {}
    for mode in args.modes:
        rows = [r for r in report["results"] if r["mode"] == mode]
        summary[mode] = {
            "progress_mean_m": round(float(np.mean([r["progress_mean_m"] for r in rows])), 3),
            "progress_min_m": round(float(np.min([r["progress_min_m"] for r in rows])), 3),
            "err_mean_deg": round(float(np.mean([r["err_mean_deg"] for r in rows])), 3),
            "wall_hit_steps": int(sum(r["wall_hit_steps"] for r in rows)),
            "tip_events": int(sum(r["tip_events"] for r in rows)),
            "intervention_rate": round(float(np.mean([r["intervention_rate"] for r in rows])), 4),
        }
    report["summary"] = summary
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[ws5-v2] report written to {out}", flush=True)


if __name__ == "__main__":
    main()
