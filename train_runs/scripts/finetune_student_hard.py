"""Hard-case focused DAgger fine-tune for the RoboMaster S1 vision student (v2 scenes).

This script is a write-only orchestration layer on top of the existing trainer:
  * loads the privileged teacher, the appearance encoder and an existing student
    checkpoint (continued training, not from scratch);
  * builds a v2 complex-terrain vec env and attaches real MuJoCo passive-viewer
    desktop windows through `train_visible._attach` (reused, not copied);
  * collects teacher-labelled transitions into a uint8 CPU-RAM replay buffer
    (protects the 8 GB VRAM), mixes teacher/student actions with a decaying beta,
    and fits the student with MSE;
  * runs a closed-loop student evaluation at the end and dumps a JSON report.

Domain randomization flags mirror `train_phys_rl.train_distill`:
  --visual-dr  photometric/lighting/sky DR on the student vision
  --sensor-dr  encoder quant / IMU bias / tilt noise / delay on proprio
  --motor-dr   realistic wheel-motor lag / droop / deadzone
  --camera-dr  lens distortion / rolling shutter / frame latency

Usage:
  python finetune_student_hard.py --rounds 6 --collect-steps 80 --train-steps 160 \
      --visual-dr --sensor-dr --motor-dr --camera-dr
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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
from phys_models import PhysTeacherActorCritic, PhysVisionStudent
from phys_rl_env import (
    ACTION_DIM,
    CAM_H,
    CAM_W,
    PROPRIO_DIM,
    TEACHER_OBS_DIM,
)
from phys_scenes_v2 import SceneV2VecEnv
from phys_visual_dr import (
    SensorDR,
    SensorDRConfig,
    VisualDR,
    VisualDRConfig,
)
from wt_encoder import AppearanceEncoder

DEFAULT_TEACHER = TRAIN_RUNS / "teacher_v3_complex" / "teacher_s1" / "teacher_best.pt"
DEFAULT_STUDENT = TRAIN_RUNS / "student_v3_complex" / "student_s1" / "student_best.pt"
DEFAULT_ENCODER = (
    TRAIN_RUNS.parent / "exports" / "robomaster_world_track"
    / "appearance_encoder" / "encoder.pt"
)
DEFAULT_OUT = TRAIN_RUNS / "student_v3_hard" / "student_s1"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    # Checkpoints / output
    ap.add_argument("--teacher-ckpt", default=str(DEFAULT_TEACHER))
    ap.add_argument("--student-ckpt", default=str(DEFAULT_STUDENT))
    ap.add_argument("--encoder-ckpt", default=str(DEFAULT_ENCODER))
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="output dir; student_best.pt and student_report.json land here")
    # Env
    ap.add_argument("--scene-v2", type=int, default=5, help="v2 scene id 1..7")
    ap.add_argument("--mixed-scenes", type=int, nargs="+", default=None,
                    help="if set, finetune on a mix of v2 scenes instead of a single one")
    ap.add_argument("--envs-per-scene", type=int, default=3)
    ap.add_argument("--random-spawn", action="store_true")
    ap.add_argument("--num-envs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    # DAgger
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--collect-steps", type=int, default=80)
    ap.add_argument("--train-steps", type=int, default=160)
    ap.add_argument("--buffer-size", type=int, default=10000)
    ap.add_argument("--beta-start", type=float, default=0.5,
                    help="initial teacher-action mixing ratio; decays linearly to 0")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-steps", type=int, default=180)
    # Visible wrapper
    ap.add_argument("--view-lanes", type=int, default=1)
    ap.add_argument("--shot-every", type=float, default=20.0)
    # Domain randomization (parity with train_phys_rl.train_distill)
    ap.add_argument("--visual-dr", action="store_true")
    ap.add_argument("--sensor-dr", action="store_true")
    ap.add_argument("--motor-dr", action="store_true")
    ap.add_argument("--camera-dr", action="store_true")
    ap.add_argument("--bg-dr", action="store_true",
                    help="randomize the camera background (sky/void/gray/solid/gradient)")
    return ap.parse_args()


def _restore_lights(model) -> None:
    """Reset photometric lighting to the clean baseline (mirrors train_distill)."""
    model.light_diffuse[:] = 0.9
    model.light_ambient[:] = 0.12
    model.light_dir[:] = [0.0, 0.0, -1.0]


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    # --- privileged teacher (frozen expert) -----------------------------------
    t_ckpt = torch.load(args.teacher_ckpt, map_location=dev, weights_only=False)
    teacher = PhysTeacherActorCritic(TEACHER_OBS_DIM, ACTION_DIM).to(dev)
    teacher.load_state_dict(t_ckpt["state_dict"])
    teacher.eval()

    # --- appearance encoder (frozen) -----------------------------------------
    e_ckpt = torch.load(args.encoder_ckpt, map_location=dev, weights_only=False)
    encoder = AppearanceEncoder(emb_dim=int(e_ckpt.get("emb_dim", 32))).to(dev)
    encoder.load_state_dict(e_ckpt["state_dict"])
    encoder.eval()

    # --- student: continue from the existing checkpoint ----------------------
    student = PhysVisionStudent(
        proto_dim=encoder.emb_dim, proprio_dim=PROPRIO_DIM, act_dim=ACTION_DIM,
    ).to(dev)
    s_ckpt = torch.load(args.student_ckpt, map_location=dev, weights_only=False)
    student.load_state_dict(s_ckpt["state_dict"])

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)

    # --- v2 env with optional motor/camera DR --------------------------------
    motor = MotorConfig(enable=True) if args.motor_dr else None
    camera = CameraConfig(enable=True) if args.camera_dr else None
    if args.mixed_scenes:
        from mixed_scene_env import MixedSceneVecEnv
        env = MixedSceneVecEnv(
            args.mixed_scenes, args.envs_per_scene, seed=args.seed,
            render_camera=True, motor=motor, camera=camera,
            random_spawn=args.random_spawn,
        )
    else:
        env = SceneV2VecEnv(
            scene_id=args.scene_v2, num_envs=args.num_envs, seed=args.seed,
            render_camera=True, motor=motor, camera=camera,
        )
    # Reuse the visible-window wrapper: passive viewer + per-step sync + heartbeat.
    env = V._attach(env, args.view_lanes)
    threading.Thread(target=V._shot_loop, args=(args.shot_every,), daemon=True).start()
    threading.Thread(target=V._heartbeat_loop, daemon=True).start()

    # --- vision / proprio DR (additive; off unless flags are set) ------------
    vdr = (VisualDR(VisualDRConfig(enable=True, bg_random=args.bg_dr), seed=args.seed + 7)
           if args.visual_dr else None)
    sdrs = (
        [SensorDR(SensorDRConfig(enable=True), seed=args.seed + 100 + i)
         for i in range(env.num_envs)]
        if args.sensor_dr else None
    )
    ep_params = [vdr.sample_episode() for _ in env.lanes] if vdr else None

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

    # --- uint8 CPU-RAM replay buffer (protects 8 GB VRAM) --------------------
    max_buf = args.buffer_size
    buf_img = np.zeros((max_buf, 3, CAM_H, CAM_W), dtype=np.uint8)
    buf_proto = np.zeros((max_buf, encoder.emb_dim), dtype=np.float32)
    buf_prop = np.zeros((max_buf, PROPRIO_DIM), dtype=np.float32)
    buf_act = np.zeros((max_buf, ACTION_DIM), dtype=np.float32)
    buf_n = 0
    buf_ptr = 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_mse = 1e9
    rounds_log: list[dict] = []
    t0 = time.time()

    try:
        # ---------------------------------------------------------- DAgger rounds
        for rnd in range(1, args.rounds + 1):
            # The student already walks; keep a modest teacher share to correct
            # hard cases, then decay to pure-student deployment behaviour.
            beta = max(0.0, args.beta_start * (1.0 - (rnd - 1) / max(1, args.rounds - 1)))
            obs = env.reset()
            if vdr:
                for ln in env.lanes:
                    _restore_lights(ln.model)
            protos = [T._enroll_proto(ln, encoder, dev) for ln in env.lanes]
            for i in range(env.num_envs):
                resample(i)

            for _ in range(args.collect_steps):
                imgs_u8 = np.stack(
                    [render_ln(i).transpose(2, 0, 1) for i in range(env.num_envs)], axis=0,
                )
                props = np.stack([prop_ln(i) for i in range(env.num_envs)], axis=0)
                p_arr = np.stack(protos, axis=0)
                with torch.no_grad():
                    t_act = teacher.act_deterministic(
                        torch.from_numpy(obs).to(dev),
                    ).cpu().numpy()
                    s_act = student(
                        torch.from_numpy(imgs_u8).to(dev, dtype=torch.float32) / 255.0,
                        torch.from_numpy(p_arr).to(dev),
                        torch.from_numpy(props).to(dev),
                    ).cpu().numpy()
                for i in range(env.num_envs):
                    buf_img[buf_ptr] = imgs_u8[i]
                    buf_proto[buf_ptr] = p_arr[i]
                    buf_prop[buf_ptr] = props[i]
                    buf_act[buf_ptr] = t_act[i]  # DAgger label = teacher action
                    buf_ptr = (buf_ptr + 1) % max_buf
                    buf_n = min(max_buf, buf_n + 1)
                mix = beta * t_act + (1.0 - beta) * s_act
                obs, _, dones, _ = env.step(mix)
                for i, d in enumerate(dones):
                    if d:
                        if vdr:
                            _restore_lights(env.lanes[i].model)
                        protos[i] = T._enroll_proto(env.lanes[i], encoder, dev)
                        resample(i)

            # --------------------------------------------- supervised student fit
            student.train()
            losses: list[float] = []
            for _ in range(args.train_steps):
                bi = np.random.randint(0, buf_n, size=min(64, buf_n))
                im_t = torch.from_numpy(buf_img[bi]).to(dev, dtype=torch.float32) / 255.0
                pr_t = torch.from_numpy(buf_proto[bi]).to(dev)
                pp_t = torch.from_numpy(buf_prop[bi]).to(dev)
                ya_t = torch.from_numpy(buf_act[bi]).to(dev)
                pred = student(im_t, pr_t, pp_t)
                loss = F.mse_loss(pred, ya_t)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())

            mse = float(np.mean(losses))
            rounds_log.append({
                "round": rnd, "beta": round(beta, 2), "buffer": buf_n,
                "mse": round(mse, 5), "wall_s": round(time.time() - t0, 1),
            })
            print(f"[DAgger] round {rnd}/{args.rounds} beta={beta:.2f} "
                  f"buf={buf_n} mse={mse:.5f} wall={time.time() - t0:.1f}s", flush=True)

            if mse < best_mse:
                best_mse = mse
                torch.save({
                    "state_dict": student.state_dict(),
                    "proto_dim": encoder.emb_dim,
                    "proprio_dim": PROPRIO_DIM,
                    "act_dim": ACTION_DIM,
                    "cam_hw": [CAM_H, CAM_W],
                    "scene": args.scene_v2,
                    "mse": mse,
                }, out_dir / "student_best.pt")

        # ----------------------------------------- closed-loop student evaluation
        student.eval()
        obs = env.reset()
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
        with torch.no_grad():
            for _ in range(args.eval_steps):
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
                obs, _, dones, infos = env.step(s_act)
                for i, inf in enumerate(infos):
                    prog[i] = max(prog[i], inf["progress_m"])
                    errs[i].append(inf["comp_err_deg"])
                    if inf["hit_wall"]:
                        wall_hits += 1
                    if inf["tipped"]:
                        tips += 1
                    if dones[i]:
                        protos[i] = T._enroll_proto(env.lanes[i], encoder, dev)

        all_errs = np.concatenate([np.array(e) for e in errs])
        lane_means = np.array([np.mean(e) for e in errs])
        ev = {
            "num_envs": env.num_envs,
            "steps": args.eval_steps,
            "progress_mean_m": round(float(prog.mean()), 3),
            "progress_min_m": round(float(prog.min()), 3),
            "err_mean_deg": round(float(all_errs.mean()), 3),
            "err_median_deg": round(float(np.median(all_errs)), 3),
            "err_p95_deg": round(float(np.percentile(all_errs, 95)), 3),
            "worst_env_err_deg": round(float(lane_means.max()), 3),
            "wall_hit_steps": int(wall_hits),
            "tip_events": int(tips),
        }
        print(f"[STUDENT EVAL] {json.dumps(ev)}", flush=True)
        return {"config": vars(args), "rounds": rounds_log, "eval": ev}
    finally:
        V._STOP.set()
        try:
            env.close()
        except Exception as exc:  # noqa: BLE001
            print(f"[finetune] env.close() raised: {exc!r}", flush=True)
        V.HEARTBEAT.write_text(json.dumps({
            "finished": True, "elapsed_s": round(time.time() - t0, 1),
        }, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = run(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "student_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
