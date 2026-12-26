"""Real-physics PPO teacher + DAgger vision student trainer for RoboMaster S1 v5.

Usage:
  1) Train privileged teacher PPO (fast, no rendering):
     python tools/robomaster/world_track_phys/train_phys_rl.py --mode teacher --scene 1 --iters 80 --num-envs 20
  2) Distill deployable vision student via DAgger (uint8 CPU RAM buffer):
     python tools/robomaster/world_track_phys/train_phys_rl.py --mode distill --scene 1 --rounds 6 \
         --teacher-ckpt <teacher_best.pt> --encoder-ckpt <encoder.pt>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT))
_WT_DIR = REPO_ROOT / "tools" / "robomaster" / "world_track"
if str(_WT_DIR) not in sys.path:
    sys.path.insert(0, str(_WT_DIR))

from phys_models import PhysTeacherActorCritic, PhysVisionStudent  # noqa: E402
from phys_rl_env import (  # noqa: E402
    ACTION_DIM,
    CAM_H,
    CAM_W,
    PROPRIO_DIM,
    TEACHER_OBS_DIM,
    PhysTrackVecEnv,
)
from wt_encoder import AppearanceEncoder, crop_resize  # noqa: E402
from phys_visual_dr import VisualDR, VisualDRConfig, SensorDR, SensorDRConfig  # noqa: E402
from motor_model import MotorConfig  # noqa: E402
from camera_model import CameraConfig  # noqa: E402


def _make_env(args, render_camera: bool):
    """Build the vec env: v1 corridor (PhysTrackVecEnv) or v2 complex terrain (SceneV2VecEnv).

    v2 is an additive layer (phys_scenes_v2); importing it lazily keeps v1 training free of
    any v2 dependency. Both expose .lanes/.num_envs/.reset()/.step()/.close().
    """
    motor = MotorConfig(enable=True) if args.motor_dr else None
    camera = CameraConfig(enable=True) if args.camera_dr else None
    if args.scenes_v2:
        from phys_scenes_v2 import SceneV2VecEnv  # noqa: E402
        return SceneV2VecEnv(scene_id=args.scene_v2, num_envs=args.num_envs, seed=args.seed,
                             render_camera=render_camera, motor=motor, camera=camera)
    return PhysTrackVecEnv(scene_id=args.scene, num_envs=args.num_envs, seed=args.seed,
                           render_camera=render_camera, motor=motor, camera=camera)

DEFAULT_OUT = (Path(__file__).resolve().parents[3].joinpath('exports', 'robomaster_world_track_phys'))
DEFAULT_ENC = (Path(__file__).resolve().parents[3].joinpath('exports', 'robomaster_world_track', 'appearance_encoder', 'encoder.pt'))


def evaluate_teacher(env: PhysTrackVecEnv, ac: PhysTeacherActorCritic, dev: torch.device, steps: int = 200) -> dict:
    ac.eval()
    obs = env.reset()
    prog = np.zeros(env.num_envs, dtype=np.float64)
    errs: list[list[float]] = [[] for _ in range(env.num_envs)]
    wall_hits = 0
    tips = 0
    with torch.no_grad():
        for _ in range(steps):
            o_t = torch.from_numpy(obs).to(dev)
            act = ac.act_deterministic(o_t).cpu().numpy()
            obs, _, _, infos = env.step(act)
            for i, inf in enumerate(infos):
                prog[i] = max(prog[i], inf["progress_m"])
                errs[i].append(inf["comp_err_deg"])
                if inf["hit_wall"]:
                    wall_hits += 1
                if inf["tipped"]:
                    tips += 1
    lane_means = np.array([np.mean(e) for e in errs], dtype=np.float64)
    all_errs = np.concatenate([np.array(e) for e in errs])
    return {
        "num_envs": env.num_envs,
        "steps": steps,
        "progress_mean_m": round(float(prog.mean()), 3),
        "progress_min_m": round(float(prog.min()), 3),
        "err_mean_deg": round(float(all_errs.mean()), 3),
        "err_median_deg": round(float(np.median(all_errs)), 3),
        "err_p95_deg": round(float(np.percentile(all_errs, 95)), 3),
        "worst_env_err_deg": round(float(lane_means.max()), 3),
        "wall_hit_steps": int(wall_hits),
        "tip_events": int(tips),
    }


def train_teacher(args) -> None:
    out = Path(args.out) / f"teacher_s{args.scene}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    env = _make_env(args, render_camera=False)
    ac = PhysTeacherActorCritic(TEACHER_OBS_DIM, ACTION_DIM).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)

    n = env.num_envs
    T = args.horizon
    gamma, lam = 0.99, 0.95
    best_score = -1e9
    history = []
    obs = env.reset()
    t0 = time.time()

    for it in range(1, args.iters + 1):
        ac.train()
        buf_obs = np.zeros((T, n, TEACHER_OBS_DIM), dtype=np.float32)
        buf_act = np.zeros((T, n, ACTION_DIM), dtype=np.float32)
        buf_logp = np.zeros((T, n), dtype=np.float32)
        buf_rew = np.zeros((T, n), dtype=np.float32)
        buf_done = np.zeros((T, n), dtype=np.float32)
        buf_val = np.zeros((T, n), dtype=np.float32)

        for t in range(T):
            o_t = torch.from_numpy(obs).to(dev)
            ac.obs_norm.update(o_t)
            with torch.no_grad():
                a_t, lp_t, _, v_t = ac.get_action_and_value(o_t)
            a_np = a_t.cpu().numpy()
            next_obs, rew, done, _ = env.step(a_np)
            buf_obs[t] = obs
            buf_act[t] = a_np
            buf_logp[t] = lp_t.cpu().numpy()
            buf_rew[t] = rew
            buf_done[t] = done.astype(np.float32)
            buf_val[t] = v_t.cpu().numpy()
            obs = next_obs

        with torch.no_grad():
            _, _, _, last_val_t = ac.get_action_and_value(torch.from_numpy(obs).to(dev))
            last_val = last_val_t.cpu().numpy()

        adv = np.zeros((T, n), dtype=np.float32)
        gae = np.zeros((n,), dtype=np.float32)
        for t in reversed(range(T)):
            next_nonterm = 1.0 - buf_done[t]
            next_v = last_val if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * next_v * next_nonterm - buf_val[t]
            gae = delta + gamma * lam * next_nonterm * gae
            adv[t] = gae
        ret = adv + buf_val

        b_obs = torch.from_numpy(buf_obs.reshape(-1, TEACHER_OBS_DIM)).to(dev)
        b_act = torch.from_numpy(buf_act.reshape(-1, ACTION_DIM)).to(dev)
        b_lp = torch.from_numpy(buf_logp.reshape(-1)).to(dev)
        b_adv = torch.from_numpy(adv.reshape(-1)).to(dev)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = torch.from_numpy(ret.reshape(-1)).to(dev)

        N = b_obs.shape[0]
        mb = min(args.minibatch, N)
        idx = np.arange(N)
        for _ in range(args.epochs):
            np.random.shuffle(idx)
            for s in range(0, N, mb):
                bi = idx[s:s + mb]
                _, new_lp, ent, new_v = ac.get_action_and_value(b_obs[bi], b_act[bi])
                ratio = (new_lp - b_lp[bi]).exp()
                pg1 = -b_adv[bi] * ratio
                pg2 = -b_adv[bi] * ratio.clamp(0.8, 1.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * (new_v - b_ret[bi]).pow(2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.005 * ent.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()

        mean_rew = float(buf_rew.mean())
        history.append({"iter": it, "mean_step_reward": round(mean_rew, 4), "wall_s": round(time.time() - t0, 1)})
        if it % max(1, args.iters // 8) == 0 or it == 1 or it == args.iters:
            print(f"[PPO] iter {it:3d}/{args.iters} mean_rew={mean_rew:+.4f} wall={time.time() - t0:.1f}s", flush=True)
        if mean_rew > best_score:
            best_score = mean_rew
            torch.save({"state_dict": ac.state_dict(), "obs_dim": TEACHER_OBS_DIM, "act_dim": ACTION_DIM,
                        "scene": args.scene, "iter": it, "mean_step_reward": mean_rew}, out / "teacher_best.pt")

    # Final 20-env evaluation using best checkpoint.
    ckpt = torch.load(out / "teacher_best.pt", map_location=dev, weights_only=False)
    ac.load_state_dict(ckpt["state_dict"])
    ev = evaluate_teacher(env, ac, dev, steps=args.eval_steps)
    report = {"scene": args.scene, "train_history": history, "eval_best": ev, "best_step_reward": round(best_score, 4)}
    (out / "teacher_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[TEACHER EVAL] {json.dumps(ev)}")
    env.close()


def _enroll_proto(lane, encoder: AppearanceEncoder, dev: torch.device) -> np.ndarray:
    """Compute target embedding prototype z* from a clean onboard RGB view."""
    img = lane.render_rgb()
    crop = crop_resize(img, CAM_W * 0.5, CAM_H * 0.5, 24.0)
    x = torch.from_numpy(crop.transpose(2, 0, 1)).unsqueeze(0).to(dev, dtype=torch.float32) / 255.0
    with torch.no_grad():
        emb = encoder(x)[0].cpu().numpy()
    return emb.astype(np.float32)


def train_distill(args) -> None:
    out = Path(args.out) / f"student_s{args.scene}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    t_ckpt = torch.load(args.teacher_ckpt, map_location=dev, weights_only=False)
    teacher = PhysTeacherActorCritic(TEACHER_OBS_DIM, ACTION_DIM).to(dev)
    teacher.load_state_dict(t_ckpt["state_dict"])
    teacher.eval()

    e_ckpt = torch.load(args.encoder_ckpt, map_location=dev, weights_only=False)
    encoder = AppearanceEncoder(emb_dim=int(e_ckpt.get("emb_dim", 32))).to(dev)
    encoder.load_state_dict(e_ckpt["state_dict"])
    encoder.eval()

    student = PhysVisionStudent(proto_dim=encoder.emb_dim, proprio_dim=PROPRIO_DIM, act_dim=ACTION_DIM).to(dev)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)

    env = _make_env(args, render_camera=True)
    # Optional domain randomization (additive; off by default). Teacher stays the clean
    # privileged expert; the student learns from realistically degraded vision + proprio.
    vdr = VisualDR(VisualDRConfig(enable=True), seed=args.seed + 7) if args.visual_dr else None
    sdrs = ([SensorDR(SensorDRConfig(enable=True), seed=args.seed + 100 + i)
             for i in range(env.num_envs)] if args.sensor_dr else None)
    ep_params = [vdr.sample_episode() for _ in env.lanes] if vdr else None

    def _restore_lights(model):
        model.light_diffuse[:] = 0.9
        model.light_ambient[:] = 0.12
        model.light_dir[:] = [0.0, 0.0, -1.0]

    def render_ln(i):
        ln = env.lanes[i]
        return vdr.render(ln, ep_params[i]) if vdr else ln.render_rgb()

    def prop_ln(i):
        p = env.lanes[i].proprio_obs()
        return sdrs[i].apply(p) if sdrs else p

    def resample(i):
        if vdr:
            ep_params[i] = vdr.sample_episode()
        if sdrs:
            sdrs[i].reset_episode()

    # Keep replay buffer in CPU RAM as uint8 (protects 8 GB VRAM).
    max_buf = args.buffer_size
    buf_img = np.zeros((max_buf, 3, CAM_H, CAM_W), dtype=np.uint8)
    buf_proto = np.zeros((max_buf, encoder.emb_dim), dtype=np.float32)
    buf_prop = np.zeros((max_buf, PROPRIO_DIM), dtype=np.float32)
    buf_act = np.zeros((max_buf, ACTION_DIM), dtype=np.float32)
    buf_n = 0
    buf_ptr = 0

    best_mse = 1e9
    rounds_log = []
    t0 = time.time()

    for rnd in range(1, args.rounds + 1):
        beta = max(0.0, 1.0 - (rnd - 1) / max(1, args.rounds - 1))  # DAgger mixing schedule
        obs = env.reset()
        if vdr:
            for ln in env.lanes:
                _restore_lights(ln.model)
        protos = [_enroll_proto(ln, encoder, dev) for ln in env.lanes]
        for i in range(env.num_envs):
            resample(i)
        for _ in range(args.collect_steps):
            imgs_u8 = np.stack([render_ln(i).transpose(2, 0, 1) for i in range(env.num_envs)], axis=0)
            props = np.stack([prop_ln(i) for i in range(env.num_envs)], axis=0)
            p_arr = np.stack(protos, axis=0)
            with torch.no_grad():
                t_act = teacher.act_deterministic(torch.from_numpy(obs).to(dev)).cpu().numpy()
                s_act = student(
                    torch.from_numpy(imgs_u8).to(dev, dtype=torch.float32) / 255.0,
                    torch.from_numpy(p_arr).to(dev),
                    torch.from_numpy(props).to(dev),
                ).cpu().numpy()
            for i in range(env.num_envs):
                buf_img[buf_ptr] = imgs_u8[i]
                buf_proto[buf_ptr] = p_arr[i]
                buf_prop[buf_ptr] = props[i]
                buf_act[buf_ptr] = t_act[i]
                buf_ptr = (buf_ptr + 1) % max_buf
                buf_n = min(max_buf, buf_n + 1)
            mix = beta * t_act + (1.0 - beta) * s_act
            obs, _, dones, _ = env.step(mix)
            for i, d in enumerate(dones):
                if d:
                    if vdr:
                        _restore_lights(env.lanes[i].model)
                    protos[i] = _enroll_proto(env.lanes[i], encoder, dev)
                    resample(i)

        student.train()
        losses = []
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
        rounds_log.append({"round": rnd, "beta": round(beta, 2), "buffer": buf_n, "mse": round(mse, 5)})
        print(f"[DAgger] round {rnd}/{args.rounds} beta={beta:.2f} buf={buf_n} mse={mse:.5f} wall={time.time() - t0:.1f}s", flush=True)
        if mse < best_mse:
            best_mse = mse
            torch.save({"state_dict": student.state_dict(), "proto_dim": encoder.emb_dim,
                        "proprio_dim": PROPRIO_DIM, "act_dim": ACTION_DIM,
                        "cam_hw": [CAM_H, CAM_W], "scene": args.scene, "mse": mse}, out / "student_best.pt")

    # Closed-loop student evaluation across all N independent physical lanes.
    student.eval()
    obs = env.reset()
    if vdr:
        for ln in env.lanes:
            _restore_lights(ln.model)
    protos = [_enroll_proto(ln, encoder, dev) for ln in env.lanes]
    for i in range(env.num_envs):
        resample(i)
    prog = np.zeros(env.num_envs, dtype=np.float64)
    errs: list[list[float]] = [[] for _ in range(env.num_envs)]
    tips = 0
    wall_hits = 0
    with torch.no_grad():
        for _ in range(args.eval_steps):
            imgs_u8 = np.stack([render_ln(i).transpose(2, 0, 1) for i in range(env.num_envs)], axis=0)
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
                    protos[i] = _enroll_proto(env.lanes[i], encoder, dev)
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
    (out / "student_report.json").write_text(json.dumps({"rounds": rounds_log, "eval": ev}, indent=2), encoding="utf-8")
    print(f"[STUDENT EVAL] {json.dumps(ev)}")
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("teacher", "distill"), required=True)
    ap.add_argument("--scene", type=int, default=1)
    ap.add_argument("--num-envs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    # Teacher PPO args
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-steps", type=int, default=180)
    # DAgger args
    ap.add_argument("--teacher-ckpt", default="")
    ap.add_argument("--encoder-ckpt", default=str(DEFAULT_ENC))
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--collect-steps", type=int, default=40)
    ap.add_argument("--train-steps", type=int, default=80)
    ap.add_argument("--buffer-size", type=int, default=10000)
    ap.add_argument("--visual-dr", action="store_true", help="photometric+lighting+sky DR on student vision")
    ap.add_argument("--sensor-dr", action="store_true", help="encoder quant/IMU bias/tilt noise/delay on proprio")
    ap.add_argument("--motor-dr", action="store_true", help="realistic wheel-motor lag/droop/deadzone + per-episode DR")
    ap.add_argument("--camera-dr", action="store_true", help="lens distortion/rolling shutter/frame latency on vision")
    ap.add_argument("--scenes-v2", action="store_true", help="train/eval on v2 complex terrain (hfield/stairs/trench/gravel + movers)")
    ap.add_argument("--scene-v2", type=int, default=1, help="v2 scene id 1..7 when --scenes-v2")
    args = ap.parse_args()
    if args.mode == "teacher":
        train_teacher(args)
    else:
        if not args.teacher_ckpt:
            args.teacher_ckpt = str(Path(args.out) / f"teacher_s{args.scene}" / "teacher_best.pt")
        train_distill(args)


if __name__ == "__main__":
    main()
