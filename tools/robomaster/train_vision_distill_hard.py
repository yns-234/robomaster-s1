#!/usr/bin/env python3
"""Stage-B vision-student distillation for ``robomaster.vision_avoid_hard``.

Trains the CNN vision student (:class:`~tools.robomaster.vision_models.VisionActor`)
from the Stage-B low-dim hard teacher.  Two collection modes, same contract as
the 4b distillation:

* ``bc`` -- expert rollout: the hard teacher picks every action,
  ``(camera RGB, teacher action)`` pairs enter the replay buffer, the student
  regresses the teacher action by MSE.
* ``dagger`` -- DAgger online rollout: the student acts, the teacher labels the
  privileged state; the aggregated dataset trains the student the same way.

This script owns teacher loading, buffer, distillation loop, checkpoints and a
first-pass evaluation.  It does not modify any 4a/4b file; all outputs go to the
Stage-B export directory.

Usage (repo root, in ``.venv-sim``):

    python tools/robomaster/train_vision_distill_hard.py \
        --teacher-checkpoint "logs/robomaster_s1/robomaster.vision_avoid_hard/<run>/model_700.pt" \
        --mode bc --num-envs 64 --iterations 250 \
        --out "exports/robomaster_vision_4c_hard/distill"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mjrl.checkpoint import newest_checkpoint
from tasks.robomaster.vision_avoid_hard.constants import S1_ACTIVE_XML, canonical_xy
from tasks.robomaster.vision_avoid_hard.mdp import min_obstacle_clearance
from tools.robomaster.vision_models import (
    STUDENT_ACTION_DIM,
    VisionActor,
    load_student_checkpoint,
    load_teacher_checkpoint,
    student_checkpoint_dict,
    teacher_forward,
)

TASK_ID = "robomaster.vision_avoid_hard"
TEACHER_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1_v2" / "robomaster.vision_avoid_hard"
DEFAULT_OUT = REPO_ROOT.parent / "exports" / "robomaster_vision_4c_hard" / "distill"

#: Hard teacher low-dim actor obs dim: 3 (ang vel) + 3*7 (obstacles) + 3 + 3 + 3.
TEACHER_OBS_DIM: int = 33
TRAIN_EPISODE_LENGTH_S: float = 30.0


def _resolve_teacher_ckpt(raw: str | None) -> Path:
    if raw is None:
        ckpt = newest_checkpoint(TEACHER_LOG_ROOT)
        if ckpt is None:
            raise SystemExit(f"[distill-hard] no hard teacher checkpoint under {TEACHER_LOG_ROOT}")
        return ckpt
    path = Path(raw)
    if path.is_dir():
        ckpt = newest_checkpoint(path)
        if ckpt is None:
            raise SystemExit(f"[distill-hard] no model_*.pt inside {path}")
        return ckpt
    if not path.is_file():
        raise SystemExit(f"[distill-hard] teacher checkpoint does not exist: {path}")
    return path


class TransitionBuffer:
    """FIFO buffer storing ``(image [3,H,W] in [0,1], teacher action)`` rows."""

    def __init__(self, capacity: int, device: str | torch.device) -> None:
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.images: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.images)

    def add(self, image: torch.Tensor, action: torch.Tensor) -> None:
        for i in range(image.shape[0]):
            self.images.append(image[i].detach().to(self.device))
            self.actions.append(action[i].detach().to(self.device))
        excess = len(self.images) - self.capacity
        if excess > 0:
            self.images = self.images[excess:]
            self.actions = self.actions[excess:]

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(self.images)
        idx = torch.randint(0, n, (min(batch_size, n),), device=self.device)
        images = torch.stack([self.images[int(i)] for i in idx.tolist()])
        actions = torch.stack([self.actions[int(i)] for i in idx.tolist()])
        return images, actions


def _make_env(num_envs: int, play: bool, play_random: bool, image_width: int,
              image_height: int, device: str, asset=None, drift=None):
    from mjlab.envs import ManagerBasedRlEnv
    import tasks
    from tasks.robomaster.vision_avoid_hard.vision_cfg import HardDriftCfg

    task_args = {
        "image_width": image_width,
        "image_height": image_height,
        "play_random": play_random,
        "vision_actor": True,
    }
    if drift is not None:
        task_args["drift"] = drift
    elif not play:
        # Training: keep the photometric / geometric / delay DR, but disable the
        # horizontal mirror augmentation.  The mirror is applied to the image
        # only while the teacher action label is NOT mirrored, which teaches the
        # student contradictory steering for 12 % of samples; random layouts
        # already flip the course side 50/50 so symmetry is still covered.
        task_args["drift"] = HardDriftCfg(enabled=True, mirror_prob=0.0)

    env_cfg = tasks.load_env_cfg(
        TASK_ID,
        asset=asset if asset is not None else S1_ACTIVE_XML,
        play=play,
        task_args=task_args,
    )
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = TRAIN_EPISODE_LENGTH_S
    return ManagerBasedRlEnv(cfg=env_cfg, device=device)


def _wrap(env):
    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards

    skip_rewards(env)
    return RslRlVecEnvWrapper(env, clip_actions=None)


def _rollout_student(student, env, wrapped, record_trajectory: bool = False):
    robot = env.scene["robot"]
    ix, iy, _ = (
        robot.joint_names.index("base_x"),
        robot.joint_names.index("base_y"),
        robot.joint_names.index("base_yaw"),
    )
    device = env.device
    n = env.num_envs
    max_steps = env.max_episode_length
    step_dt = float(env.step_dt)

    recorded = [None] * n
    done_recorded = torch.zeros(n, dtype=torch.bool, device=device)
    ep_steps = torch.zeros(n, dtype=torch.long, device=device)
    ep_min_clear = torch.full((n,), float("inf"), device=device)
    ep_max_abs_y = torch.zeros(n, device=device)
    ep_fwd_dist = torch.zeros(n, device=device)
    ep_fwd_vel = torch.zeros(n, device=device)
    trajectory: list[list[float]] = []

    obs, _ = wrapped.reset()
    for _ in range(max_steps):
        jp = robot.data.joint_pos
        origins = env.scene.env_origins
        x_now = (jp[:, ix] - origins[:, 0]).detach().clone()
        y_now = (jp[:, iy] - origins[:, 1]).detach().clone()
        clear_now = min_obstacle_clearance(env).detach()
        ep_min_clear = torch.minimum(ep_min_clear, clear_now)
        ep_max_abs_y = torch.maximum(ep_max_abs_y, y_now.abs())
        ep_steps += 1
        vx = robot.data.joint_vel[:, ix]
        ep_fwd_vel += vx.abs()
        if record_trajectory:
            trajectory.append([round(float(x_now[0]), 4), round(float(y_now[0]), 4)])

        with torch.inference_mode():
            actions = student.act(obs["actor"])
        obs, _, _, _ = wrapped.step(actions)

        goal_term = env.termination_manager.get_term("goal").clone()
        coll_term = env.termination_manager.get_term("collision").clone()
        oob_term = env.termination_manager.get_term("out_of_bounds").clone()
        timeout_buf = env.reset_time_outs.clone()
        just_done = env.reset_buf & (~done_recorded)

        for idx in just_done.nonzero(as_tuple=False).flatten().tolist():
            if bool(goal_term[idx]):
                outcome = "goal"
            elif bool(coll_term[idx]):
                outcome = "collision"
            elif bool(oob_term[idx]):
                outcome = "out_of_bounds"
            elif bool(timeout_buf[idx]):
                outcome = "timeout"
            else:
                outcome = "terminated_other"
            steps = int(ep_steps[idx].item())
            recorded[idx] = {
                "outcome": outcome,
                "success": outcome == "goal",
                "collision": outcome == "collision",
                "out_of_bounds": outcome == "out_of_bounds",
                "timeout": outcome == "timeout",
                "final_x": round(float(x_now[idx]), 4),
                "final_y": round(float(y_now[idx]), 4),
                "min_clearance": round(float(ep_min_clear[idx]), 4),
                "max_abs_y": round(float(ep_max_abs_y[idx]), 4),
                "steps": steps,
                "duration_s": round(steps * step_dt, 3),
                "mean_fwd_speed": round(float(ep_fwd_vel[idx] / max(steps, 1)), 4),
            }
            done_recorded[idx] = True

        reset_mask = env.reset_buf
        ep_steps[reset_mask] = 0
        ep_min_clear[reset_mask] = float("inf")
        ep_max_abs_y[reset_mask] = 0.0
        ep_fwd_vel[reset_mask] = 0.0
        if bool(done_recorded.all()):
            break

    if not bool(done_recorded.all()):
        raise RuntimeError("[distill-hard] not all environments finished within max_episode_length")
    return recorded, trajectory


def _summarise(records: list[dict]) -> dict:
    total = len(records)
    successes = [r for r in records if r["success"]]
    collisions = sum(1 for r in records if r["collision"])
    oobs = sum(1 for r in records if r["out_of_bounds"])
    timeouts = sum(1 for r in records if r["timeout"])
    return {
        "num_episodes": total,
        "success_count": len(successes),
        "collision_count": collisions,
        "out_of_bounds_count": oobs,
        "timeout_count": timeouts,
        "other_count": sum(1 for r in records if r["outcome"] == "terminated_other"),
        "success_rate": round(len(successes) / total, 4),
        "collision_rate": round(collisions / total, 4),
        "out_of_bounds_rate": round(oobs / total, 4),
        "timeout_rate": round(timeouts / total, 4),
        "mean_final_x": round(sum(r["final_x"] for r in records) / total, 4),
        "mean_min_clearance": round(sum(r["min_clearance"] for r in records) / total, 4),
        "mean_max_abs_y": round(sum(r["max_abs_y"] for r in records) / total, 4),
        "mean_steps": round(sum(r["steps"] for r in records) / total, 2),
        "mean_duration_s": round(sum(r["duration_s"] for r in records) / total, 3),
        "mean_fwd_speed": round(sum(r.get("mean_fwd_speed", 0.0) for r in records) / total, 4),
    }


def run_eval(student, args, device: str) -> dict:
    env_c = _make_env(1, play=True, play_random=False, image_width=args.image_width,
                      image_height=args.image_height, device=device)
    try:
        wrapped_c = _wrap(env_c)
        rel_c, traj_c = _rollout_student(student, env_c, wrapped_c, record_trajectory=True)
        canonical = {
            **rel_c[0],
            "layout_xy": [[round(x, 3), round(y, 3)] for x, y in canonical_xy()],
            "trajectory_xy": traj_c,
        }
    finally:
        env_c.close()

    env_r = _make_env(args.eval_episodes, play=True, play_random=True,
                      image_width=args.image_width, image_height=args.image_height, device=device)
    try:
        wrapped_r = _wrap(env_r)
        records_r, _ = _rollout_student(student, env_r, wrapped_r)
        random_summary = _summarise(records_r)
    finally:
        env_r.close()

    return {
        "canonical": canonical,
        "random_layouts": random_summary,
        "random_layouts_per_episode": records_r,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher-checkpoint", default=None)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--mode", choices=("bc", "dagger"), default="bc")
    p.add_argument("--image-width", type=int, default=96)
    p.add_argument("--image-height", type=int, default=54)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--iterations", type=int, default=250)
    p.add_argument("--rollout-steps", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs-per-iter", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--buffer-size", type=int, default=30000)
    p.add_argument("--eval-episodes", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--save-interval", type=int, default=20)
    p.add_argument("--resume", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="auto")
    p.add_argument("--device", default="auto")
    p.add_argument("--dagger-noise", type=float, default=0.0,
                   help="Gaussian noise std added to the student's executed action in dagger mode")
    p.add_argument("--lr-min-frac", type=float, default=0.1,
                   help="Cosine LR decays from --lr to --lr*frac over --iterations (0 disables)")
    p.add_argument("--max-minutes", type=float, default=0.0,
                   help="Wall-clock budget: stop gracefully (save + report) after this many minutes")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)

    from mjrl.backend.resolve import resolve
    from mjrl.backend.select import use_backend

    res = resolve(backend=args.backend, device=args.device, num_envs=args.num_envs, training=True)
    use_backend(res)
    device = res.device
    print(res.banner())

    teacher_ckpt = _resolve_teacher_ckpt(args.teacher_checkpoint).resolve()
    print(f"[distill-hard] teacher checkpoint {teacher_ckpt}")
    teacher = load_teacher_checkpoint(teacher_ckpt, device=device, obs_dim=TEACHER_OBS_DIM)

    if args.resume is not None:
        student = load_student_checkpoint(args.resume, device=device)
        print(f"[distill-hard] resumed student from {args.resume}")
        # keep the env rendering at the checkpoint's own resolution
        ck_w = int(getattr(student, "image_width", args.image_width))
        ck_h = int(getattr(student, "image_height", args.image_height))
        if (ck_w, ck_h) != (args.image_width, args.image_height):
            print(f"[distill-hard] resume: using checkpoint image size {ck_w}x{ck_h} "
                  f"(was {args.image_width}x{args.image_height})")
            args.image_width, args.image_height = ck_w, ck_h
    else:
        student = VisionActor(
            image_height=args.image_height,
            image_width=args.image_width,
            action_dim=STUDENT_ACTION_DIM,
        ).to(device)

    n_params = sum(p.numel() for p in student.parameters())
    print(f"[distill-hard] student params={n_params} image={args.image_width}x{args.image_height}")
    print(f"[distill-hard] asset={S1_ACTIVE_XML}")

    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    if args.lr_min_frac > 0.0 and args.iterations > 0:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(args.iterations, 1), eta_min=args.lr * args.lr_min_frac)
    else:
        scheduler = None
    buffer = TransitionBuffer(args.buffer_size, device=device)

    env = _make_env(args.num_envs, play=False, play_random=False,
                    image_width=args.image_width, image_height=args.image_height, device=device)
    wrapped = _wrap(env)

    args.out.mkdir(parents=True, exist_ok=True)
    journal_path = args.out / "journal.jsonl"
    t_start = time.time()
    report: dict = {
        "schema": "robomaster_vision_distill_hard/1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": TASK_ID,
        "asset": str(S1_ACTIVE_XML),
        "mode": args.mode,
        "teacher_checkpoint": str(teacher_ckpt),
        "config": {
            "image_width": args.image_width,
            "image_height": args.image_height,
            "num_envs": args.num_envs,
            "iterations": args.iterations,
            "rollout_steps": args.rollout_steps,
            "batch_size": args.batch_size,
            "epochs_per_iter": args.epochs_per_iter,
            "lr": args.lr,
            "buffer_size": args.buffer_size,
            "seed": args.seed,
            "teacher_obs_dim": TEACHER_OBS_DIM,
            "dagger_noise": args.dagger_noise,
            "lr_min_frac": args.lr_min_frac,
        },
        "iterations": [],
    }
    report_path = args.out / "distill_report.json"

    def _flush_report() -> None:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    obs, _ = wrapped.reset()
    best_success = float(report.get("best_random_success", -1.0)) if args.resume else -1.0

    # The teacher MLP head outputs saturated raw means (far outside the env's
    # normalized action envelope); after the action term's scale + clip those
    # magnitudes are discarded.  Store the label clamped to [-1, 1] so the MSE
    # operates in the conventional normalized-action space and does not waste
    # capacity fitting saturated magnitudes.  Execution still goes through the
    # same env scale/clip, so behaviour is unchanged at the boundary.
    def _label(act: torch.Tensor) -> torch.Tensor:
        return act.clamp(-1.0, 1.0)

    stopped_early = False
    for it in range(args.iterations):
        if args.max_minutes > 0 and (time.time() - t_start) / 60.0 > args.max_minutes:
            print(f"[distill-hard] time budget {args.max_minutes:.1f} min reached at iter {it}; stopping early")
            stopped_early = True
            break
        student.eval()
        for _ in range(args.rollout_steps):
            actor_img = obs["actor"]
            with torch.inference_mode():
                teacher_act = teacher_forward(teacher, obs["teacher"])
            if args.mode == "bc":
                # Expert rollout: teacher drives, student imitates off-policy.
                student_act = teacher_act
            else:
                # DAgger: student drives, teacher labels the current state.
                student_act = student(actor_img)
                if args.dagger_noise > 0.0:
                    student_act = student_act + torch.randn_like(student_act) * args.dagger_noise
            buffer.add(actor_img, _label(teacher_act))
            obs, _, _, _ = wrapped.step(student_act)

        student.train()
        epoch_losses: list[float] = []
        for _ in range(args.epochs_per_iter):
            if len(buffer) < args.batch_size:
                break
            images, target_actions = buffer.sample(args.batch_size)
            pred_actions = student(images)
            loss = F.mse_loss(pred_actions, target_actions)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        mean_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else float("nan")
        elapsed_min = (time.time() - t_start) / 60.0
        print(f"[distill-hard] iter {it + 1}/{args.iterations} buffer={len(buffer)} loss={mean_loss:.5f} "
              f"lr={optimizer.param_groups[0]['lr']:.2e} elapsed={elapsed_min:.1f}m", flush=True)
        entry = {"iter": it + 1, "loss": mean_loss, "buffer_size": len(buffer),
                 "elapsed_min": round(elapsed_min, 2),
                 "lr": optimizer.param_groups[0]["lr"]}
        report["iterations"].append(entry)
        with journal_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        if scheduler is not None:
            scheduler.step()

        do_eval = args.eval_every > 0 and (it + 1) % args.eval_every == 0
        do_save = (it + 1) % args.save_interval == 0 or it == args.iterations - 1

        if do_eval:
            eval_payload = run_eval(student, args, device)
            random_success = eval_payload["random_layouts"]["success_rate"]
            rs = eval_payload["random_layouts"]
            print(f"[distill-hard] eval iter {it + 1}: success={random_success} "
                  f"collision={rs['collision_rate']} oob={rs['out_of_bounds_rate']} "
                  f"timeout={rs['timeout_rate']} final_x={rs['mean_final_x']} "
                  f"canonical={eval_payload['canonical']['outcome']}", flush=True)
            report["last_eval"] = eval_payload
            report["best_random_success"] = max(best_success, random_success)
            if random_success >= best_success:
                best_success = random_success
                best_path = args.out / "student_best.pt"
                torch.save(
                    student_checkpoint_dict(
                        student,
                        image_width=args.image_width,
                        image_height=args.image_height,
                        action_dim=STUDENT_ACTION_DIM,
                        teacher_checkpoint=str(teacher_ckpt),
                        iteration=it + 1,
                    ),
                    best_path,
                )
                print(f"[distill-hard] saved best student -> {best_path}", flush=True)
            _flush_report()

        if do_save:
            ckpt_path = args.out / f"student_{it + 1}.pt"
            torch.save(
                student_checkpoint_dict(
                    student,
                    image_width=args.image_width,
                    image_height=args.image_height,
                    action_dim=STUDENT_ACTION_DIM,
                    teacher_checkpoint=str(teacher_ckpt),
                    iteration=it + 1,
                ),
                ckpt_path,
            )
            print(f"[distill-hard] checkpoint -> {ckpt_path}", flush=True)
            _flush_report()

    report["best_random_success"] = best_success
    report["stopped_early"] = stopped_early
    _flush_report()
    print(f"[distill-hard] wrote {report_path}")

    wrapped.close()
    env.close()


if __name__ == "__main__":
    main()
