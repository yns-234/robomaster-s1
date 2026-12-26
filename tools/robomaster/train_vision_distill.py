#!/usr/bin/env python3
"""Distillation entry point for Batch 4b ``robomaster.vision_avoid``.

Trains the vision student (:class:`~tools.robomaster.vision_models.VisionActor`)
from the Batch-4a privileged teacher.  Two collection modes:

* ``bc`` -- behavior cloning on expert rollouts: the teacher picks every action,
  ``(camera RGB, teacher action)`` pairs go into a replay buffer, and the student
  regresses the teacher action by MSE.
* ``dagger`` -- DAgger-style online rollout: the student acts in the environment,
  the teacher labels the current privileged state, and the aggregated dataset
  trains the student the same way.

The stock PPO runner can later fine-tune the student (optional stage; the
4b ``rl_cfg.py`` already declares the CNN actor).  This script itself owns the
teacher loading, buffer, distillation loop, checkpoint saving and a first-pass
evaluation; it does not modify any 4a file.

Usage (repo root, in ``.venv-sim``):

    python tools/robomaster/train_vision_distill.py \
        --teacher-checkpoint "logs\\robomaster_s1\\robomaster.avoid\\2026-12-20_19-52-59\\model_150.pt" \
        --mode bc --num-envs 64 --iterations 200 \
        --out "exports/robomaster_vision_4b/distill"

CPU/static checks: see ``exports/robomaster_vision_4b/README.md``.  Real rollout
collection and rendering need the GPU (or a slow native CPU run); do not start
a long training while the 4a run occupies the GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

# Repository root on sys.path (defensive; entry points normally run from root).
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mjrl.checkpoint import newest_checkpoint
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.mdp.avoid import min_obstacle_clearance
from tasks.robomaster.common.scene_obstacles import (
    AVOID_CORRIDOR_HALF_WIDTH_M,
    AVOID_GOAL_X_M,
    AVOID_ROBOT_RADIUS_M,
    avoid_canonical_xy,
    avoid_obstacle_field_dicts,
    avoid_wall_field_dicts,
)
from tools.robomaster.vision_models import (
    STUDENT_ACTION_DIM,
    VisionActor,
    load_student_checkpoint,
    load_teacher_checkpoint,
    student_checkpoint_dict,
    teacher_forward,
)

TASK_ID = "robomaster.vision_avoid"
TEACHER_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1" / "robomaster.avoid"
DEFAULT_OUT = REPO_ROOT.parent / "exports" / "robomaster_vision_4b" / "distill"

TRAIN_EPISODE_LENGTH_S = 20.0


def _resolve_teacher_ckpt(raw: str | None) -> Path:
    if raw is None:
        ckpt = newest_checkpoint(TEACHER_LOG_ROOT)
        if ckpt is None:
            raise SystemExit(f"[distill] no 4a teacher checkpoint under {TEACHER_LOG_ROOT}")
        return ckpt
    path = Path(raw)
    if path.is_dir():
        ckpt = newest_checkpoint(path)
        if ckpt is None:
            raise SystemExit(f"[distill] no model_*.pt inside {path}")
        return ckpt
    if not path.is_file():
        raise SystemExit(f"[distill] teacher checkpoint does not exist: {path}")
    return path


class TransitionBuffer:
    """FIFO transition buffer storing ``(image, teacher_action)`` rows.

    Images are kept as float ``[3, H, W]`` tensors in [0, 1]; actions are the
    normalized chassis velocity commands the teacher emitted.
    """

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
        # FIFO eviction when over capacity.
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


def _make_env(num_envs: int, play: bool, play_random: bool, image_width: int, image_height: int, device: str):
    from mjlab.envs import ManagerBasedRlEnv
    import tasks

    env_cfg = tasks.load_env_cfg(
        TASK_ID,
        asset=S1_XML,
        play=play,
        task_args={
            "image_width": image_width,
            "image_height": image_height,
            "play_random": play_random,
        },
    )
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = TRAIN_EPISODE_LENGTH_S
    return ManagerBasedRlEnv(cfg=env_cfg, device=device)


def _wrap(env):
    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards

    skip_rewards(env)
    return RslRlVecEnvWrapper(env, clip_actions=None)


def _rollout_student(
    student: VisionActor,
    env,
    wrapped,
    record_trajectory: bool = False,
):
    """Run the student's first episode per env; return per-env records + trajectory.

    Mirrors ``tools/robomaster/eval_avoid.py`` outcome extraction: termination
    flags are read right after ``wrapped.step``; robot position / clearance /
    max |y| are snapshotted before the step.
    """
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
            }
            done_recorded[idx] = True

        reset_mask = env.reset_buf
        ep_steps[reset_mask] = 0
        ep_min_clear[reset_mask] = float("inf")
        ep_max_abs_y[reset_mask] = 0.0
        if bool(done_recorded.all()):
            break

    if not bool(done_recorded.all()):
        raise RuntimeError("[distill] not all environments finished within max_episode_length")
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
    }


def run_eval(student: VisionActor, args, device: str) -> dict:
    """Canonical + random-layout evaluation; return the summary payload."""
    # Canonical deterministic layout.
    env_c = _make_env(1, play=True, play_random=False, image_width=args.image_width,
                      image_height=args.image_height, device=device)
    try:
        wrapped_c = _wrap(env_c)
        rel_c, traj_c = _rollout_student(student, env_c, wrapped_c, record_trajectory=True)
        canonical = {
            **rel_c[0],
            "layout_xy": [[round(x, 3), round(y, 3)] for x, y in avoid_canonical_xy()],
            "obstacle_radii": [r["collision_radius"] for r in avoid_obstacle_field_dicts()],
            "trajectory_xy": traj_c,
        }
    finally:
        env_c.close()

    # Random layouts in parallel.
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
    p.add_argument("--teacher-checkpoint", default=None,
                   help="4a teacher model_*.pt (default: newest under the 4a log root)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    p.add_argument("--mode", choices=("bc", "dagger"), default="bc",
                   help="bc = expert-rollout behavior cloning; dagger = student-on-policy labeling")
    p.add_argument("--image-width", type=int, default=96)
    p.add_argument("--image-height", type=int, default=54)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--rollout-steps", type=int, default=24, help="collection steps per iteration")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs-per-iter", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--buffer-size", type=int, default=20000)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=20, help="eval every N iterations (0 = off)")
    p.add_argument("--save-interval", type=int, default=20)
    p.add_argument("--resume", default=None, help="student checkpoint to continue from")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="auto")
    p.add_argument("--device", default="auto")
    p.add_argument("--ppo-iterations", type=int, default=0,
                   help="reserved: optional PPO fine-tune iterations after distillation (see README)")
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
    print(f"[distill] teacher checkpoint {teacher_ckpt}")
    teacher = load_teacher_checkpoint(teacher_ckpt, device=device, obs_dim=27)

    # Student (optionally resumed from a prior student checkpoint).
    if args.resume is not None:
        student = load_student_checkpoint(args.resume, device=device)
        print(f"[distill] resumed student from {args.resume}")
    else:
        student = VisionActor(
            image_height=args.image_height,
            image_width=args.image_width,
            action_dim=STUDENT_ACTION_DIM,
        ).to(device)

    n_params = sum(p.numel() for p in student.parameters())
    print(f"[distill] student params={n_params} image={args.image_width}x{args.image_height}")

    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    buffer = TransitionBuffer(args.buffer_size, device=device)

    env = _make_env(args.num_envs, play=False, play_random=False,
                    image_width=args.image_width, image_height=args.image_height, device=device)
    wrapped = _wrap(env)

    args.out.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "schema": "robomaster_vision_distill/1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": TASK_ID,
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
        },
        "iterations": [],
    }

    obs, _ = wrapped.reset()
    best_success = -1.0

    for it in range(args.iterations):
        # ---- 1) collect transitions -------------------------------------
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
            buffer.add(actor_img, teacher_act)
            obs, _, _, _ = wrapped.step(student_act)

        # ---- 2) distillation update -------------------------------------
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
        print(f"[distill] iter {it + 1}/{args.iterations} buffer={len(buffer)} loss={mean_loss:.5f}")

        report["iterations"].append({"iter": it + 1, "loss": mean_loss, "buffer_size": len(buffer)})

        # ---- 3) periodic eval + checkpoint -------------------------------
        do_eval = args.eval_every > 0 and (it + 1) % args.eval_every == 0
        do_save = (it + 1) % args.save_interval == 0 or it == args.iterations - 1

        if do_eval:
            eval_payload = run_eval(student, args, device)
            random_success = eval_payload["random_layouts"]["success_rate"]
            print(f"[distill] eval random_success={random_success}")
            report["last_eval"] = eval_payload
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
                print(f"[distill] saved best student -> {best_path}")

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
            print(f"[distill] checkpoint -> {ckpt_path}")

    # Final report.
    report["best_random_success"] = best_success
    report_path = args.out / "distill_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[distill] wrote {report_path}")

    wrapped.close()
    env.close()

    if args.ppo_iterations > 0:
        # Reserved optional stage: continue with stock PPO over the CNN actor.
        # Wired through the 4b rl_cfg; see README "Optional PPO fine-tune".
        print(
            "[distill] NOTE: --ppo-iterations requested; the stock PPO runner "
            "fine-tune is launched via scripts/train.py --task robomaster.vision_avoid "
            "after this distillation run (see README)."
        )


if __name__ == "__main__":
    main()
