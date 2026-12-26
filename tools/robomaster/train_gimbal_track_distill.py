#!/usr/bin/env python3
"""Stage C distillation: vision (+gimbal encoder) student imitates the privileged teacher.

Environment ``robomaster.gimbal_track`` exposes:
  * ``actor``   -- on-board camera RGB (student visual input, 160x90 by default);
  * ``proprio`` -- 2-d normalised gimbal joint angles (yaw, pitch) from the
                   encoders -- available on the real S1; required because the
                   camera is mounted *on* the gimbal (the image only gives the
                   target's relative bearing, not the absolute pointing angle);
  * ``teacher`` -- privileged low-dim gimbal state (teacher input).

Two collection modes:
  * ``bc``     -- teacher drives with optional Gaussian action jitter
                  (``--explore-std``) so the target appears off-centre in the
                  image while the label is still the exact teacher action;
  * ``dagger`` -- the student drives (optionally with ``--dagger-noise``) and
                  the teacher labels the visited states; mixes with the FIFO
                  buffer data (BC + DAgger states).

The student regresses the teacher's 2-axis absolute gimbal action by MSE.
Periodic in-process evaluation (``--eval-every``) uses the same protocol as
``eval_gimbal_track.py`` (play=True, random targets, 20 s episodes, raw render);
``student_best.pt`` is saved whenever the mean composite tracking error improves.

Usage:
    python tools/robomaster/train_gimbal_track_distill.py \
        --teacher-checkpoint logs/.../teacher_best.pt --mode bc --iterations 120
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from tensordict import TensorDict

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mjrl.viewer.live import LiveViewer
from rsl_rl.models import MLPModel
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.mdp.gimbal import PITCH_CTRL, YAW_CTRL, angle_error
from tools.robomaster.vision_models import (
    VisionActor,
    load_student_checkpoint,
    student_checkpoint_dict,
)

TASK_ID = "robomaster.gimbal_track"
TEACHER_OBS_DIM = 10
ACTION_DIM = 2
DEG = 180.0 / math.pi
INVIEW_YAW_DEG = 40.0
INVIEW_PITCH_DEG = 25.0
GATE_DEG = 3.0
DEFAULT_OUT = REPO_ROOT.parent / "exports" / "robomaster_gimbal_track" / "distill"


class OffsetDisplayLiveViewer(LiveViewer):
    """LiveViewer with display-only offsets for local-frame environment copies.

    Stage C writes robot/target state in each robot's local frame, so all 32
    environments share one world origin and would render on top of each other.
    Shift the copied geoms of the 19 other displayed envs into a neat grid in
    the desktop scene only; simulation state and training math are untouched.
    """

    def _draw_other_envs(self, frame) -> None:
        import mujoco
        import numpy as np

        assert self._handle is not None and self._scratch is not None
        scn = self._handle.user_scn
        scn.ngeom = 0
        origins = self._env_origins
        base = origins[self._env_index] if origins is not None else None
        for row in range(1, len(frame.qpos)):
            env_i = self._draw_order[row - 1]
            self._scratch.qpos[:] = frame.qpos[row]
            self._scratch.qvel[:] = frame.qvel[row]
            mujoco.mj_forward(self._model, self._scratch)
            before = int(scn.ngeom)
            mujoco.mjv_addGeoms(
                self._model, self._scratch, self._vopt, self._pert, self._catmask, scn,
            )
            if origins is not None and len(origins) == self._sim.num_envs:
                off = np.asarray(origins[env_i], dtype=np.float64) - np.asarray(base, dtype=np.float64)
                for gi in range(before, int(scn.ngeom)):
                    scn.geoms[gi].pos[:] += off


def build_teacher(obs_dim: int, action_dim: int, device: str) -> MLPModel:
    obs = TensorDict({"teacher": torch.zeros(1, obs_dim)})
    obs_groups = {"teacher": ("teacher",)}
    dist = {
        "class_name": "GaussianDistribution",
        "init_std": 0.1,
        "std_type": "scalar",
        "std_range": (0.03, 0.30),
    }
    model = MLPModel(
        obs, obs_groups, "teacher", action_dim,
        hidden_dims=[128, 128, 64], activation="elu",
        obs_normalization=True, distribution_cfg=dist,
    )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_teacher(path: str | Path, device: str) -> MLPModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("actor_state_dict")
    if state is None:
        raise KeyError(f"teacher checkpoint {path} has no actor_state_dict")
    teacher = build_teacher(TEACHER_OBS_DIM, ACTION_DIM, device)
    teacher.load_state_dict(state, strict=True)
    return teacher


def teacher_forward(teacher: MLPModel, low_dim: torch.Tensor) -> torch.Tensor:
    return teacher(TensorDict({"teacher": low_dim}), stochastic_output=False)


class TransitionBuffer:
    """FIFO buffer of (image, proprio, teacher action)."""

    def __init__(self, capacity: int, device: str):
        self.capacity = capacity
        self.device = torch.device(device)
        self.images: list[torch.Tensor] = []
        self.proprios: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []
        self.keypoints: list[torch.Tensor] = []
        self.kp_valid: list[torch.Tensor] = []
        self.has_kp = False

    def __len__(self) -> int:
        return len(self.images)

    def add(self, image: torch.Tensor, proprio: torch.Tensor, action: torch.Tensor,
            keypoint: torch.Tensor | None = None, kp_valid: torch.Tensor | None = None) -> None:
        # Images are kept as uint8 on the device (4x smaller than float32):
        # 20k x 3 x 126 x 224 float32 would be 6.8 GB and thrash an 8 GB GPU.
        im8 = (image.detach().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        for i in range(image.shape[0]):
            # Frames stay in host RAM (3.4 GB for 20k x 6ch x 126 x 224 uint8)
            # and are moved to the GPU per mini-batch in sample(); keeping them
            # on an 8 GB card next to the 32-env sim + teacher would OOM.
            self.images.append(im8[i].cpu())
            self.proprios.append(proprio[i].detach().to(self.device))
            self.actions.append(action[i].detach().to(self.device))
            if keypoint is not None:
                self.keypoints.append(keypoint[i].detach().to(self.device))
                self.kp_valid.append((kp_valid[i].detach().to(self.device) if kp_valid is not None
                                      else torch.tensor(True, device=self.device)))
        if keypoint is not None:
            self.has_kp = True
        excess = len(self.images) - self.capacity
        if excess > 0:
            self.images = self.images[excess:]
            self.proprios = self.proprios[excess:]
            self.actions = self.actions[excess:]
            if self.keypoints:
                self.keypoints = self.keypoints[excess:]
                self.kp_valid = self.kp_valid[excess:]

    def sample(self, batch_size: int):
        n = len(self.images)
        idx = torch.randint(0, n, (min(batch_size, n),), device=self.device)
        images = torch.stack([self.images[int(i)] for i in idx.tolist()]).float().div_(255.0).to(self.device)
        proprios = torch.stack([self.proprios[int(i)] for i in idx.tolist()])
        actions = torch.stack([self.actions[int(i)] for i in idx.tolist()])
        if self.has_kp and len(self.keypoints) == n:
            kp = torch.stack([self.keypoints[int(i)] for i in idx.tolist()])
            kpv = torch.stack([self.kp_valid[int(i)] for i in idx.tolist()]).float()
            return images, proprios, actions, kp, kpv
        return images, proprios, actions, None, None


def _ball_pixel_labels(env, width: int, height: int):
    """True projected ball centre in normalized image coords (ex, ey in [-1, 1]).

    ex runs left(-1) -> right(+1), ey top(-1) -> bottom(+1): the same convention
    as the spatial-softmax grid in VisionActor.  Returns (kp [N,2] float32
    numpy, valid [N] bool numpy) or (None, None) when the env has no camera /
    target body.  Used as an auxiliary keypoint loss only (not at eval time).
    """
    import numpy as np
    m = env.sim.mj_model
    cam_ids = [i for i in range(m.ncam) if "front" in m.camera(i).name]
    tgt_ids = [i for i in range(m.nbody) if "target" in m.body(i).name.lower()]
    if not cam_ids or not tgt_ids:
        return None, None
    ci, ti = cam_ids[0], tgt_ids[0]
    d = env.sim.data
    np_ = lambda x: (x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x))
    camp = np_(d.cam_xpos)[:, ci].reshape(-1, 3).astype(np.float64)
    camr = np_(d.cam_xmat)[:, ci].reshape(-1, 3, 3).astype(np.float64)
    bp = np_(d.xpos)[:, ti].reshape(-1, 3).astype(np.float64)
    v = bp - camp
    u = np.einsum("nji,nj->ni", camr, v)  # camera-frame vector (R^T v)
    depth = -u[:, 2]                       # MuJoCo cameras look along -z
    f = (height / 2.0) / math.tan(math.radians(float(m.cam_fovy[ci])) / 2.0)
    px = width / 2.0 + f * u[:, 0] / np.maximum(depth, 1e-6)
    py = height / 2.0 - f * u[:, 1] / np.maximum(depth, 1e-6)
    ex = (px - width / 2.0) / (width / 2.0)
    ey = (py - height / 2.0) / (height / 2.0)
    valid = (depth > 0.05) & (np.abs(ex) <= 1.0) & (np.abs(ey) <= 1.0)
    kp = np.stack([np.clip(ex, -1.0, 1.0), np.clip(ey, -1.0, 1.0)], 1).astype(np.float32)
    return kp, valid


def _make_env(num_envs: int, image_width: int, image_height: int, device: str,
              play: bool, episode_length_s: float | None = 12.0):
    from mjlab.envs import ManagerBasedRlEnv
    import tasks

    env_cfg = tasks.load_env_cfg(
        TASK_ID, asset=S1_XML, play=play,
        task_args={"play_random": True, "vision_actor": True,
                   "image_width": image_width, "image_height": image_height},
    )
    env_cfg.scene.num_envs = num_envs
    if episode_length_s is not None:
        env_cfg.episode_length_s = episode_length_s
    return ManagerBasedRlEnv(cfg=env_cfg, device=device)


def _wrap(env):
    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards

    skip_rewards(env)
    return RslRlVecEnvWrapper(env, clip_actions=None)


def _proprio(obs) -> torch.Tensor | None:
    try:
        if "proprio" in obs.keys():
            return obs["proprio"]
    except Exception:
        pass
    return None


def _clip_proprio(prop: torch.Tensor | None, student) -> torch.Tensor | None:
    """Keep only the first ``student.proprio_dim`` channels of the env proprio.

    The env now exposes 6 channels [pos_yaw, pos_pitch, vel_yaw, vel_pitch,
    last_action_yaw, last_action_pitch]; checkpoints trained with
    proprio_dim=2/4 keep using the leading channels they expect.
    """
    if prop is None:
        return None
    d = int(getattr(student, "proprio_dim", 0) or 0)
    if d and prop.shape[-1] > d:
        return prop[..., :d]
    return prop


def _frame_stack_input(img: torch.Tensor, history: list, frame_stack: int) -> torch.Tensor:
    """Stack the current frame with the last (frame_stack-1) frames -> [cur, prev, ...].

    At episode start (history shorter than needed) the missing frames are
    padded with the current frame, i.e. a zero-motion prior.
    """
    if frame_stack <= 1:
        return img
    k = frame_stack - 1
    tail = history[-k:]
    parts = [img] + [tail[i] for i in range(len(tail) - 1, -1, -1)]
    while len(parts) < frame_stack:
        parts.append(img)
    return torch.cat(parts, dim=1)


def _push_history(history: list, img: torch.Tensor, frame_stack: int) -> None:
    """Remember the frame just consumed (clone: obs buffers may be reused)."""
    if frame_stack <= 1:
        return
    history.append(img.detach().clone())
    k = frame_stack - 1
    if len(history) > k:
        del history[: len(history) - k]


def run_eval(student, args, device: str, n_episodes: int | None = None) -> dict:
    """In-process evaluation identical to eval_gimbal_track.py (play=True, 20 s, 64 eps)."""
    n = n_episodes or args.eval_episodes
    env = _make_env(n, args.image_width, args.image_height, device, play=True,
                    episode_length_s=None)
    wrapped = _wrap(env)
    try:
        robot = env.scene["robot"]
        iy = robot.joint_names.index("gimbal_yaw")
        ip = robot.joint_names.index("gimbal_pitch")
        obs, _ = wrapped.reset()
        max_len = int(env.max_episode_length)
        _fs = int(getattr(student, "frame_stack", 1) or 1)
        _hist: list[torch.Tensor] = []
        ey_all, ep_all, comp_all = [], [], []
        inv, gate, over = [], [], []
        jy, jp_ = [], []
        for _ in range(max_len):
            with torch.inference_mode():
                _img_now = obs["actor"]
                act = student.act(_frame_stack_input(_img_now, _hist, _fs), _clip_proprio(_proprio(obs), student))
            jpos = robot.data.joint_pos
            ey = angle_error(env._track_target_yaw, jpos[:, iy]) * DEG
            ep = angle_error(env._track_target_pitch, jpos[:, ip]) * DEG
            ey_all.append(ey); ep_all.append(ep)
            comp_all.append(torch.sqrt(ey ** 2 + ep ** 2))
            inv.append(((ey.abs() <= INVIEW_YAW_DEG) & (ep.abs() <= INVIEW_PITCH_DEG)).float())
            gate.append(((ey.abs() <= GATE_DEG) & (ep.abs() <= GATE_DEG)).float())
            over.append((
                (jpos[:, iy] < YAW_CTRL[0]) | (jpos[:, iy] > YAW_CTRL[1]) |
                (jpos[:, ip] < PITCH_CTRL[0]) | (jpos[:, ip] > PITCH_CTRL[1])
            ).float())
            jy.append(jpos[:, iy] * DEG); jp_.append(jpos[:, ip] * DEG)
            obs, _, _, _ = wrapped.step(act)
            _push_history(_hist, _img_now, _fs)
        Ey = torch.stack(ey_all); Ep = torch.stack(ep_all); Cp = torch.stack(comp_all)
        tail0 = int(math.ceil(0.8 * max_len))
        tail = torch.sqrt(Ey[tail0:] ** 2 + Ep[tail0:] ** 2)
        return {
            "episodes": n, "steps_per_episode": max_len,
            "mean_composite_deg": float(Cp.mean()),
            "median_composite_deg": float(Cp.median()),
            "p95_composite_deg": float(torch.quantile(Cp.flatten(), 0.95)),
            "mean_yaw_deg": float(Ey.abs().mean()),
            "mean_pitch_deg": float(Ep.abs().mean()),
            "tail_mean_composite_deg": float(tail.mean()),
            "in_view_ratio": float(torch.cat(inv).mean()),
            "gate_3deg_ratio": float(torch.cat(gate).mean()),
            "over_limit_rate": float(torch.cat(over).mean()),
            "joint_range_deg": {
                "yaw": [float(torch.cat(jy).min()), float(torch.cat(jy).max())],
                "pitch": [float(torch.cat(jp_).min()), float(torch.cat(jp_).max())],
            },
        }
    finally:
        wrapped.close(); env.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-checkpoint", required=True)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--mode", choices=("bc", "dagger"), default="bc")
    p.add_argument("--image-width", type=int, default=224)
    p.add_argument("--image-height", type=int, default=126)
    p.add_argument("--kp-weight", type=float, default=0.0,
                   help="auxiliary spatial-softmax keypoint MSE against the projected ball centre")
    p.add_argument("--spatial-softmax", type=int, default=1,
                   help="1 = spatial-softmax keypoint head (expected pixel coords -> MLP)")
    p.add_argument("--residual-proprio", type=int, default=1,
                   help="1 = predict residual on top of the normalised gimbal encoder reading")
    p.add_argument("--proprio-dim", type=int, default=2,
                   help="0 = camera only (unobservable absolute yaw), 2 = camera + gimbal encoders (default)")
    p.add_argument("--frame-stack", type=int, default=1,
                   help="number of consecutive camera frames stacked on the channel axis "
                        "(1 = single frame, 2 = [current, previous] -> the CNN can estimate the "
                        "target's bearing rate and lead it like the teacher)")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--rollout-steps", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs-per-iter", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min-frac", type=float, default=0.1)
    p.add_argument("--buffer-size", type=int, default=20000)
    p.add_argument("--eval-episodes", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--save-interval", type=int, default=20)
    p.add_argument("--resume", default=None)
    p.add_argument("--explore-std", type=float, default=0.0,
                   help="bc: Gaussian jitter added to the executed teacher action (label unchanged)")
    p.add_argument("--dagger-noise", type=float, default=0.0)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no-live-viewer", action="store_true",
                   help="disable the real MuJoCo desktop window (not recommended)")
    p.add_argument("--viewer-fps", type=float, default=30.0)
    p.add_argument("--viewer-env", type=int, default=0)
    p.add_argument("--viewer-env-num", type=int, default=20,
                   help="how many training environments the window draws in a separated grid (default 20)")
    return p.parse_args(argv)


def _expand_student_proprio(student: VisionActor, target_dim: int, device: str) -> VisionActor:
    """Warm-start a student with a wider proprio vector (zero-init new columns).

    Existing head input columns keep their learned weights, so the initial
    policy is functionally unchanged until the new channels (last_action) are
    trained.  Used only when resuming an older 4-D checkpoint into the 6-D
    v6-act student.
    """
    old_dim = int(student.proprio_dim)
    target_dim = int(target_dim)
    if target_dim <= old_dim:
        return student
    new_student = VisionActor(
        image_height=int(student.image_height),
        image_width=int(student.image_width),
        action_dim=int(student.action_dim),
        latent_dim=int(student.encoder.latent_dim),
        proprio_dim=target_dim,
        residual_proprio=bool(student.residual_proprio),
        spatial_softmax=bool(student.spatial_softmax),
    ).to(device)
    old_sd = student.state_dict()
    new_sd = new_student.state_dict()
    with torch.no_grad():
        for key, value in old_sd.items():
            if key == "head.0.weight":
                expanded = torch.zeros_like(new_sd[key])
                expanded[:, : value.shape[1]] = value
                new_sd[key] = expanded
            elif key in new_sd and new_sd[key].shape == value.shape:
                new_sd[key] = value
            else:
                raise RuntimeError(
                    f"cannot expand proprio checkpoint tensor {key}: {tuple(value.shape)}"
                )
    new_student.load_state_dict(new_sd)
    new_student.to(device)
    new_student.eval()
    print(
        f"[distill] expanded student proprio {old_dim} -> {target_dim}; "
        "new last_action head columns zero-initialised"
    )
    return new_student


def _expand_student_frames(student, target_frames: int, device: str):
    """Warm-start a single-frame student as a frame-stacked one.

    The leading 3 input channels of the first conv layer keep the old weights
    (the current frame); the extra history channels are zero-initialised, so
    the initial policy is functionally identical to the single-frame
    checkpoint until the new channels are trained.
    """
    old_fs = int(getattr(student, "frame_stack", 1) or 1)
    target_frames = int(target_frames)
    if target_frames <= old_fs:
        return student
    new_student = VisionActor(
        image_height=int(student.image_height),
        image_width=int(student.image_width),
        action_dim=int(student.action_dim),
        latent_dim=int(student.encoder.latent_dim),
        proprio_dim=int(student.proprio_dim),
        residual_proprio=bool(student.residual_proprio),
        spatial_softmax=bool(student.spatial_softmax),
        frame_stack=target_frames,
    ).to(device)
    old_sd = student.state_dict()
    new_sd = new_student.state_dict()
    with torch.no_grad():
        for key, value in old_sd.items():
            if key == "encoder.conv.0.weight":
                expanded = torch.zeros_like(new_sd[key])
                expanded[:, : value.shape[1]] = value
                new_sd[key] = expanded
            elif key in new_sd and new_sd[key].shape == value.shape:
                new_sd[key] = value
            else:
                raise RuntimeError(
                    f"cannot expand frame-stack checkpoint tensor {key}: {tuple(value.shape)}"
                )
    new_student.load_state_dict(new_sd)
    new_student.to(device)
    new_student.eval()
    print(
        f"[distill] expanded student frame_stack {old_fs} -> {target_frames}; "
        "history channels zero-initialised (current frame channels keep old weights)"
    )
    return new_student


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    t_start = time.time()

    teacher = load_teacher(args.teacher_checkpoint, args.device)
    if args.resume is not None:
        student = load_student_checkpoint(args.resume, device=args.device)
        ck_w = int(getattr(student, "image_width", args.image_width))
        ck_h = int(getattr(student, "image_height", args.image_height))
        if (ck_w, ck_h) != (args.image_width, args.image_height):
            print(f"[distill] resume: using checkpoint image size {ck_w}x{ck_h}")
            args.image_width, args.image_height = ck_w, ck_h
        if int(args.proprio_dim) > int(student.proprio_dim):
            student = _expand_student_proprio(student, int(args.proprio_dim), args.device)
        if int(args.frame_stack) > int(getattr(student, "frame_stack", 1) or 1):
            student = _expand_student_frames(student, int(args.frame_stack), args.device)
        print(f"[distill] resumed student from {args.resume} (proprio_dim={student.proprio_dim}, "
              f"frame_stack={int(getattr(student, 'frame_stack', 1) or 1)})")
    else:
        student = VisionActor(
            image_height=args.image_height, image_width=args.image_width,
            action_dim=ACTION_DIM, proprio_dim=args.proprio_dim,
            residual_proprio=bool(args.residual_proprio),
            spatial_softmax=bool(args.spatial_softmax),
            frame_stack=int(args.frame_stack),
        ).to(args.device)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"[distill] mode={args.mode} student params={n_params} image={args.image_width}x{args.image_height} "
          f"proprio_dim={student.proprio_dim} residual={student.residual_proprio} spatial_softmax={student.spatial_softmax} asset={S1_XML}")

    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    if args.lr_min_frac > 0.0 and args.iterations > 0:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(args.iterations, 1), eta_min=args.lr * args.lr_min_frac)
    else:
        sched = None
    buffer = TransitionBuffer(args.buffer_size, args.device)

    env = _make_env(args.num_envs, args.image_width, args.image_height, args.device, play=False)
    wrapped = _wrap(env)

    viewer = None
    if not args.no_live_viewer:
        import numpy as np

        try:
            n_draw = max(1, min(int(args.viewer_env_num), int(args.num_envs)))
            grid_cols = min(5, n_draw)
            grid_rows = int(math.ceil(n_draw / grid_cols))
            sx, sy = 2.2, 1.45
            display_origins = np.full((args.num_envs, 3), 1.0e4, dtype=np.float32)
            for i in range(n_draw):
                r, c = divmod(i, grid_cols)
                display_origins[i] = (float(r) * sx, float(c) * sy, 0.0)
            center = np.array(
                [((grid_rows - 1) * sx) / 2.0, ((grid_cols - 1) * sy) / 2.0, 0.18],
                dtype=np.float64,
            )
            viewer = OffsetDisplayLiveViewer(
                env.sim,
                env_index=0,
                fps=args.viewer_fps,
                env_origins=display_origins,
                max_draw_envs=n_draw,
                show_ui=False,
            ).start()
        except Exception as e:  # noqa: BLE001
            wrapped.close()
            env.close()
            raise RuntimeError(
                "real MuJoCo viewer failed to open; refusing hidden training: "
                f"{type(e).__name__}: {e}"
            ) from e
        if not viewer.is_running:
            viewer.stop()
            wrapped.close()
            env.close()
            raise RuntimeError(
                "real MuJoCo viewer opened but is not running; refusing hidden training"
            )
        try:
            import mujoco

            cam = viewer._handle.cam
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = center
            cam.distance = max(
                9.0, float(np.hypot(grid_rows * sx, grid_cols * sy)) * 1.12
            )
            cam.azimuth = 135.0
            cam.elevation = -36.0
        except Exception as e:  # noqa: BLE001
            viewer.stop()
            wrapped.close()
            env.close()
            raise RuntimeError(f"failed to frame the real MuJoCo training camera: {e}") from e
        print(
            f"[distill-live] REAL MuJoCo training window opened pid={__import__('os').getpid()} "
            f"drawn={n_draw}/{args.num_envs} grid={grid_rows}x{grid_cols} spacing={sx}x{sy} "
            f"camera_dist={float(cam.distance):.2f} lookat=({center[0]:.2f},{center[1]:.2f})",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    journal_path = args.out / "journal.jsonl"
    report: dict = {
        "schema": "robomaster_gimbal_track_distill/2",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": TASK_ID,
        "asset": str(S1_XML),
        "mode": args.mode,
        "teacher_checkpoint": str(args.teacher_checkpoint),
        "config": {
            "image_width": args.image_width, "image_height": args.image_height,
            "proprio_dim": int(student.proprio_dim), "residual_proprio": bool(student.residual_proprio), "spatial_softmax": bool(student.spatial_softmax),
            "frame_stack": int(getattr(student, "frame_stack", 1) or 1),
            "num_envs": args.num_envs, "iterations": args.iterations,
            "rollout_steps": args.rollout_steps, "batch_size": args.batch_size,
            "epochs_per_iter": args.epochs_per_iter, "lr": args.lr,
            "lr_min_frac": args.lr_min_frac,
            "buffer_size": args.buffer_size, "seed": args.seed,
            "explore_std": args.explore_std, "dagger_noise": args.dagger_noise, "kp_weight": args.kp_weight,
        },
        "iterations": [],
    }
    report_path = args.out / "distill_report.json"

    def _flush():
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    best_comp = float(report.get("best_mean_composite_deg", 1e9)) if args.resume else 1e9
    obs, _ = wrapped.reset()
    stopped_early = False
    _fs = int(getattr(student, "frame_stack", 1) or 1)
    _hist: list[torch.Tensor] = []

    for it in range(args.iterations):
        if viewer is not None and not viewer.is_running:
            raise RuntimeError(
                "real MuJoCo live viewer window closed; stopping training instead of running hidden"
            )
        if args.max_minutes > 0 and (time.time() - t_start) / 60.0 > args.max_minutes:
            print(f"[distill] time budget {args.max_minutes:.1f} min reached at iter {it}; stopping early")
            stopped_early = True
            break
        teacher.eval(); student.eval()
        for _ in range(args.rollout_steps):
            with torch.inference_mode():
                teacher_act = teacher_forward(teacher, obs["teacher"])
                prop = _clip_proprio(_proprio(obs), student)
                _img_now = obs["actor"]
                img_in = _frame_stack_input(_img_now, _hist, _fs)
                if args.mode == "bc":
                    step_act = teacher_act
                    if args.explore_std > 0.0:
                        step_act = step_act + torch.randn_like(step_act) * args.explore_std
                else:
                    step_act = student(img_in, prop)
                    if args.dagger_noise > 0.0:
                        step_act = step_act + torch.randn_like(step_act) * args.dagger_noise
            kp = kpv = None
            if args.kp_weight > 0.0 and bool(getattr(student, "spatial_softmax", False)):
                kp_np, valid_np = _ball_pixel_labels(env, args.image_width, args.image_height)
                if kp_np is not None:
                    kp = torch.from_numpy(kp_np).to(obs["actor"].device)
                    kpv = torch.from_numpy(valid_np).to(obs["actor"].device)
            buffer.add(img_in, prop, teacher_act, kp, kpv)
            obs, _, _, _ = wrapped.step(step_act)
            _push_history(_hist, _img_now, _fs)

        student.train()
        losses = []
        for _ in range(args.epochs_per_iter):
            if len(buffer) < args.batch_size:
                break
            images, proprios, target, kp_b, kpv_b = buffer.sample(args.batch_size)
            pred = student(images, proprios)
            loss = F.mse_loss(pred, target)
            if args.kp_weight > 0.0 and kp_b is not None and getattr(student, "last_keypoint", None) is not None:
                m = kpv_b > 0.5
                if bool(m.any()):
                    loss = loss + args.kp_weight * F.mse_loss(student.last_keypoint[m], kp_b[m])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = sum(losses) / len(losses) if losses else float("nan")
        elapsed = (time.time() - t_start) / 60.0
        print(f"[distill] iter {it+1}/{args.iterations} buffer={len(buffer)} loss={mean_loss:.5f} "
              f"lr={opt.param_groups[0]['lr']:.2e} elapsed={elapsed:.1f}m", flush=True)
        entry = {"iter": it + 1, "loss": mean_loss, "buffer_size": len(buffer),
                 "elapsed_min": round(elapsed, 2), "lr": opt.param_groups[0]["lr"]}
        report["iterations"].append(entry)
        with journal_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        if sched is not None:
            sched.step()

        do_eval = args.eval_every > 0 and (it + 1) % args.eval_every == 0
        do_save = (it + 1) % args.save_interval == 0 or it == args.iterations - 1

        if do_eval:
            ev = run_eval(student, args, args.device)
            print(f"[distill] eval iter {it+1}: mean_comp={ev['mean_composite_deg']:.3f}deg "
                  f"tail={ev['tail_mean_composite_deg']:.3f} in_view={ev['in_view_ratio']:.3f} "
                  f"gate3={ev['gate_3deg_ratio']:.3f} overlap={ev['over_limit_rate']:.4f}", flush=True)
            report["last_eval"] = ev
            if ev["mean_composite_deg"] < best_comp:
                best_comp = ev["mean_composite_deg"]
                best_path = args.out / "student_best.pt"
                torch.save(student_checkpoint_dict(
                    student, image_width=args.image_width, image_height=args.image_height,
                    action_dim=ACTION_DIM, teacher_checkpoint=str(args.teacher_checkpoint),
                    iteration=it + 1,
                ), best_path)
                print(f"[distill] saved best student -> {best_path} (comp={best_comp:.3f}deg)", flush=True)
            report["best_mean_composite_deg"] = best_comp
            _flush()

        if do_save:
            ckpt = args.out / f"student_{it + 1}.pt"
            torch.save(student_checkpoint_dict(
                student, image_width=args.image_width, image_height=args.image_height,
                action_dim=ACTION_DIM, teacher_checkpoint=str(args.teacher_checkpoint),
                iteration=it + 1,
            ), ckpt)
            print(f"[distill] checkpoint -> {ckpt}", flush=True)
            _flush()

    report["best_mean_composite_deg"] = best_comp
    report["stopped_early"] = stopped_early
    _flush()
    print(f"[distill] wrote {report_path}")
    if viewer is not None:
        viewer.stop()
    wrapped.close(); env.close()


if __name__ == "__main__":
    main()

