#!/usr/bin/env python3
"""Live clear-viewer for the v4 S1 Stage-B hard teacher rollout.

Builds the ``robomaster.vision_avoid_hard`` env (play, random layouts, 2 envs,
CPU), drives it with the saved low-dim teacher MLP, opens a real MuJoCo passive
viewer window, and every ~2 s saves its own offscreen frame to
``live/window_latest.png`` (no external window grab needed).

Deliberately tiny: CPU env, 1-2 envs, no training batch. It never kills another
process; it only opens its own viewer and renderer. If the primary build or the
GLFW window fails, it degrades to CPU / 1 env / offscreen-only and records an
incident.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TASK_ID = "robomaster.vision_avoid_hard"
TEACHER_OBS_DIM = 33
DEFAULT_TEACHER_CKPT = (
    REPO_ROOT
    / "logs"
    / "robomaster_s1_v2"
    / "robomaster.vision_avoid_hard"
    / "2026-12-20_20-55-06"
    / "model_799.pt"
)
EXPORTS = (Path(__file__).resolve().parents[2] / 'exports')
DEFAULT_OUT = EXPORTS / "robomaster_model_cad" / "previews" / "live"
INCIDENT_LOG = EXPORTS / "training_incident_log.md"


def _incident(msg: str) -> None:
    try:
        INCIDENT_LOG.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().isoformat(timespec="seconds")
        with INCIDENT_LOG.open("a", encoding="utf-8") as f:
            f.write(f"\n## {ts} [live_view_v4]\n\n- {msg}\n")
    except Exception:
        pass


def _atomic_write_png(path: Path, frame) -> None:
    import numpy as np
    from PIL import Image

    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    tmp = path.with_name(path.stem + ".png.tmp")
    Image.fromarray(arr.astype("uint8"), "RGB").save(tmp, format="PNG")
    # Windows may briefly lock the target while the dashboard/HTTP reader opens it;
    # retry instead of dropping the frame on a transient PermissionError.
    last_exc: Exception | None = None
    for attempt in range(15):
        try:
            tmp.replace(path)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.08 * (attempt + 1))
    if last_exc is not None:
        raise last_exc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-envs", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--teacher-ckpt", type=Path, default=DEFAULT_TEACHER_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--save-every", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--headless", action="store_true",
                    help="do not open the GLFW window; offscreen PNG only")
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="0 = run until stopped")
    args = ap.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_path = out_dir / "viewer_v4.pid"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    runtime_path = out_dir / "runtime_v4.json"

    print(f"[view] pid={os.getpid()} out={out_dir}", flush=True)
    print(f"[view] teacher={args.teacher_ckpt} envs={args.num_envs} "
          f"device={args.device}", flush=True)

    # Heavy imports are deferred so a missing dependency still writes an incident
    # instead of a bare traceback.
    import torch
    import mujoco
    import tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards
    from tasks.robomaster.vision_avoid_hard.constants import S1_ACTIVE_XML
    from tools.robomaster.vision_models import (
        load_teacher_checkpoint,
        teacher_forward,
    )

    device = torch.device(args.device)

    def build_env(num_envs: int, device_str: str):
        task_args = {
            "image_width": 96,
            "image_height": 54,
            "play_random": True,
            "vision_actor": False,
        }
        env_cfg = tasks.load_env_cfg(
            TASK_ID, asset=S1_ACTIVE_XML, play=True, task_args=task_args,
        )
        env_cfg.scene.num_envs = num_envs
        # Viewer-only spacing: keep the two envs close enough that both robots
        # fit one free-camera frame. Does not touch any training run.
        env_cfg.scene.env_spacing = 2.6
        env_cfg.episode_length_s = 60.0
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device_str)
        skip_rewards(env)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
        return env, wrapped

    env = wrapped = None
    teacher = None
    viewer = None
    renderer = None
    fallback_used = False
    try:
        try:
            env, wrapped = build_env(args.num_envs, str(device))
            teacher = load_teacher_checkpoint(
                args.teacher_ckpt, device=device, obs_dim=TEACHER_OBS_DIM
            )
            teacher.eval()
        except Exception as e:
            _incident(f"primary build failed: {e!r}; falling back to CPU/1 env")
            traceback.print_exc()
            fallback_used = True
            device = torch.device("cpu")
            env, wrapped = build_env(1, "cpu")
            teacher = load_teacher_checkpoint(
                args.teacher_ckpt, device=device, obs_dim=TEACHER_OBS_DIM
            )
            teacher.eval()

        num_envs = env.num_envs

        # ---- real passive viewer window (best effort) ----
        if not args.headless:
            try:
                from mjrl.viewer import live as live_mod

                orig_aim = live_mod.LiveViewer._aim_camera

                def _aim_camera(self, model):  # type: ignore[no-untyped-def]
                    try:
                        orig_aim(self, model)
                    except Exception:
                        pass
                    try:
                        cam = self._handle.cam
                        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                        origins = self._env_origins
                        if origins is not None and len(origins):
                            mid = origins.mean(axis=0)
                            look = [float(mid[0]) + 0.8, float(mid[1]),
                                    float(mid[2]) + 0.22]
                        else:
                            look = [0.8, 0.0, 0.22]
                        cam.lookat[:] = look
                        cam.distance = 4.5
                        cam.elevation = -30.0
                        cam.azimuth = 135.0
                    except Exception as exc:
                        print(f"[view] camera override failed: {exc!r}", flush=True)

                live_mod.LiveViewer._aim_camera = _aim_camera
                viewer = live_mod.LiveViewer(
                    env.sim, env_index=None, fps=30.0,
                    show_all_envs=True, env_origins=env.scene.env_origins,
                    show_ui=False,
                )
                print("[view] passive viewer window opened", flush=True)
            except Exception as e:
                _incident(f"viewer window failed to open: {e!r}; offscreen only")
                traceback.print_exc()
                viewer = None

        # ---- offscreen renderer (self-saved PNG) ----
        import numpy as np
        from mjlab.viewer.offscreen_renderer import OffscreenRenderer
        from mjlab.viewer.model_sync import VIEWER_MODEL_FIELDS, sync_model_fields
        from mjlab.viewer.viewer_config import ViewerConfig

        sim = env.sim
        physics = sim.mj_model
        rmodel = getattr(sim, "render_model", physics)

        class _Render(OffscreenRenderer):
            """Warp-aware offscreen renderer, mirroring mjrl's video recorder."""

            def __init__(self, cfg, scene):
                self._sim = sim
                self._geom_map = None
                if rmodel.ngeom != physics.ngeom:
                    ids = []
                    for i in range(physics.ngeom):
                        name = physics.geom(i).name
                        j = mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_GEOM, name)
                        if not name or j < 0:
                            raise ValueError(
                                "stripped geom mapping unavailable without names"
                            )
                        ids.append(j)
                    self._geom_map = np.asarray(ids)
                self._physics_model = physics
                super().__init__(rmodel, cfg, scene, sim.model, sim.expanded_fields)
                self._model.opt.disableflags |= int(
                    mujoco.mjtDisableBit.mjDSBL_CONTACT
                )

            def _sync_model_fields(self, env_idx):
                fields = self._sim.expanded_fields & VIEWER_MODEL_FIELDS
                if self._geom_map is None:
                    sync_model_fields(self._model, self._sim.model, fields, env_idx)
                    return
                for name in fields:
                    src = getattr(self._sim.model, name)[env_idx].cpu().numpy()
                    dst = getattr(self._model, name)
                    if not name.startswith("geom_"):
                        dst[:] = src.reshape(dst.shape)
                        continue
                    src = src.reshape(
                        (self._physics_model.ngeom, *dst.shape[1:])
                    )
                    if name == "geom_dataid":
                        src = src.copy()
                        for i in range(len(src)):
                            kind = int(self._physics_model.geom_type[i])
                            obj = {
                                int(mujoco.mjtGeom.mjGEOM_MESH): mujoco.mjtObj.mjOBJ_MESH,
                                int(mujoco.mjtGeom.mjGEOM_HFIELD): mujoco.mjtObj.mjOBJ_HFIELD,
                            }.get(kind)
                            if obj is not None:
                                asset = mujoco.mj_id2name(
                                    self._physics_model, obj, int(src[i])
                                )
                                mapped = mujoco.mj_name2id(
                                    self._model, obj, asset or ""
                                )
                                if mapped < 0:
                                    raise ValueError(
                                        "stripped geom asset not in render model"
                                    )
                                src[i] = mapped
                    dst[self._geom_map] = src

            def _sync_data_fields(self, data, env_idx):
                for name in ("ctrl", "act", "qfrc_applied", "xfrc_applied"):
                    if hasattr(data, name) and getattr(self._data, name).size:
                        dst = getattr(self._data, name)
                        dst[:] = getattr(data, name)[env_idx].cpu().numpy().reshape(
                            dst.shape
                        )
                if hasattr(data, "time"):
                    self._data.time = float(
                        data.time[env_idx].cpu().numpy().reshape(-1)[0]
                    )
                super()._sync_data_fields(data, env_idx)

        origins = env.scene.env_origins.detach().cpu().numpy()
        mid = origins.mean(axis=0)
        cfg = ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            width=args.width,
            height=args.height,
            env_idx=0,
            max_extra_envs=1,
            distance=4.0,
            elevation=-28.0,
            azimuth=135.0,
            lookat=(float(mid[0]) + 0.8, float(mid[1]), 0.25),
            geom_group=(1, 1, 1, 1, 1, 1),
        )
        renderer = _Render(cfg, env.scene)
        renderer.initialize()
        print("[view] offscreen renderer ready", flush=True)

        # ---- rollout loop ----
        obs, _ = wrapped.reset()
        steps = 0
        episodes = 0
        t0 = time.time()
        last_save = 0.0
        png_path = out_dir / "window_latest.png"
        print("[view] rollout loop start", flush=True)

        while True:
            if args.max_minutes and (time.time() - t0) > args.max_minutes * 60:
                print("[view] max minutes reached", flush=True)
                break
            # The GLFW window is best-effort: in a non-interactive session it may
            # report closed immediately. Never stop the offscreen rollout for it.
            running = getattr(viewer, "is_running", True) if viewer is not None else True
            window_alive = bool(running() if callable(running) else running)
            with torch.inference_mode():
                actions = teacher_forward(teacher, obs["teacher"])
            obs, _, dones, _ = wrapped.step(actions)
            steps += 1
            if dones is not None and hasattr(dones, "sum"):
                episodes += int(dones.sum().item())

            now = time.time()
            if now - last_save >= args.save_every:
                try:
                    renderer.update(env.sim.data)
                    # Track the primary robot base so it stays centered, not clipped.
                    # Base is x/y/yaw slide joints: qpos[0], qpos[1] are base x/y.
                    try:
                        d = renderer._data
                        renderer._cam.lookat[:] = [
                            float(d.qpos[0]), float(d.qpos[1]), 0.25,
                        ]
                    except Exception:
                        pass
                    frame = renderer.render()
                    _atomic_write_png(png_path, frame)
                    last_save = now
                    runtime = {
                        "updated": datetime.now(timezone.utc)
                        .astimezone()
                        .isoformat(timespec="seconds"),
                        "pid": os.getpid(),
                        "num_envs": int(num_envs),
                        "device": str(device),
                        "steps": steps,
                        "episodes": episodes,
                        "teacher_ckpt": str(args.teacher_ckpt),
                        "fallback_used": fallback_used,
                        "window_open": viewer is not None,
                        "window_alive": window_alive,
                        "png": str(png_path),
                    }
                    runtime_path.write_text(
                        json.dumps(runtime, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                except Exception as e:
                    _incident(f"frame save failed: {e!r}")
                    traceback.print_exc()
                    last_save = now  # avoid a hot retry loop
    except KeyboardInterrupt:
        print("[view] interrupted", flush=True)
        return 0
    except Exception as e:
        _incident(f"fatal: {e!r}")
        traceback.print_exc()
        return 1
    finally:
        for closer, name in ((renderer, "renderer"), (viewer, "viewer"), (env, "env")):
            if closer is None:
                continue
            try:
                if name == "renderer":
                    closer.close()
                elif name == "viewer":
                    closer.stop()
                else:
                    closer.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
