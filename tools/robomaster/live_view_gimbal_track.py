#!/usr/bin/env python3
"""Live Stage-C viewer: real moving-target gimbal tracking (v4 CAD + best student).

Runs `robomaster.gimbal_track` in play mode with the best v4-vel student
checkpoint, renders the MuJoCo scene offscreen, overlays live tracking telemetry
and the on-board camera frame, writes ``scene_latest.png``/``status.json`` and
serves an MJPEG page at http://127.0.0.1:8766/ for the desktop browser.

This is an inference-only replay/demo of the real environment + policy. It
never trains, never writes checkpoints and never touches training logs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPORTS = (Path(__file__).resolve().parents[2] / 'exports')
DEFAULT_CKPT = EXPORTS / "robomaster_gimbal_track" / "distill_v4_vel_round28" / "student_best.pt"
DEFAULT_OUT = EXPORTS / "robomaster_gimbal_track" / "live_view"
TASK_ID = "robomaster.gimbal_track"
DEG = 180.0 / math.pi
INVIEW_YAW_DEG = 40.0
INVIEW_PITCH_DEG = 25.0
GATE_DEG = 3.0
FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"


class Hub:
    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.seq = 0
        self.status: dict = {}

    def publish(self, jpeg: bytes, status: dict) -> None:
        with self.cond:
            self.jpeg = jpeg
            self.seq += 1
            self.status = status
            self.cond.notify_all()

    def wait_next(self, after: int, timeout: float = 5.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != after and self.jpeg is not None, timeout)
            return self.seq, self.jpeg, self.status


HUB = Hub()


def _serve(port: int) -> None:
    page = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>RoboMaster S1 · Stage C Gimbal Track Live</title>
<style>html,body{margin:0;background:#070d16;color:#dbeafe;font-family:Segoe UI,Microsoft YaHei,sans-serif;overflow:hidden}
#wrap{width:100vw;height:100vh;display:flex;align-items:center;justify-content:center}
img{max-width:100vw;max-height:100vh;object-fit:contain;box-shadow:0 0 40px #000}</style></head>
<body><div id="wrap"><img id="v" src="/stream" alt="Stage C live tracking"></div>
<script>setInterval(()=>{const i=document.getElementById('v');if(i.naturalWidth===0){i.src='/stream?t='+Date.now();}},3000);</script>
</body></html>"""
    page = page.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/") and not self.path.startswith(("/stream", "/status")):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return
            if self.path.startswith("/status"):
                with HUB.cond:
                    body = json.dumps(HUB.status, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/stream"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = -1
                try:
                    while True:
                        seq, jpeg, _ = HUB.wait_next(seq, timeout=5.0)
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                        self.wfile.write(jpeg + b"\r\n")
                        self.wfile.flush()
                except Exception:
                    return
            self.send_error(404)

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True, name="live-view-http").start()
    print(f"[live-track] browser page: http://127.0.0.1:{port}/", flush=True)


def _font(size: int, bold: bool = False):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, size)
    except Exception:
        return ImageFont.load_default()


def _rr(draw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _compose(scene, cam_rgb, tele: dict, hist: deque, ckpt_label: str, shot_time: str):
    import numpy as np
    from PIL import Image, ImageDraw

    W, H = 1280, 760
    canvas = Image.new("RGB", (W, H), (7, 13, 22))
    d = ImageDraw.Draw(canvas)
    # header
    d.rectangle([0, 0, W, 74], fill=(10, 20, 34))
    d.rectangle([0, 72, W, 74], fill=(34, 211, 238))
    d.text((24, 12), "RoboMaster S1 · 阶段 C 移动标靶云台跟踪", font=_font(25, True), fill=(240, 249, 255))
    d.text((24, 46), "实时场景回放（真实 MuJoCo 环境 + v4 CAD 模型 + 最佳 VisionActor 学生策略）", font=_font(14), fill=(148, 197, 222))
    d.rounded_rectangle([1010, 20, 1256, 52], 8, fill=(127, 29, 29), outline=(248, 113, 113))
    d.text((1024, 27), "LIVE 推理回放 · 训练已停止", font=_font(14, True), fill=(254, 226, 226))

    # main 3D view (840x630)
    main = Image.fromarray(np.asarray(scene, dtype=np.uint8)[:, :, :3]).resize((840, 630), Image.LANCZOS)
    canvas.paste(main, (20, 92))
    d.rectangle([19, 91, 860, 722], outline=(38, 63, 88), width=1)
    d.rounded_rectangle([34, 106, 366, 146], 8, fill=(4, 15, 27), outline=(34, 211, 238))
    d.text((46, 115), "第三人称场景 · 小车 / 云台 / 橙色移动靶球", font=_font(15, True), fill=(207, 250, 254))

    # sidebar
    x0, sw = 880, 380
    d.rounded_rectangle([x0, 92, x0 + sw, 356], 10, fill=(12, 23, 39), outline=(38, 63, 88))
    d.text((x0 + 14, 104), "机载相机画面（学生策略输入 224×126）", font=_font(14, True), fill=(165, 243, 252))
    cam = Image.fromarray(np.asarray(cam_rgb, dtype=np.uint8)[:, :, :3]).resize((350, 197), Image.LANCZOS)
    canvas.paste(cam, (x0 + 15, 132))
    d.rectangle([x0 + 14, 131, x0 + 365, 329], outline=(56, 189, 248), width=1)
    d.text((x0 + 15, 336), "橙球在画面中的位置 = 视觉网络输入", font=_font(12), fill=(125, 164, 190))

    # metrics
    comp = float(tele["composite"])
    col = (74, 222, 128) if tele["gate"] else ((251, 191, 36) if comp <= 8 else (248, 113, 113))
    d.rounded_rectangle([x0, 370, x0 + sw, 594], 10, fill=(12, 23, 39), outline=(38, 63, 88))
    d.text((x0 + 14, 382), "当前跟踪误差（学生策略实时）", font=_font(14, True), fill=(148, 197, 222))
    d.text((x0 + 14, 406), f"{comp:5.2f}°", font=_font(44, True), fill=col)
    d.text((x0 + 232, 432), "composite 误差", font=_font(13), fill=(148, 163, 184))
    d.text((x0 + 232, 450), "目标阈值 ≤ 4.0°", font=_font(13), fill=(100, 116, 139))

    items = [
        ("yaw 误差", f"{tele['yaw']:+.2f}°"),
        ("pitch 误差", f"{tele['pitch']:+.2f}°"),
        ("in-view", f"{'是' if tele['inview'] else '否'}"),
        ("3° gate", f"{'命中' if tele['gate'] else '未命中'}"),
    ]
    yy = 498
    for i, (k, v) in enumerate(items):
        colx = x0 + 16 + (i % 2) * 178
        rowy = yy + (i // 2) * 42
        d.text((colx, rowy), k, font=_font(12), fill=(125, 164, 190))
        d.text((colx + 78, rowy - 3), v, font=_font(16, True), fill=(226, 232, 240))

    # sparkline + meta
    d.rounded_rectangle([x0, 608, x0 + sw, 722], 10, fill=(12, 23, 39), outline=(38, 63, 88))
    d.text((x0 + 14, 618), "composite 误差曲线（近 180 帧，°）", font=_font(12, True), fill=(148, 197, 222))
    if len(hist) > 1:
        pts = list(hist)
        mx = max(6.0, max(pts) * 1.15)
        gx0, gy0, gw, gh = x0 + 14, 640, 350, 62
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], outline=(30, 48, 70))
        for frac in (0.25, 0.5, 0.75):
            d.line([gx0, gy0 + int(gh * frac), gx0 + gw, gy0 + int(gh * frac)], fill=(22, 36, 54))
        xy = []
        for i, v in enumerate(pts):
            px = gx0 + int(gw * i / max(len(pts) - 1, 1))
            py = gy0 + gh - int(max(0.0, min(v, mx)) / mx * (gh - 2))
            xy.append((px, py))
        d.line(xy, fill=(34, 211, 238), width=2)

    # footer bar
    d.rectangle([0, 734, W, H], fill=(8, 16, 28))
    d.text((20, 741), f"checkpoint: {ckpt_label}  ·  episode {tele['episode']} · step {tele['step']}/{tele['max_steps']} · episode mean {tele['ep_mean']:.2f}° · gate3 {tele['ep_gate'] * 100:.1f}%  ·  {shot_time}",
           font=_font(12), fill=(148, 163, 184))
    return canvas


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--no-server", action="store_true")
    args = ap.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_path = out_dir / "live_view_gimbal_track.pid"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    png_path = out_dir / "scene_latest.png"
    status_path = out_dir / "status.json"
    err_path = out_dir / "live_view_gimbal_track.err"
    print(f"[live-track] pid={os.getpid()} ckpt={args.checkpoint} out={out_dir}", flush=True)

    if not args.no_server:
        _serve(args.port)

    import numpy as np
    import torch
    import mujoco
    import tasks
    from PIL import Image
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from mjlab.viewer.model_sync import VIEWER_MODEL_FIELDS, sync_model_fields
    from mjlab.viewer.viewer_config import ViewerConfig
    from tasks.robomaster.common.assets import S1_XML
    from tasks.robomaster.common.mdp.gimbal import angle_error
    from tools.robomaster.vision_models import load_student_checkpoint

    device = torch.device(args.device)
    env_cfg = tasks.load_env_cfg(
        TASK_ID, asset=S1_XML, play=True,
        task_args={"play_random": True, "vision_actor": True,
                   "image_width": 224, "image_height": 126},
    )
    env_cfg.scene.num_envs = 1
    env_cfg.scene.env_spacing = 4.0
    env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device))
    skip_rewards(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
    student = load_student_checkpoint(str(args.checkpoint), device=str(device))
    student.eval()

    robot = env.scene["robot"]
    iy = robot.joint_names.index("gimbal_yaw")
    ip = robot.joint_names.index("gimbal_pitch")

    sim = env.sim
    physics = sim.mj_model
    rmodel = getattr(sim, "render_model", physics)

    class _Render(OffscreenRenderer):
        def __init__(self, cfg, scene):
            self._sim = sim
            self._geom_map = None
            if rmodel.ngeom != physics.ngeom:
                ids = []
                for i in range(physics.ngeom):
                    name = physics.geom(i).name
                    j = mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_GEOM, name)
                    if not name or j < 0:
                        raise ValueError("stripped geom mapping unavailable without names")
                    ids.append(j)
                self._geom_map = np.asarray(ids)
            self._physics_model = physics
            super().__init__(rmodel, cfg, scene, sim.model, sim.expanded_fields)
            self._model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)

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
                src = src.reshape((self._physics_model.ngeom, *dst.shape[1:]))
                if name == "geom_dataid":
                    src = src.copy()
                    for i in range(len(src)):
                        kind = int(self._physics_model.geom_type[i])
                        obj = {
                            int(mujoco.mjtGeom.mjGEOM_MESH): mujoco.mjtObj.mjOBJ_MESH,
                            int(mujoco.mjtGeom.mjGEOM_HFIELD): mujoco.mjtObj.mjOBJ_HFIELD,
                        }.get(kind)
                        if obj is not None:
                            asset = mujoco.mj_id2name(self._physics_model, obj, int(src[i]))
                            mapped = mujoco.mj_name2id(self._model, obj, asset or "")
                            if mapped < 0:
                                raise ValueError("stripped geom asset not in render model")
                            src[i] = mapped
                dst[self._geom_map] = src

        def _sync_data_fields(self, data, env_idx):
            for name in ("ctrl", "act", "qfrc_applied", "xfrc_applied"):
                if hasattr(data, name) and getattr(self._data, name).size:
                    dst = getattr(self._data, name)
                    dst[:] = getattr(data, name)[env_idx].cpu().numpy().reshape(dst.shape)
            if hasattr(data, "time"):
                self._data.time = float(data.time[env_idx].cpu().numpy().reshape(-1)[0])
            super()._sync_data_fields(data, env_idx)

    cfg = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD,
        width=840, height=630, env_idx=0, max_extra_envs=1,
        distance=3.7, elevation=-26.0, azimuth=138.0,
        lookat=(0.35, 0.0, 0.22), geom_group=(1, 1, 1, 1, 1, 1),
    )
    renderer = _Render(cfg, env.scene)
    renderer.initialize()
    obs, _ = wrapped.reset()
    max_len = int(env.max_episode_length)
    print(f"[live-track] env ready max_len={max_len} device={device}", flush=True)

    hist: deque = deque(maxlen=180)
    step = 0
    episode = 1
    ep_comp: list[float] = []
    ep_gate: list[float] = []
    t0 = time.time()
    last_ping = 0.0
    try:
        while True:
            if args.max_minutes > 0 and (time.time() - t0) > args.max_minutes * 60:
                break
            with torch.inference_mode():
                prop = obs["proprio"] if "proprio" in obs.keys() else None
                pdim = int(getattr(student, "proprio_dim", 0) or 0)
                if prop is not None and pdim and prop.shape[-1] > pdim:
                    prop = prop[..., :pdim]
                act = student.act(obs["actor"], prop)

            jp = robot.data.joint_pos
            ey = float(angle_error(env._track_target_yaw, jp[:, iy])[0] * DEG)
            ep = float(angle_error(env._track_target_pitch, jp[:, ip])[0] * DEG)
            comp = math.hypot(ey, ep)
            inview = abs(ey) <= INVIEW_YAW_DEG and abs(ep) <= INVIEW_PITCH_DEG
            gate = abs(ey) <= GATE_DEG and abs(ep) <= GATE_DEG
            hist.append(comp)
            ep_comp.append(comp)
            ep_gate.append(1.0 if gate else 0.0)
            step += 1

            cam = obs["actor"][0].detach().cpu().permute(1, 2, 0).numpy()
            cam8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)

            # Camera follows the midpoint between robot and target.
            tp = env._track_target_pos[0].detach().cpu().numpy() if hasattr(env, "_track_target_pos") else np.array([0.0, 0.0, 0.2])
            renderer.update(env.sim.data)
            try:
                c = renderer._cam
                c.lookat[:] = [float(tp[0]) * 0.52 + 0.12, float(tp[1]) * 0.52, 0.22]
                c.distance = 3.7
                c.elevation = -26.0
                c.azimuth = 138.0
            except Exception:
                pass
            scene = renderer.render()

            gate_ratio = sum(ep_gate) / len(ep_gate)
            tele = {
                "yaw": ey, "pitch": ep, "composite": comp, "inview": inview, "gate": gate,
                "episode": episode, "step": step, "max_steps": max_len,
                "ep_mean": sum(ep_comp) / len(ep_comp), "ep_gate": gate_ratio,
            }
            ckpt_label = f"{args.checkpoint.parent.name}/{args.checkpoint.name}"
            img = _compose(scene, cam8, tele, hist, ckpt_label, datetime.now().strftime("%H:%M:%S"))

            # MJPEG publish + periodic real PNG/JSON snapshot
            import io
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=88)
            status = {
                "updated": datetime.now().isoformat(timespec="seconds"),
                "pid": os.getpid(),
                "mode": "live_inference_replay_training_stopped",
                "checkpoint": str(args.checkpoint),
                "episode": episode, "step": step, "max_steps": max_len,
                "yaw_err_deg": ey, "pitch_err_deg": ep, "composite_err_deg": comp,
                "in_view": inview, "gate_3deg": gate,
                "episode_mean_composite_deg": tele["ep_mean"],
                "episode_gate3_ratio": gate_ratio,
                "url": f"http://127.0.0.1:{args.port}/",
                "png": str(png_path),
            }
            HUB.publish(buf.getvalue(), status)
            now = time.time()
            if now - last_ping >= 1.0:
                tmp = png_path.with_name(png_path.stem + ".tmp.png")
                img.save(tmp, format="PNG")
                try:
                    tmp.replace(png_path)
                except PermissionError:
                    pass
                status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
                last_ping = now

            obs, _, dones, _ = wrapped.step(act)
            if dones is not None and hasattr(dones, "any") and bool(dones.any()):
                episode += 1
                step = 0
                ep_comp.clear()
                ep_gate.clear()
            time.sleep(0.035)
    except KeyboardInterrupt:
        print("[live-track] interrupted", flush=True)
    except Exception:
        err_path.write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        try:
            renderer.close()
        except Exception:
            pass
        try:
            wrapped.close(); env.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())