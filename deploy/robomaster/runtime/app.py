"""统一运行时：connect -> 策略 -> SafetyGuard -> Adapter -> JSONL 日志。"""

from __future__ import annotations

import json
import math
import signal
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .adapters import BaseAdapter, DryRunAdapter, RealSdkAdapter, SbusEsp32Adapter
from .keyboard import KeyboardSource, NullKeyboard, WindowsAsyncKeyboard
from .policies import build_policy
from .protocols import RobotAction, Telemetry
from .safety import SafetyConfig, SafetyGuard

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "deploy" / "robomaster" / "bridge" / "config_v2.json"


def load_config(path: Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"配置文件不存在：{p}")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"配置不是 JSON 对象：{p}")
    return cfg


def resolve_limits(cfg: dict[str, Any], stage: str | None = None) -> dict[str, float]:
    stage = (stage or cfg.get("limits_stage") or "first").strip().lower()
    key = "limits_first_upload" if stage in ("first", "upload", "first_upload") else "limits_conservative"
    if key not in cfg:
        key = "limits_conservative" if "limits_conservative" in cfg else "limits_first_upload"
    raw = cfg.get(key, {})
    limits = {k: float(raw[k]) for k in ("vx", "vy", "wz") if k in raw and not k.startswith("_")}
    if len(limits) != 3 or any(v <= 0 or not math.isfinite(v) for v in limits.values()):
        raise ValueError(f"{key} 缺少合法 vx/vy/wz：{raw}")
    return limits


def build_safety_config(cfg: dict[str, Any], limits: dict[str, float], stage: str | None = None) -> SafetyConfig:
    del stage
    gim = cfg.get("gimbal", {})
    hz = float(cfg.get("control_hz", 20.0))
    return SafetyConfig(
        vx_limit=limits["vx"],
        vy_limit=limits["vy"],
        wz_limit=limits["wz"],
        gimbal_yaw_limit_rad=math.radians(float(gim.get("yaw_limit_deg", 250.0))),
        gimbal_pitch_min_rad=math.radians(float(gim.get("pitch_min_deg", -20.0))),
        gimbal_pitch_max_rad=math.radians(float(gim.get("pitch_max_deg", 30.0))),
        max_gimbal_step_dps=float(gim.get("max_step_dps", 540.0)),
        max_gimbal_rate_dps=float(gim.get("max_rate_dps", 180.0)),
        heartbeat_timeout_s=float(cfg.get("heartbeat_timeout_s", 0.25)),
        telemetry_timeout_s=float(gim.get("telemetry_timeout_s", 0.50)),
        control_hz=hz,
        estop_on_timeout=bool(cfg.get("estop_on_timeout", True)),
    )


def resolve_log_dir(cfg: dict[str, Any]) -> Path:
    p = Path(str(cfg.get("log_dir", "logs/robomaster_s1/bridge")))
    return p if p.is_absolute() else (REPO_ROOT / p)


def build_adapter(cfg: dict[str, Any], *, route: str, real: bool, limits: dict[str, float]) -> BaseAdapter:
    route = (route or cfg.get("route") or "A").strip().lower()
    if not real:
        if route == "b":
            return SbusEsp32Adapter(cfg.get("route_b", {}), limits, dry_run=True)
        return DryRunAdapter()
    if route == "a":
        allow = bool(cfg.get("allow_real_hardware", False))
        route_a = cfg.get("route_a", {})
        if not allow:
            raise PermissionError(
                "路线 A 真机连接被拒绝：config.allow_real_hardware=false。"
                "请先读 CALIBRATION.md 并显式改为 true、route_a.enabled=true，再用 --real 启动。"
            )
        if not route_a.get("enabled", False):
            raise PermissionError("路线 A 真机连接被拒绝：route_a.enabled=false。")
        return RealSdkAdapter(route_a, allow_real_hardware=True)
    if route == "b":
        route_b = cfg.get("route_b", {})
        if not route_b.get("enabled", False):
            raise PermissionError("路线 B 真机连接被拒绝：route_b.enabled=false。")
        transport = str(route_b.get("transport", "serial"))
        if transport == "null":
            raise PermissionError("路线 B 真机连接被拒绝：route_b.transport=null 只用于干跑，不能连接真机。")
        if transport == "serial" and not route_b.get("serial", {}).get("port"):
            raise PermissionError("路线 B 串口未配置：route_b.serial.port 为空。")
        return SbusEsp32Adapter(route_b, limits, dry_run=False)
    raise ValueError(f"未知路线：{route!r}（支持 a / b）")


class _JsonlLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fp = path.open("a", encoding="utf-8")

    def write(self, rec: dict[str, Any]) -> None:
        self._fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fp.flush()

    def close(self) -> None:
        try:
            self._fp.close()
        except Exception:
            pass


def _fmt_gimbal(action: RobotAction) -> str:
    if action.gimbal_yaw_rad is not None and action.gimbal_pitch_rad is not None:
        return f"gim=({math.degrees(action.gimbal_yaw_rad):+.1f},{math.degrees(action.gimbal_pitch_rad):+.1f})deg"
    if action.gimbal_use_rate:
        return (f"gimrate=({math.degrees(action.gimbal_yaw_rate_rad_s):+.1f},"
                f"{math.degrees(action.gimbal_pitch_rate_rad_s):+.1f})deg/s")
    if action.gimbal_yaw_norm or action.gimbal_pitch_norm:
        return f"gim_norm=({action.gimbal_yaw_norm:+.2f},{action.gimbal_pitch_norm:+.2f})"
    return "gim=-"


def _save_png(path: Path, rgb: np.ndarray) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(rgb, dtype=np.uint8)
        try:
            import cv2

            return bool(cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)))
        except Exception:
            from PIL import Image

            Image.fromarray(arr).save(path)
            return True
    except Exception:
        return False


def live_check_session(args: Any) -> int:
    """只读体检：连接/取流/遥测，不 ARM、不发送运动指令；结束发零速并断开。"""
    cfg_path = Path(getattr(args, "config", DEFAULT_CONFIG))
    cfg = load_config(cfg_path)
    limits = resolve_limits(cfg, getattr(args, "limits_stage", None))
    route = getattr(args, "route", None) or cfg.get("route", "A")
    real = bool(getattr(args, "real", False))
    seconds = float(getattr(args, "seconds", 8.0))
    out_path = getattr(args, "out", None)
    snapshot = getattr(args, "snapshot", None)
    try:
        adapter = build_adapter(cfg, route=route, real=real, limits=limits)
    except Exception as exc:  # noqa: BLE001
        print(f"[live-check] 适配器构造失败：{type(exc).__name__}: {exc}")
        return 2

    report: dict[str, Any] = {
        "schema": "robomaster_s1_live_check/1",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "real_hardware": real,
        "route": str(route).lower(),
        "config": str(cfg_path),
        "connected": False,
        "armed": False,
        "telemetry_samples": 0,
        "telemetry_valid_samples": 0,
        "camera_frames": 0,
        "camera_enabled": bool(adapter.supports_camera),
        "snapshot_saved": False,
        "notes": [],
        "ready": False,
    }
    adapter_name = type(adapter).__name__
    report["adapter"] = adapter_name
    camera_error_logged = False
    try:
        adapter.connect()
        report["connected"] = True
        report["adapter_info"] = adapter.info()
        t0 = time.monotonic()
        next_status = t0
        last_tel = Telemetry()
        last_img_shape = None
        last_frame = None
        while time.monotonic() - t0 < seconds:
            tel = adapter.read_telemetry()
            last_tel = tel
            report["telemetry_samples"] += 1
            if tel.valid:
                report["telemetry_valid_samples"] += 1
            if adapter.supports_camera:
                try:
                    frame = adapter.get_image()
                    report["camera_frames"] += 1
                    last_img_shape = list(frame.shape)
                    last_frame = frame
                except Exception as exc:  # noqa: BLE001
                    if not camera_error_logged:
                        report["notes"].append(f"camera: {type(exc).__name__}: {exc}")
                        camera_error_logged = True
            now = time.monotonic()
            if now >= next_status:
                elapsed = max(now - t0, 1e-6)
                fps = report["camera_frames"] / elapsed
                print(
                    f"[live-check] t={elapsed:4.1f}s tel_valid={tel.valid} "
                    f"gimbal=({math.degrees(tel.gimbal_yaw_rad):+.1f},{math.degrees(tel.gimbal_pitch_rad):+.1f})deg "
                    f"cam_frames={report['camera_frames']} fps={fps:.1f} frame={last_img_shape}"
                )
                next_status = now + 1.0
            time.sleep(0.05)
        report["gimbal_yaw_deg"] = math.degrees(last_tel.gimbal_yaw_rad)
        report["gimbal_pitch_deg"] = math.degrees(last_tel.gimbal_pitch_rad)
        report["telemetry_valid"] = bool(last_tel.valid)
        if report["telemetry_samples"]:
            report["telemetry_valid_ratio"] = report["telemetry_valid_samples"] / report["telemetry_samples"]
        elapsed = max(time.monotonic() - t0, 1e-6)
        report["camera_fps"] = report["camera_frames"] / elapsed
        report["camera_frame_shape"] = last_img_shape
        if snapshot and last_frame is not None:
            p = Path(snapshot)
            report["snapshot_path"] = str(p)
            report["snapshot_saved"] = _save_png(p, last_frame)
        if real:
            tel_ok = (report["telemetry_valid_samples"] > 0) or (not adapter.supports_telemetry)
            cam_ok = (report["camera_frames"] > 0) or (not adapter.supports_camera)
            report["telemetry_ok"] = bool(tel_ok)
            report["camera_ok"] = bool(cam_ok)
            report["ready"] = bool(report["connected"] and "error" not in report and tel_ok and cam_ok)
        else:
            report["ready"] = bool(report["connected"] and "error" not in report)
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[live-check] 失败：{type(exc).__name__}: {exc}")
    finally:
        try:
            adapter.safe_zero()
        except Exception:
            pass
        try:
            adapter.close()
        except Exception:
            pass
    print(f"[live-check] 结果：connected={report['connected']} telemetry_valid={report.get('telemetry_valid', False)} "
          f"cam_frames={report['camera_frames']} fps={report.get('camera_fps', 0.0):.1f} "
          f"armed={report['armed']} snapshot_saved={report['snapshot_saved']} ready={report['ready']}")
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[live-check] 报告：{p}")
    return 0 if report["ready"] else 2


def drive_session(args: Any) -> int:
    """主控制循环。默认 --dry-run；真机必须 --real 且配置门控通过。"""
    cfg_path = Path(getattr(args, "config", DEFAULT_CONFIG))
    cfg = load_config(cfg_path)
    limits = resolve_limits(cfg, getattr(args, "limits_stage", None))
    safety_cfg = build_safety_config(cfg, limits, getattr(args, "limits_stage", None))
    route = getattr(args, "route", None) or cfg.get("route", "A")
    real = bool(getattr(args, "real", False))
    dry_run = not real
    if getattr(args, "dry_run", False):
        dry_run = True
        real = False
    steps = int(getattr(args, "steps", 0) or 0)
    auto_arm = bool(getattr(args, "auto_arm", False))
    if auto_arm and real:
        print("[runtime] --auto-arm 仅允许在 --dry-run 使用；真机必须人工按 Enter ARM。")
        return 2
    if steps <= 0 and not real:
        steps = 40
    mode = getattr(args, "mode", None) or cfg.get("policy", {}).get("mode", "teleop")
    control_hz = float(cfg.get("control_hz", 20.0))
    try:
        adapter = build_adapter(cfg, route=route, real=real, limits=limits)
    except Exception as exc:  # noqa: BLE001
        print(f"[runtime] 适配器构造失败：{type(exc).__name__}: {exc}")
        return 2

    keyboard: KeyboardSource
    if dry_run and (steps > 0 or getattr(args, "no_keyboard", False)):
        keyboard = NullKeyboard()
    else:
        keyboard = WindowsAsyncKeyboard()

    try:
        policy = build_policy(mode, cfg.get("policy", {}), adapter=adapter, keyboard=keyboard,
                              limits=limits, control_hz=control_hz, safety_cfg=safety_cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"[runtime] 策略构造失败：{type(exc).__name__}: {exc}")
        return 2

    safety = SafetyGuard(safety_cfg)
    log_dir = resolve_log_dir(cfg)
    log_path = log_dir / f"runtime_{mode}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    logger = _JsonlLogger(log_path)
    stop = threading.Event()
    prev_sigint = None
    if threading.current_thread() is threading.main_thread():
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, lambda *_a: stop.set())

    stats = {"steps": 0, "armed_steps": 0, "safe_steps": 0, "estop_steps": 0,
             "camera_frames": 0, "policy_errors": 0, "send_errors": 0}
    t_wall0 = time.monotonic()
    last_state_key = None
    last_policy_error_print = 0.0
    next_dash = 0.0
    exit_code = 0
    try:
        adapter.connect()
        print(f"[runtime] mode={mode} route={str(route).lower()} dry_run={dry_run} adapter={type(adapter).__name__}")
        print(f"[runtime] limits: vx={limits['vx']} vy={limits['vy']} wz={limits['wz']} "
              f"telemetry_required={bool(getattr(policy, 'requires_telemetry', False))} log={log_path}")
        if real:
            print("[runtime] 真机已连接，默认失去能。Enter=ARM/失能  Space=急停  C=清急停(仍需重新ARM)  X/Ctrl+C=退出")
            print("[runtime] 键盘：W/S 前后  A/D 左右  Q/E 转向  I/K 云台抬头/低头  J/L 云台左右")
        elif auto_arm:
            ok, msg = safety.arm()
            print(f"[runtime] DRY-RUN auto-arm -> {ok} {msg}")
        else:
            print("[runtime] DRY-RUN 默认失能；--auto-arm 可在干跑中自动 ARM（真机禁止）。")
        period = 1.0 / max(control_hz, 1e-6)
        n = 0
        while not stop.is_set():
            loop_start = time.monotonic()
            if steps > 0 and n >= steps:
                break
            events = keyboard.poll()
            if events.quit:
                print("[runtime] 收到退出键 X")
                break
            if events.estop:
                safety.trigger_estop("operator_estop")
                print("[runtime] 急停！Space 已锁存，需先 C 清除再 Enter 重新 ARM。")
            if events.clear_estop:
                ok, msg = safety.clear_estop()
                print(f"[runtime] 清除急停 -> {ok} {msg}")
            if events.arm_toggle:
                if safety.armed:
                    safety.disarm("operator_disarm")
                    print("[runtime] 已失能。")
                else:
                    ok, msg = safety.arm()
                    if ok:
                        policy.reset()
                        print("[runtime] 已 ARM（限速包络内）。Space=急停。")
                    else:
                        print(f"[runtime] ARM 被拒绝：{msg}")

            tel = adapter.read_telemetry()
            requires_tel = bool(getattr(policy, "requires_telemetry", False))
            image = None
            policy_error: str | None = None
            policy_skipped: str | None = None
            if getattr(policy, "requires_camera", False):
                try:
                    image = adapter.get_image()
                    stats["camera_frames"] += 1
                except Exception as exc:  # noqa: BLE001
                    policy_error = f"camera_error:{type(exc).__name__}:{exc}"
            raw = RobotAction(estop=False, source=getattr(policy, "name", mode))
            if policy_error is None:
                if requires_tel and not tel.valid:
                    # 编码器回传尚未到达（预热阶段）：不调用依赖遥测的策略，也不误锁急停；
                    # 真正 ARM 后若仍无遥测，由 SafetyGuard 以 telemetry_invalid 锁存急停。
                    policy_skipped = "telemetry_waiting"
                    raw.reason = policy_skipped
                else:
                    try:
                        raw = policy.act({"keys": events, "telemetry": tel, "image": image})
                    except Exception as exc:  # noqa: BLE001
                        policy_error = f"policy_error:{type(exc).__name__}:{exc}"
            if policy_error is not None:
                stats["policy_errors"] += 1
                if safety.armed:
                    # 已 ARM 时相机/策略失效必须立即锁存急停
                    safety.trigger_estop(policy_error)
                    raw = RobotAction(estop=True, source=getattr(policy, "name", mode),
                                      reason=policy_error[:160])
                else:
                    # 未 ARM 的预热阶段（相机首帧未就绪等）：保持失能并重试，不锁存急停
                    raw = RobotAction(estop=False, source=getattr(policy, "name", mode),
                                      reason=policy_error[:160])

            out = safety.evaluate(
                raw, tel, now=time.monotonic(),
                telemetry_required=requires_tel,
            )
            send_error: str | None = None
            try:
                if out.action.armed:
                    adapter.send_action(out.action)
                    stats["armed_steps"] += 1
                elif out.estop_latched:
                    adapter.emergency_stop()
                    stats["estop_steps"] += 1
                else:
                    adapter.safe_zero()
                    stats["safe_steps"] += 1
            except Exception as exc:  # noqa: BLE001
                send_error = f"send_error:{type(exc).__name__}:{exc}"
                stats["send_errors"] += 1
                safety.trigger_estop(send_error)
                try:
                    adapter.emergency_stop()
                except Exception:
                    pass
                out = safety.evaluate(RobotAction(estop=True, source=raw.source), tel,
                                      now=time.monotonic(),
                                      telemetry_required=bool(getattr(policy, "requires_telemetry", False)))

            stats["steps"] += 1
            n += 1
            loop_ms = (time.monotonic() - loop_start) * 1000.0
            record = {
                "ts": time.time(),
                "loop_index": n,
                "state": "ARM" if out.action.armed else ("ESTOP" if out.estop_latched else "SAFE"),
                "reason": out.reason,
                "source": raw.source,
                "vx": round(out.action.vx, 4), "vy": round(out.action.vy, 4),
                "wz": round(out.action.wz, 4),
                "gimbal_yaw_rad": (None if out.action.gimbal_yaw_rad is None
                                   else round(out.action.gimbal_yaw_rad, 5)),
                "gimbal_pitch_rad": (None if out.action.gimbal_pitch_rad is None
                                     else round(out.action.gimbal_pitch_rad, 5)),
                "gimbal_yaw_norm": round(out.action.gimbal_yaw_norm, 3),
                "gimbal_pitch_norm": round(out.action.gimbal_pitch_norm, 3),
                "gimbal_use_rate": bool(out.action.gimbal_use_rate),
                "telemetry_valid": bool(tel.valid),
                "telemetry_age_s": None if not math.isfinite(tel.age_s) else round(tel.age_s, 4),
                "gimbal_yaw_deg": round(math.degrees(tel.gimbal_yaw_rad), 2),
                "gimbal_pitch_deg": round(math.degrees(tel.gimbal_pitch_rad), 2),
                "armed": bool(out.action.armed),
                "estop_latched": bool(out.estop_latched),
                "policy_error": policy_error,
                "policy_skipped": policy_skipped,
                "send_error": send_error,
                "loop_ms": round(loop_ms, 2),
            }
            logger.write(record)

            now_dash = time.monotonic()
            state_key = (record["state"], out.reason, bool(out.estop_latched))
            if now_dash >= next_dash or state_key != last_state_key:
                state = record["state"]
                print(
                    f"[runtime] {n:05d} {state:<5} {out.reason:<30} "
                    f"v=({out.action.vx:+.2f},{out.action.vy:+.2f},{out.action.wz:+.2f}) "
                    f"{_fmt_gimbal(out.action)} tel={int(tel.valid)} loop={loop_ms:.1f}ms"
                )
                next_dash = now_dash + 0.25
                last_state_key = state_key
            if policy_error and (safety.armed or now_dash - last_policy_error_print >= 1.0):
                print(f"[runtime] {policy_error}")
                last_policy_error_print = now_dash

            elapsed = time.monotonic() - loop_start
            if elapsed < period:
                time.sleep(period - elapsed)
    except KeyboardInterrupt:
        print("[runtime] 收到 Ctrl+C，停止。")
    except Exception as exc:  # noqa: BLE001
        exit_code = 2
        print(f"[runtime] 异常退出：{type(exc).__name__}: {exc}")
    finally:
        safety.trigger_estop("session_end")
        try:
            adapter.emergency_stop()
        except Exception:
            pass
        try:
            adapter.close()
        except Exception:
            pass
        try:
            keyboard.close()
        except Exception:
            pass
        summary = {
            "schema": "robomaster_runtime_summary/1",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode, "route": str(route).lower(), "dry_run": dry_run,
            "adapter": type(adapter).__name__, "policy": getattr(policy, "name", mode),
            "limits": limits, "steps": stats["steps"], "armed_steps": stats["armed_steps"],
            "safe_steps": stats["safe_steps"], "estop_steps": stats["estop_steps"],
            "camera_frames": stats["camera_frames"], "policy_errors": stats["policy_errors"],
            "send_errors": stats["send_errors"],
            "wall_s": round(time.monotonic() - t_wall0, 3),
            "final_estop_latched": bool(safety.estop_latched),
            "adapter_info": adapter.info(),
            "log": str(log_path),
        }
        summary_path = log_path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        logger.close()
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        print(f"[runtime] 结束：steps={stats['steps']} armed={stats['armed_steps']} "
              f"estop={stats['estop_steps']} policy_errors={stats['policy_errors']} "
              f"send_errors={stats['send_errors']} summary={summary_path}")
    return exit_code