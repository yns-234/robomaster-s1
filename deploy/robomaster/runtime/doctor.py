"""真机上线前一键体检（只读；默认不连接机器人、不打开串口）。

检查内容：
  1. Python 解释器与关键依赖（numpy / onnxruntime / cv2 / pyserial / robomaster）
  2. config_v2.json 结构与安全门控
  3. 三个部署模型（4a/4b/云台跟踪 single+stack2）ONNX CPU 前向与 layout
  4. ESP32 固件关键结构（8E2、SBus 帧尾 0x00、estop 检查、非阻塞串口）
  5. 可选：枚举串口、探测 192.168.2.1:40923 端口（--network）
  6. --real 模式下把真机必需项缺失提升为 FAIL
"""

from __future__ import annotations

import importlib
import json
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Any

from .app import DEFAULT_CONFIG, build_safety_config, load_config, resolve_limits

REPO_ROOT = Path(__file__).resolve().parents[3]
FIRMWARE = REPO_ROOT / "deploy" / "robomaster" / "esp32_sbus" / "src" / "main.cpp"


def _check(checks: list[dict], name: str, passed: bool, detail: str = "", *, warn_only: bool = False) -> None:
    status = "PASS" if passed else ("WARN" if warn_only else "FAIL")
    checks.append({"check": name, "status": status, "passed": bool(passed), "detail": str(detail)})


def _probe_onnx(path: Path, layout_path: Path, kind: str, checks: list[dict]) -> dict[str, Any]:
    info: dict[str, Any] = {"path": str(path), "layout": str(layout_path), "exists": path.is_file()}
    try:
        if not path.is_file():
            raise FileNotFoundError(f"模型不存在：{path}")
        if not layout_path.is_file():
            raise FileNotFoundError(f"layout 不存在：{layout_path}")
        import numpy as np
        import onnx
        import onnxruntime as ort

        onnx.checker.check_model(onnx.load(str(path)))
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        in_shapes = {i.name: i.shape for i in sess.get_inputs()}
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        if kind == "lowdim":
            x = np.zeros((1, int(layout["observation"]["dim"])), dtype=np.float32)
            y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        elif kind == "vision":
            shape = layout["observation"]["shape"]
            x = np.zeros(tuple(int(v) for v in shape), dtype=np.float32)
            y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        else:
            img_shape = layout["inputs"]["image"]["shape"]
            pro_shape = layout["inputs"]["proprio"]["shape"]
            x = np.zeros(tuple(int(v) for v in img_shape), dtype=np.float32)
            p = np.zeros(tuple(int(v) for v in pro_shape), dtype=np.float32)
            y = sess.run(["action"], {"image": x, "proprio": p})[0]
        y = np.asarray(y, dtype=np.float32)
        ok = bool(np.isfinite(y).all())
        info.update({"input_shapes": in_shapes, "output": y.reshape(-1)[:4].tolist(), "finite": ok,
                     "layout_schema": layout.get("schema")})
        _check(checks, f"ONNX {kind}", ok, f"{path.name} in={in_shapes} out={y.shape}")
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
        _check(checks, f"ONNX {kind}", False, info["error"])
    return info


def run_doctor(args: Any) -> int:
    checks: list[dict] = []
    real_mode = bool(getattr(args, "real", False))
    cfg_path = Path(getattr(args, "config", DEFAULT_CONFIG))
    report: dict[str, Any] = {
        "schema": "robomaster_s1_doctor/1",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "real_mode": real_mode,
        "real_hardware_touched": False,
        "python": sys.version.split()[0],
        "python_exe": sys.executable,
        "platform": platform.platform(),
        "checks": checks,
    }
    print(f"[doctor] Python {report['python']} @ {report['python_exe']}")
    print(f"[doctor] 模式：{'真机上线前严格体检 (--real)' if real_mode else '离线准备体检（不触碰真机）'}")

    # 1) 依赖
    pkgs = {"numpy": "numpy", "onnxruntime": "onnxruntime", "cv2": "cv2",
            "serial": "serial", "robomaster": "robomaster"}
    pkg_status = {}
    for key, mod in pkgs.items():
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "?")
            pkg_status[key] = {"ok": True, "version": str(ver)}
            _check(checks, f"package:{key}", True, f"version={ver}")
        except Exception as exc:  # noqa: BLE001
            pkg_status[key] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if key in ("numpy", "onnxruntime", "cv2"):
                _check(checks, f"package:{key}", False, "必需依赖缺失")
            elif key == "robomaster":
                _check(checks, f"package:{key}", False,
                       "未安装官方 SDK（离线/路线 B 可不需要；路线 A 真机前需在 .venv-s1 安装）",
                       warn_only=not real_mode)
            else:
                _check(checks, f"package:{key}", False,
                       "pyserial 未安装（路线 B 串口需要；UDP/路线 A 可不需要）",
                       warn_only=not real_mode)
    report["packages"] = pkg_status

    # 2) 配置
    cfg: dict[str, Any] = {}
    try:
        cfg = load_config(cfg_path)
        limits = resolve_limits(cfg, getattr(args, "limits_stage", None))
        scfg = build_safety_config(cfg, limits)
        _check(checks, "config:load", True,
               f"route={cfg.get('route')} limits=({limits['vx']},{limits['vy']},{limits['wz']}) "
               f"hb={scfg.heartbeat_timeout_s}s")
        allow = bool(cfg.get("allow_real_hardware", False))
        ra = cfg.get("route_a", {})
        if real_mode:
            _check(checks, "config:allow_real_hardware", allow, f"当前={allow}（真机前必须显式改 true）")
            _check(checks, "config:route_a.enabled", bool(ra.get("enabled", False)),
                   f"当前={ra.get('enabled', False)}（真机前必须显式改 true）")
            rb = cfg.get("route_b", {})
            b_ok = bool(rb.get("enabled", False)) and (
                str(rb.get("transport")) == "udp" or bool(rb.get("serial", {}).get("port"))
            )
            _check(checks, "config:route_b(备用)", bool(b_ok), "若走路线 B 需 enabled + 串口/UDP 配置；当前尚未接真机可忽略",
                   warn_only=True)
        else:
            _check(checks, "config:real_gate", True,
                   f"allow_real_hardware={allow}, route_a.enabled={ra.get('enabled', False)}（离线默认关闭，正确）",
                   warn_only=True)
    except Exception as exc:  # noqa: BLE001
        _check(checks, "config:load", False, f"{type(exc).__name__}: {exc}")
    report["config_path"] = str(cfg_path)

    # 3) ONNX 模型
    def _res(val: str | Path) -> Path:
        p = Path(val)
        return p if p.is_absolute() else (REPO_ROOT / p)

    policy_cfg = cfg.get("policy", {}) if cfg else {}
    models: dict[str, Any] = {}
    default_exports = REPO_ROOT / "exports"
    lowdim_onxx = _res(policy_cfg.get("lowdim", {}).get("onnx_path",
                       str(default_exports / "robomaster_sim2real" / "avoid_onnx" / "actor.onnx")))
    lowdim_layout = _res(policy_cfg.get("lowdim", {}).get("layout_path",
                         str(default_exports / "robomaster_sim2real" / "avoid_onnx" / "layout.json")))
    models["lowdim"] = _probe_onnx(lowdim_onxx, lowdim_layout, "lowdim", checks)
    vision_cfg = policy_cfg.get("vision", {})
    models["vision"] = _probe_onnx(
        _res(vision_cfg.get("onnx_path", default_exports / "robomaster_sim2real_v2" / "vision_onnx" / "actor_vision.onnx")),
        _res(vision_cfg.get("layout_path", default_exports / "robomaster_sim2real_v2" / "vision_onnx" / "layout_vision.json")),
        "vision", checks,
    )
    gim_cfg = policy_cfg.get("gimbal", {})
    models["gimbal_single"] = _probe_onnx(
        _res(gim_cfg.get("onnx_path", default_exports / "robomaster_sim2real_v3" / "gimbal_track_onnx_single" / "actor.onnx")),
        _res(gim_cfg.get("layout_path", default_exports / "robomaster_sim2real_v3" / "gimbal_track_onnx_single" / "layout.json")),
        "gimbal", checks,
    )
    models["gimbal_stack2"] = _probe_onnx(
        default_exports / "robomaster_sim2real_v3" / "gimbal_track_onnx_stack2" / "actor.onnx",
        default_exports / "robomaster_sim2real_v3" / "gimbal_track_onnx_stack2" / "layout.json",
        "gimbal", checks,
    )
    report["models"] = models

    # 4) 固件静态结构
    try:
        text = FIRMWARE.read_text(encoding="utf-8", errors="ignore") if FIRMWARE.is_file() else ""
        fw = {
            "exists": FIRMWARE.is_file(),
            "sbus_8e2": "SERIAL_8E2" in text,
            "header_0x0F": "0x0F" in text or "0x0f" in text,
            "footer_0x00": "0x00" in text and "footer" in text.lower(),
            "estop_checked_in_loop": "if (estop" in text or "estopLatched" in text or "estop_latched" in text,
            "nonblocking_serial": "while (Serial.available" in text or "serialByte" in text or "serialPos" in text,
            "watchdog": "esp_task_wdt" in text,
            "no_fire": "fire" not in text.lower().replace("fireware", ""),
        }
        report["firmware_static"] = fw
        for k, v in fw.items():
            _check(checks, f"firmware:{k}", bool(v), "")
        _check(checks, "firmware:compiled", False,
               "本机无 PlatformIO / 未编译烧录（结构自查通过 != 已上机验证）", warn_only=True)
    except Exception as exc:  # noqa: BLE001
        _check(checks, "firmware:static", False, f"{type(exc).__name__}: {exc}")

    # 5) 串口枚举（只列端口，不打开）
    try:
        if pkg_status.get("serial", {}).get("ok"):
            from serial.tools import list_ports

            ports = [{"device": p.device, "description": p.description}
                     for p in list_ports.comports()]
            report["serial_ports"] = ports
            print(f"[doctor] 串口：{ports if ports else '未发现串口设备'}")
    except Exception as exc:  # noqa: BLE001
        report["serial_ports_error"] = str(exc)

    # 6) 网络端口探测（可选，发 TCP connect 即关，不发送任何协议数据）
    if bool(getattr(args, "network", False)) and cfg:
        ip = str(cfg.get("route_a", {}).get("robot_ip", "192.168.2.1"))
        port = int(cfg.get("route_a", {}).get("sdk_port", 40923))
        t0 = time.monotonic()
        try:
            with socket.create_connection((ip, port), timeout=1.5):
                pass
            ok = True
            detail = f"{ip}:{port} TCP 可连接（{time.monotonic() - t0:.2f}s）"
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail = f"{ip}:{port} 不可连接：{type(exc).__name__}: {exc}"
        report["network_probe"] = {"ip": ip, "port": port, "tcp_open": ok, "detail": detail}
        _check(checks, "network:route_a_port", ok, detail, warn_only=not real_mode)

    failed = [c for c in checks if c["status"] == "FAIL"]
    warned = [c for c in checks if c["status"] == "WARN"]
    report["summary"] = {"total": len(checks), "passed": len(checks) - len(failed) - len(warned),
                         "warned": len(warned), "failed": len(failed)}
    report["all_passed"] = len(failed) == 0
    for c in checks:
        print(f"[{c['status']}] {c['check']}" + (f" — {c['detail']}" if c["detail"] else ""))
    print(f"[doctor] 汇总：PASS={report['summary']['passed']} WARN={len(warned)} FAIL={len(failed)}")
    out = getattr(args, "out", None)
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[doctor] 报告：{p}")
    return 0 if not failed else 1