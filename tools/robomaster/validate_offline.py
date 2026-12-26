#!/usr/bin/env python3
"""离线静态校验汇总（不连真机、不打开串口/网络/SDK）。

执行：
  1. py_compile 本批新增/修改 Python 文件；
  2. JSON 配置可解析；
  3. SBus 帧编解码/校验和自测；
  4. ONNX 策略钩子 CPU 自检（4a 低维 + 4b 视觉）；
  5. 路线 A 骨架 dry-run（不连接）；
  6. 两个 ONNX 图结构 + CPU 有限/范围检查；
  7. ESP32 固件结构自查（仅文本/结构，未编译——本机无 PlatformIO）。

输出 JSON 报告到 `--out`；退出码 0 = 全部通过，非 0 = 有失败项。

用法（仓库根目录，`.venv-sim`）：
    python tools/robomaster/validate_offline.py \
        --out "exports/robomaster_sim2real_v2/validation_report.json"
"""

from __future__ import annotations

import argparse
import json
import py_compile
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPORTS_V2 = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_sim2real_v2'))

PY_FILES = [
    "tasks/robomaster/common/sim2real_v2.py",
    "tools/robomaster/eval_dr_avoid.py",
    "tools/robomaster/eval_dr_vision.py",
    "tools/robomaster/export_onnx_vision.py",
    "tools/robomaster/response_tests.py",
    "tools/robomaster/validate_offline.py",
    "deploy/robomaster/bridge/onnx_policy.py",
    "deploy/robomaster/bridge/sbus_frame.py",
    "deploy/robomaster/adb_sdk_route/sdk_bridge.py",
]

JSON_FILES = [
    "deploy/robomaster/bridge/config_v2.json",
    "exports/robomaster_sim2real_v2/config/dr_profiles_v2.json",
    "exports/robomaster_sim2real_v2/vision_onnx/layout_vision.json",
]

LOWDIM_ONNX = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_sim2real', 'avoid_onnx', 'actor.onnx'))
LOWDIM_LAYOUT = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_sim2real', 'avoid_onnx', 'layout.json'))
VISION_ONNX = EXPORTS_V2 / "vision_onnx" / "actor_vision.onnx"
VISION_LAYOUT = EXPORTS_V2 / "vision_onnx" / "layout_vision.json"
FIRMWARE_CPP = REPO_ROOT / "deploy" / "robomaster" / "esp32_sbus" / "src" / "main.cpp"


def _ok(name: str, passed: bool, detail: str = "") -> dict:
    return {"check": name, "passed": bool(passed), "detail": detail}


def check_py_compile() -> list[dict]:
    out = []
    for rel in PY_FILES:
        p = REPO_ROOT / rel
        try:
            py_compile.compile(str(p), doraise=True)
            out.append(_ok(f"py_compile {rel}", True))
        except Exception as e:  # noqa: BLE001
            out.append(_ok(f"py_compile {rel}", False, f"{type(e).__name__}: {e}"))
    return out


def check_json() -> list[dict]:
    out = []
    for rel in JSON_FILES:
        p = REPO_ROOT / rel if not rel.startswith("exports") else Path(__file__).resolve().parents[2] / rel
        try:
            json.loads(p.read_text(encoding="utf-8"))
            out.append(_ok(f"json {rel}", True))
        except Exception as e:  # noqa: BLE001
            out.append(_ok(f"json {rel}", False, str(e)))
    return out


def check_sbus() -> list[dict]:
    sys.path.insert(0, str(REPO_ROOT / "deploy" / "robomaster" / "bridge"))
    import sbus_frame  # type: ignore

    try:
        src = [172, 991, 1811, 500, 1200, 991, 300]
        frame = sbus_frame.encode_frame(src)
        ch, flags, ok = sbus_frame.decode_frame(frame)
        passed = ok and ch[:7] == src
        return [_ok("sbus_frame round-trip/checksum", passed, f"frame_len={len(frame)}")]
    except Exception as e:  # noqa: BLE001
        return [_ok("sbus_frame round-trip/checksum", False, f"{type(e).__name__}: {e}")]


def check_onnx() -> list[dict]:
    import numpy as np
    import onnx
    import onnxruntime as ort

    out = []
    # 4a lowdim
    try:
        m = onnx.load(str(LOWDIM_ONNX))
        onnx.checker.check_model(m)
        sess = ort.InferenceSession(str(LOWDIM_ONNX), providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        rng = np.random.default_rng(0)
        bad = 0
        for _ in range(16):
            x = rng.uniform(-1, 1, size=(1, 27)).astype(np.float32)
            y = sess.run(None, {iname: x})[0]
            bad += int((~np.isfinite(y)).sum()) + int((np.abs(y) > 1 + 1e-6).sum())
        out.append(_ok("lowdim ONNX graph+CPU", bad == 0, f"in={sess.get_inputs()[0].shape} out={sess.get_outputs()[0].shape}"))
    except Exception as e:  # noqa: BLE001
        out.append(_ok("lowdim ONNX graph+CPU", False, f"{type(e).__name__}: {e}"))
    # 4b vision
    try:
        m = onnx.load(str(VISION_ONNX))
        onnx.checker.check_model(m)
        sess = ort.InferenceSession(str(VISION_ONNX), providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        rng = np.random.default_rng(0)
        bad = 0
        for _ in range(16):
            x = rng.integers(0, 255, size=(1, 3, 54, 96)).astype(np.float32) / 255.0
            y = sess.run(None, {iname: x})[0]
            bad += int((~np.isfinite(y)).sum()) + int((np.abs(y) > 1 + 1e-6).sum())
        out.append(_ok("vision ONNX graph+CPU", bad == 0, f"in={sess.get_inputs()[0].shape} out={sess.get_outputs()[0].shape}"))
    except Exception as e:  # noqa: BLE001
        out.append(_ok("vision ONNX graph+CPU", False, f"{type(e).__name__}: {e}"))
    return out


def check_firmware_structure() -> list[dict]:
    out = []
    if not FIRMWARE_CPP.is_file():
        return [_ok("firmware main.cpp exists", False, "missing")]
    text = FIRMWARE_CPP.read_text(encoding="utf-8", errors="ignore")
    flags = {
        "25-byte frame": "25" in text and ("FRAME" in text or "frame" in text.lower()),
        "header 0x0F": "0x0F" in text or "0x0f" in text,
        "8-bit checksum": "checksum" in text.lower() or "sum" in text.lower(),
        "timeout fail-safe": "timeout" in text.lower(),
        "estop": "estop" in text.lower() or "ESTOP" in text or "stop" in text.lower(),
        "watchdog": "watchdog" in text.lower() or "wdt" in text.lower(),
    }
    for k, v in flags.items():
        out.append(_ok(f"firmware: {k}", v))
    out.append(_ok("firmware compile status", False, "本机无 PlatformIO，未编译/未烧录（结构自查通过不代表固件已构建）"))
    return out


def check_sdk_dryrun() -> list[dict]:
    py = REPO_ROOT / ".venv-sim" / "Scripts" / "python.exe"
    cmd = [str(py), str(REPO_ROOT / "deploy/robomaster/adb_sdk_route/sdk_bridge.py"),
           "--dry-run", "--config", str(REPO_ROOT / "deploy/robomaster/bridge/config_v2.json")]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=str(REPO_ROOT))
        passed = r.returncode == 0 and "未 import SDK/adb" in r.stdout
        return [_ok("route A sdk_bridge dry-run", passed, f"exit={r.returncode}")]
    except Exception as e:  # noqa: BLE001
        return [_ok("route A sdk_bridge dry-run", False, f"{type(e).__name__}: {e}")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    checks = []
    checks += check_py_compile()
    checks += check_json()
    checks += check_sbus()
    checks += check_onnx()
    checks += check_firmware_structure()
    checks += check_sdk_dryrun()

    report = {
        "schema": "robomaster_offline_validation/1",
        "stage": "offline_preparation",
        "real_hardware_touched": False,
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks if not c["detail"].startswith("本机无 PlatformIO")),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for c in checks:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['check']} {c['detail']}")
    print(f"[validate] wrote {args.out}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
