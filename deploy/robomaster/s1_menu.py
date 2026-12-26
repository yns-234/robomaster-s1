#!/usr/bin/env python3
"""RoboMaster S1 一键菜单（双击 s1_menu.bat 启动；仅封装命令，不绕过任何安全门控）。

真机选项固定使用隔离环境 .venv-s1（官方 SDK 不得装进 .venv-sim）；离线选项使用 .venv-sim。
真机模式默认失能，必须人工按 Enter ARM、Space 急停；请先完成 CALIBRATION.md。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

DEPLOY = Path(__file__).resolve().parent
REPO = DEPLOY.parents[1]
PROJECT = REPO
EXPORTS = REPO / "exports" / "robomaster_sim2real_v3"
SIM_PY = REPO / ".venv-sim" / "Scripts" / "python.exe"
S1_PY = REPO / ".venv-s1" / "Scripts" / "python.exe"
RUN_S1 = DEPLOY / "run_s1.py"
TESTS = REPO / "tools" / "robomaster" / "test_real_robot_offline.py"


def _run(py: Path, script: Path, args: list[str]) -> int:
    if not py.is_file():
        print(f"[菜单] 找不到 Python：{py}")
        return 2
    if not script.is_file():
        print(f"[菜单] 找不到脚本：{script}")
        return 2
    print(f"\n[菜单] 执行：{py} {script.name} {' '.join(args)}\n")
    return subprocess.call([str(py), str(script), *args], cwd=str(REPO))


def _status() -> None:
    cfg_path = DEPLOY / "bridge" / "config_v2.json"
    gate = "?"
    try:
        c = json.loads(cfg_path.read_text(encoding="utf-8"))
        gate = f"allow_real_hardware={c.get('allow_real_hardware')} route_a.enabled={c.get('route_a', {}).get('enabled')}"
    except Exception as exc:  # noqa: BLE001
        gate = f"读取失败 {exc}"
    print("=" * 72)
    print(" RoboMaster S1 电脑外置大脑 - 一键菜单")
    print(f" 仓库：{REPO}")
    print(f" 离线环境 .venv-sim：{'OK' if SIM_PY.is_file() else '缺失'}")
    print(f" 真机环境 .venv-s1 ：{'OK' if S1_PY.is_file() else '缺失（真机前按 CALIBRATION.md 准备）'}")
    print(f" 真机门控：{gate}（默认关闭是安全的；打开前先读 CALIBRATION.md）")
    print(" 安全提醒：真机启动后默认失能；Enter=ARM/失能，Space=急停，C=清急停，X=退出。")
    print("=" * 72)


def main() -> int:
    _status()
    while True:
        print("\n【离线自检（不碰真机）】")
        print(" 1. 体检 doctor")
        print(" 2. 完整离线测试（29 项）")
        print(" 3. 干跑：键盘遥操作 teleop")
        print(" 4. 干跑：视觉避障 vision_onnx")
        print(" 5. 干跑：云台跟踪 gimbal_onnx")
        print("【真机（需 .venv-s1 + 门控 + 先完成 CALIBRATION.md）】")
        print(" 6. 只读连通检查 live-check（不 ARM、不发运动，保存相机截图）")
        print(" 7. 真机遥操作 teleop（默认失能，按 Enter ARM）")
        print(" 8. 真机云台跟踪 gimbal_onnx（默认失能，按 Enter ARM）")
        print(" 9. 真机视觉避障 vision_onnx（默认失能，按 Enter ARM）")
        print(" 0. 退出")
        try:
            choice = input("选择编号并回车：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[菜单] 退出")
            return 0
        if choice == "0":
            print("[菜单] 退出")
            return 0
        if choice == "1":
            _run(SIM_PY, RUN_S1, ["doctor", "--out", str(EXPORTS / "doctor_report.json")])
        elif choice == "2":
            _run(SIM_PY, TESTS, ["--out", str(EXPORTS / "offline_tests.json")])
        elif choice == "3":
            _run(SIM_PY, RUN_S1, ["drive", "--dry-run", "--steps", "60", "--auto-arm", "--mode", "teleop"])
        elif choice == "4":
            _run(SIM_PY, RUN_S1, ["drive", "--dry-run", "--steps", "60", "--auto-arm", "--mode", "vision_onnx"])
        elif choice == "5":
            _run(SIM_PY, RUN_S1, ["drive", "--dry-run", "--steps", "40", "--auto-arm", "--mode", "gimbal_onnx"])
        elif choice == "6":
            snap = str(EXPORTS / "live_cam.png")
            outp = str(EXPORTS / "live_check_report.json")
            _run(S1_PY, RUN_S1, ["live-check", "--real", "--seconds", "8", "--snapshot", snap, "--out", outp])
        elif choice == "7":
            _run(S1_PY, RUN_S1, ["drive", "--real", "--mode", "teleop"])
        elif choice == "8":
            _run(S1_PY, RUN_S1, ["drive", "--real", "--mode", "gimbal_onnx"])
        elif choice == "9":
            _run(S1_PY, RUN_S1, ["drive", "--real", "--mode", "vision_onnx"])
        else:
            print("[菜单] 无效编号，请重新选择。")
            continue
        try:
            input("\n按回车返回菜单...")
        except (EOFError, KeyboardInterrupt):
            return 0


if __name__ == "__main__":
    raise SystemExit(main())