#!/usr/bin/env python3
"""在真机隔离环境 .venv-s1 中核对官方 robomaster==0.1.1.68 的 API 契约（纯离线，不联网）。

用法（用 .venv-s1\\Scripts\\python.exe 运行）：
  python tools/robomaster/check_real_sdk_contract.py --out <json>
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY = REPO_ROOT / "deploy" / "robomaster"
if str(DEPLOY) not in sys.path:
    sys.path.insert(0, str(DEPLOY))

from runtime import adapters as rt_adapters  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    t0 = time.monotonic()
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    sdk = rt_adapters._load_real_sdk()
    add("loader:conn_module", getattr(sdk, "conn", None) is not None,
        str(getattr(sdk.conn, "CONNECTION_WIFI_STA", None)))
    add("constant:sta", getattr(sdk.conn, "CONNECTION_WIFI_STA", None) == "sta", repr(getattr(sdk.conn, "CONNECTION_WIFI_STA", None)))
    add("constant:ap", getattr(sdk.conn, "CONNECTION_WIFI_AP", None) == "ap", repr(getattr(sdk.conn, "CONNECTION_WIFI_AP", None)))
    add("constant:free", getattr(sdk.robot, "FREE", None) == "free", repr(getattr(sdk.robot, "FREE", None)))

    init_sig = inspect.signature(sdk.robot.Robot.initialize)
    add("api:Robot.initialize(conn_type)", "conn_type" in init_sig.parameters, str(init_sig))
    mode_sig = inspect.signature(sdk.robot.Robot.set_robot_mode)
    add("api:Robot.set_robot_mode(mode)", "mode" in mode_sig.parameters, str(mode_sig))
    ch_mod = __import__("robomaster.chassis", fromlist=["Chassis"])
    ch_sig = inspect.signature(ch_mod.Chassis.drive_speed)
    add("api:Chassis.drive_speed(x,y,z,timeout)",
        all(k in ch_sig.parameters for k in ("x", "y", "z", "timeout")), str(ch_sig))
    gm_mod = __import__("robomaster.gimbal", fromlist=["Gimbal"])
    gm_drive_sig = inspect.signature(gm_mod.Gimbal.drive_speed)
    gm_move_sig = inspect.signature(gm_mod.Gimbal.moveto)
    gm_sub_sig = inspect.signature(gm_mod.Gimbal.sub_angle)
    add("api:Gimbal.drive_speed(pitch_speed,yaw_speed)",
        all(k in gm_drive_sig.parameters for k in ("pitch_speed", "yaw_speed")), str(gm_drive_sig))
    add("api:Gimbal.moveto(pitch,yaw,pitch_speed,yaw_speed)",
        all(k in gm_move_sig.parameters for k in ("pitch", "yaw", "pitch_speed", "yaw_speed")), str(gm_move_sig))
    add("api:Gimbal.sub_angle(freq,callback)",
        all(k in gm_sub_sig.parameters for k in ("freq", "callback")), str(gm_sub_sig))

    cam_mod = sdk.camera
    cam_start_sig = inspect.signature(cam_mod.EPCamera.start_video_stream)
    cam_read_sig = inspect.signature(cam_mod.Camera.read_cv2_image)
    add("api:EPCamera.start_video_stream(display,resolution)",
        "resolution" in cam_start_sig.parameters, str(cam_start_sig))
    add("camera:STREAM_360P", getattr(cam_mod, "STREAM_360P", None) == "360p", repr(getattr(cam_mod, "STREAM_360P", None)))
    add("api:Camera.read_cv2_image(timeout,strategy)",
        all(k in cam_read_sig.parameters for k in ("timeout", "strategy")), str(cam_read_sig))

    # 用真实 conn.SdkConnection.request_connection 验证 sta/ap 分支（替换 switch_remote_route，不发送任何网络包）
    sdk.robomaster.config.LOCAL_IP_STR = ""
    sdk.robomaster.config.ROBOT_IP_STR = "192.168.2.1"
    c = sdk.conn.SdkConnection()
    sent = []

    def fake_switch(msg, remote_addr, timeout=5):
        sent.append(tuple(remote_addr))
        return True, "192.168.2.23"

    c.switch_remote_route = fake_switch
    try:
        res = c.request_connection(201, sdk.conn.CONNECTION_WIFI_STA, "udp")
    finally:
        c.close()
    add("conn:sta_branch_no_exception", isinstance(res, tuple) and len(res) == 3, repr(res))
    if isinstance(res, tuple) and len(res) == 3:
        add("conn:sta_remote_addr_192.168.2.1:20020", res[2] == ("192.168.2.1", 20020), repr(res[2]))
        add("conn:sta_local_ip_from_handshake", isinstance(res[1], tuple) and res[1][0] == "192.168.2.23", repr(res[1]))
    add("conn:proxy_addr_30030", sent == [("192.168.2.1", 30030)], repr(sent))

    # 旧式普通 str 与 SDK 常量不是同一对象（解释为何必须归一化）
    raw = "".join(["s", "t", "a"])
    add("conn:raw_str_identity_is_false_documented", raw is not sdk.conn.CONNECTION_WIFI_STA,
        "SDK 用 is 比较，因此适配器必须传 SDK 常量对象")

    passed = sum(1 for x in checks if x["passed"])
    report = {
        "schema": "robomaster_real_sdk_contract/1",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "network_opened": False,
        "passed": passed == len(checks),
        "checks_total": len(checks),
        "checks_passed": passed,
        "checks": checks,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for ch in checks:
        print(("[PASS] " if ch["passed"] else "[FAIL] ") + ch["name"] + (" — " + ch["detail"] if ch["detail"] else ""))
    print(f"[sdk-contract] passed={passed}/{len(checks)} network_opened=False python={report['python_version']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())