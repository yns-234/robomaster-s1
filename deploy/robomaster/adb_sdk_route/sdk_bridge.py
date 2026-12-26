"""路线 A 电脑端 SDK 桥接（官方 robomaster Python SDK，默认安全门控关闭）。

路线 A：RoboMaster Lab `root_me()` 开 adb → 推 `upload.sh` → 重启响两声 →
电脑端 STA 明文 SDK 连接（`LOCAL_IP_STR=""`、`ROBOT_IP_STR="192.168.2.1"`、
`initialize(conn_type="sta")`），读取相机/云台编码器回传，下发底盘速度与云台目标。

本模块已从“调用即抛异常的占位骨架”升级为真正可用的适配器包装：
  * 默认 **不 import SDK、不打开网络/串口**；
  * `--dry-run` 只打印参数与上机步骤（不连接）；
  * 真正连接需要同时满足：配置文件 `allow_real_hardware=true`、
    `route_a.enabled=true`，并且命令行显式传 `--connect --allow-real-hardware`；
  * 连接后也不发任何运动/开火指令，只做只读探测，随后零速断开。
  * 完整的遥操作/视觉避障/云台跟踪请用 `deploy/robomaster/run_s1.py`。

用法（仓库根目录，`.venv-sim` 或真机隔离环境 `.venv-s1`）：
  python deploy/robomaster/adb_sdk_route/sdk_bridge.py --dry-run --config deploy/robomaster/bridge/config_v2.json
  python deploy/robomaster/adb_sdk_route/sdk_bridge.py --connect --allow-real-hardware --config ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_DEPLOY = Path(__file__).resolve().parents[1]
if str(_DEPLOY) not in sys.path:
    sys.path.insert(0, str(_DEPLOY))

from runtime.adapters import HardwareDisabled, RealSdkAdapter  # noqa: E402


class SdkBridgeDisabled(RuntimeError):
    """真机操作未获显式许可时抛出（保持旧名称兼容）。"""


class SdkBridgeSkeleton:
    """路线 A 桥接包装器（保留旧类名；内部委托 RealSdkAdapter）。"""

    def __init__(self, cfg: dict, *, allow_real_hardware: bool = False, sdk_loader=None):
        # 兼容传完整 config 或仅 route_a 段
        self.full_cfg = cfg
        self.route_cfg = cfg.get("route_a", cfg)
        self.allow_real_hardware = bool(allow_real_hardware and cfg.get("allow_real_hardware", True))
        self._adapter = RealSdkAdapter(self.route_cfg, allow_real_hardware=self.allow_real_hardware,
                                       sdk_loader=sdk_loader)
        self.connected = False

    def connect(self) -> dict:
        if not self.allow_real_hardware:
            raise SdkBridgeDisabled(
                "路线 A 连接被拒绝：需 config.allow_real_hardware=true、route_a.enabled=true "
                "并显式传 --allow-real-hardware。"
            )
        try:
            self._adapter.connect()
        except HardwareDisabled as exc:
            raise SdkBridgeDisabled(str(exc)) from exc
        self.connected = True
        return self._adapter.info()

    def get_image(self):
        if not self.connected:
            raise SdkBridgeDisabled("尚未 connect()")
        return self._adapter.get_image()

    def get_odometry(self) -> dict:
        if not self.connected:
            raise SdkBridgeDisabled("尚未 connect()")
        t = self._adapter.read_telemetry()
        return {
            "valid": t.valid, "age_s": t.age_s,
            "gimbal_yaw_rad": t.gimbal_yaw_rad, "gimbal_pitch_rad": t.gimbal_pitch_rad,
            "gimbal_yaw_vel_rad_s": t.gimbal_yaw_vel_rad_s,
            "gimbal_pitch_vel_rad_s": t.gimbal_pitch_vel_rad_s,
            "chassis_x_m": t.chassis_x_m, "chassis_y_m": t.chassis_y_m,
            "chassis_yaw_rad": t.chassis_yaw_rad,
        }

    def get_telemetry(self):
        if not self.connected:
            raise SdkBridgeDisabled("尚未 connect()")
        return self._adapter.read_telemetry()

    def send_body_command(self, vx: float, vy: float, wz: float) -> None:
        """低层直发（不含 SafetyGuard）；正式控制请走 run_s1.py/SafetyGuard。"""
        from runtime.protocols import RobotAction

        if not self.connected:
            raise SdkBridgeDisabled("尚未 connect()")
        self._adapter.send_action(RobotAction(vx=float(vx), vy=float(vy), wz=float(wz),
                                              armed=True, source="sdk_bridge_direct"))

    def safe_zero(self) -> None:
        if self.connected:
            self._adapter.safe_zero()

    def close(self) -> None:
        if self.connected:
            self._adapter.close()
        self.connected = False


def _load_config(config_path: Path) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if "route_a" not in cfg:
        raise SystemExit(f"[sdk-bridge] 配置 {config_path} 缺少 route_a 段")
    return cfg


def dry_run(config_path: Path) -> None:
    cfg = _load_config(config_path)
    route = cfg["route_a"]
    print("[sdk-bridge] 路线 A 离线 dry-run（未连接真机）")
    print(f"  robot_ip      : {route.get('robot_ip')}")
    print(f"  sdk_port      : {route.get('sdk_port')}（默认不通，破解后才可能监听）")
    print(f"  conn_type     : {route.get('conn_type')}")
    print(f"  local_ip      : {route.get('local_ip')!r}（空串 = 自动获取）")
    print(f"  hotspot_pw    : {'***' if route.get('hotspot_password') else '（未配置）'}")
    print(f"  enabled       : {route.get('enabled')} / allow_real_hardware={cfg.get('allow_real_hardware')}")
    print("  步骤：")
    for i, step in enumerate(route.get("steps", []), 1):
        print(f"    {i}. {step}")
    cam = route.get("camera_stream", {})
    print(f"  相机流状态    : {cam.get('status')} —— {cam.get('note', '')}")
    print("[sdk-bridge] 自检通过：未 import SDK/adb，未打开网络/串口。")


def connect_probe(config_path: Path) -> int:
    cfg = _load_config(config_path)
    route = cfg["route_a"]
    if not cfg.get("allow_real_hardware", False):
        print("[sdk-bridge] 拒绝连接：config.allow_real_hardware=false（请先读 CALIBRATION.md 并显式改为 true）。")
        return 2
    if not route.get("enabled", False):
        print("[sdk-bridge] 拒绝连接：route_a.enabled=false。")
        return 2
    br = SdkBridgeSkeleton(cfg, allow_real_hardware=True)
    try:
        info = br.connect()
        print(f"[sdk-bridge] 已连接：{info}")
        time.sleep(0.5)
        t = br.get_telemetry()
        print(f"[sdk-bridge] 遥测：valid={t.valid} age={t.age_s:.3f}s "
              f"gimbal=({t.gimbal_yaw_rad:+.3f},{t.gimbal_pitch_rad:+.3f}) rad")
        if route.get("enable_camera", True):
            try:
                img = br.get_image()
                print(f"[sdk-bridge] 相机帧：{img.shape} {img.dtype} RGB")
            except Exception as exc:  # noqa: BLE001
                print(f"[sdk-bridge] 相机取帧失败（不影响连接探测）：{type(exc).__name__}: {exc}")
        print("[sdk-bridge] 只读探测完成：未 ARM、未发送任何运动指令；现在零速断开。")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[sdk-bridge] 连接失败：{type(exc).__name__}: {exc}")
        return 2
    finally:
        try:
            br.safe_zero()
        except Exception:
            pass
        br.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="只打印参数与清单，不连接")
    ap.add_argument("--config", type=Path,
                    default=REPO_ROOT / "deploy" / "robomaster" / "bridge" / "config_v2.json")
    ap.add_argument("--connect", action="store_true", help="只读连接探测（需门控+--allow-real-hardware）")
    ap.add_argument("--allow-real-hardware", action="store_true", help="显式确认真机连接许可")
    args = ap.parse_args()

    if args.connect:
        if not args.allow_real_hardware:
            print("[sdk-bridge] --connect 需要同时传 --allow-real-hardware（并满足配置门控）。")
            sys.exit(2)
        sys.exit(connect_probe(args.config))
    if args.dry_run:
        dry_run(args.config)
        return
    ap.print_help()
    sys.exit(0)


if __name__ == "__main__":
    main()