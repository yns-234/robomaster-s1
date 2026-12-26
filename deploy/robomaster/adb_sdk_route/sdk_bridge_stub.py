#!/usr/bin/env python3
"""路线 A（破解 adb / 官方 SDK）桥接占位 —— **默认禁用，不执行任何真机操作**。

本模块：
  * 不 import 任何官方 SDK / adb 客户端；
  * 不打开串口 / 网络 / shell；
  * 只打印连接参数与上机前检查清单，随后以非零码退出。

未来若确认走路线 A（风险自负，先备机/仿真验证），再在本目录补真正实现：
读取相机 / 里程计 / IMU 回传，下发底盘速度指令，接 PC 侧 Agent / MCP。

参考资料（来自长期记录）：OpenCSG csg-robomaster、EET-China a74632。
"""

from __future__ import annotations

import argparse
import sys

# 连接参数占位（真机记录，不据此发起任何连接）。
ROBOT_IP: str = "192.168.2.1"
ROBOT_HOTSPOT_PASSWORD: str = "12341234"
CONN_TYPE: str = "sta"
SDK_PORT: int = 40923  # 默认不通，破解后才可能监听

CHECKLIST = [
    "已有用户本人对变砖/失保风险的确认；",
    "完成路线 B 支架悬空与低速验证，方向/符号/延迟已核对；",
    "备份原厂固件，记录可回滚步骤；",
    "隔离场地 + 人手可及急停，首步只空转不动地；",
    "Lab Python 内 root_me() 开 adb -> 推 upload.sh -> 重启响两声；",
    "电脑端 STA 连接：LOCAL_IP_STR=\"\", ROBOT_IP_STR=192.168.2.1, initialize(conn_type=\"sta\")。",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="占位参数；即使传入也不会连接真机")
    args = parser.parse_args()

    print("[sdk-stub] 路线 A 已禁用：本仓库不执行 adb / 网络 / 串口操作。")
    print(f"[sdk-stub] 占位连接参数：robot_ip={ROBOT_IP} port={SDK_PORT} "
          f"conn={CONN_TYPE} hotspot_pw=***")
    print("[sdk-stub] 上机前检查清单：")
    for item in CHECKLIST:
        print(f"  - {item}")
    if args.force:
        print("[sdk-stub] --force 被忽略：占位实现不提供任何真机控制能力。")
    sys.exit(2)


if __name__ == "__main__":
    main()
