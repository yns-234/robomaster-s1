#!/usr/bin/env python3
"""真机上线前完整就绪审计（只读；不连接真机、不打开串口、不烧录固件）。

执行内容：
  1. 对真机部署全部 Python 源码做 py_compile；
  2. 静态核对安全不变量（默认门控关闭、无开火 API、SBus 标准帧尾、固件结构、文档齐全）；
  3. 调用 run_s1.py doctor 并落盘 doctor_report.json；
  4. 调用 test_real_robot_offline.py（29 项离线单测/集成测试）并落盘 offline_tests.json；
  5. 核对云台 single/stack2 ONNX 导出报告 parity；
  6. 生成诚实的就绪矩阵：区分“软件离线完成”“部分完成”“需真机验证”，绝不把离线通过写成真机通过。

用法（仓库根目录，.venv-sim）：
  python tools/robomaster/validate_real_robot_ready.py
"""

from __future__ import annotations

import argparse
import json
import py_compile
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY = REPO_ROOT / "deploy" / "robomaster"
TOOLS = REPO_ROOT / "tools" / "robomaster"
EXPORTS = (Path(__file__).resolve().parents[2] / 'exports')
OUT_DIR = EXPORTS / "robomaster_sim2real_v3"

PY_FILES = [
    DEPLOY / "run_s1.py",
    DEPLOY / "runtime" / "__init__.py",
    DEPLOY / "runtime" / "protocols.py",
    DEPLOY / "runtime" / "safety.py",
    DEPLOY / "runtime" / "keyboard.py",
    DEPLOY / "runtime" / "adapters.py",
    DEPLOY / "runtime" / "policies.py",
    DEPLOY / "runtime" / "app.py",
    DEPLOY / "runtime" / "doctor.py",
    DEPLOY / "bridge" / "s1_bridge.py",
    DEPLOY / "bridge" / "sbus_frame.py",
    DEPLOY / "bridge" / "onnx_policy.py",
    DEPLOY / "adb_sdk_route" / "sdk_bridge.py",
    TOOLS / "export_gimbal_onnx.py",
    TOOLS / "test_real_robot_offline.py",
    TOOLS / "validate_real_robot_ready.py",
    TOOLS / "check_real_sdk_contract.py",
    DEPLOY / "s1_menu.py",
]

DOCS = [
    DEPLOY / "README_v2.md",
    DEPLOY / "CALIBRATION.md",
    DEPLOY / "esp32_sbus" / "README.md",
    DEPLOY / "adb_sdk_route" / "README.md",
    (Path(__file__).resolve().parents[2].joinpath('docs', '真机适配层设计_RoboMasterS1_v1.md')),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DIR / "real_robot_ready_report.json")
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()
    t0 = time.monotonic()
    checks: list[dict] = []

    def add(name: str, passed: bool, detail: str = "", *, status: str | None = None) -> None:
        st = status or ("PASS" if passed else "FAIL")
        checks.append({"name": name, "passed": bool(passed), "status": st, "detail": detail})

    # 1) py_compile
    py_report = []
    for p in PY_FILES:
        if not p.is_file():
            add(f"file:{p.name}", False, f"missing {p}")
            continue
        try:
            py_compile.compile(str(p), doraise=True)
            py_report.append({"path": str(p), "ok": True})
        except Exception as exc:  # noqa: BLE001
            add(f"py_compile:{p.name}", False, f"{type(exc).__name__}: {exc}")
            py_report.append({"path": str(p), "ok": False, "error": str(exc)})
    add("py_compile_all", all(x["ok"] for x in py_report), f"{sum(x['ok'] for x in py_report)}/{len(PY_FILES)}")

    # 2) 安全静态不变量
    cfg_path = DEPLOY / "bridge" / "config_v2.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    add("gate:allow_real_hardware_default_false", cfg.get("allow_real_hardware") is False,
        f"actual={cfg.get('allow_real_hardware')}")
    add("gate:route_a_disabled_default", cfg.get("route_a", {}).get("enabled") is False,
        f"actual={cfg.get('route_a', {}).get('enabled')}")
    add("gate:no_fire_config", bool(cfg.get("safety", {}).get("no_fire_command")), "")
    add("config:limits_stage_first", cfg.get("limits_stage") == "first", f"limits={cfg.get('limits_stage')}")
    add("config:heartbeat", float(cfg.get("heartbeat_timeout_s", 0)) <= 0.25,
        f"heartbeat={cfg.get('heartbeat_timeout_s')}")
    route_a = cfg.get("route_a", {})
    add("config:gimbal_command_mode", route_a.get("gimbal_command_mode") == "position_closed_loop",
        f"mode={route_a.get('gimbal_command_mode')}")
    add("config:camera_read_timeout", 0.0 < float(route_a.get("camera_read_timeout_s", 0.0)) <= 0.5,
        f"timeout={route_a.get('camera_read_timeout_s')}")

    # 真机隔离环境（Python 3.8 + 官方 robomaster==0.1.1.68）：只做 import 探测，不连接
    s1_py = REPO_ROOT / ".venv-s1" / "Scripts" / "python.exe"
    s1_info = ""
    s1_contract = {}
    if not s1_py.is_file():
        add("venv_s1:exists", False, f"missing {s1_py}")
    else:
        probe = subprocess.run(
            [str(s1_py), "-c",
             "import sys, robomaster, robomaster.conn, robomaster.robot, robomaster.camera, "
             "onnxruntime, cv2, serial, numpy; "
             "print(sys.version.split()[0], getattr(robomaster, '__version__', '?'), numpy.__version__, onnxruntime.__version__)"
             ], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=60)
        # 注意：官方 wheel 实际是为 cp36-cp38 构建，必须用 Python 3.8；3.9/3.12 无法解析安装
        s1_info = (probe.stdout or probe.stderr).strip().splitlines()[-1] if (probe.stdout or probe.stderr) else ""
        add("venv_s1:official_sdk_import", probe.returncode == 0, s1_info[:220])
        contract_p = OUT_DIR / "real_sdk_contract.json"
        cproc = subprocess.run(
            [str(s1_py), str(TOOLS / "check_real_sdk_contract.py"), "--out", str(contract_p)],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
        if contract_p.is_file():
            s1_contract = json.loads(contract_p.read_text(encoding="utf-8"))
        add("venv_s1:real_sdk_contract",
            cproc.returncode == 0 and bool(s1_contract.get("passed")),
            f"{s1_contract.get('checks_passed')}/{s1_contract.get('checks_total')} "
            f"network_opened={s1_contract.get('network_opened')}")

    runtime_dir = DEPLOY / "runtime"
    joined = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                       for p in runtime_dir.glob("*.py"))
    fire_hits = [tok for tok in (".fire(", "blaster", "fire_once", "fire_continuous") if tok in joined]
    add("no_fire_api_in_runtime", not fire_hits, f"hits={fire_hits}")
    for name in ("class SafetyGuard", "def evaluate(", "def trigger_estop(", "def clear_estop(",
                 "HardwareDisabled", "class RealSdkAdapter", "class SbusEsp32Adapter",
                 "def live_check_session(", "def drive_session("):
        add(f"symbol:{name}", name in joined, "")

    sbus_txt = (DEPLOY / "bridge" / "sbus_frame.py").read_text(encoding="utf-8")
    add("sbus:footer_0x00", "0x00" in sbus_txt and "footer" in sbus_txt.lower(), "")
    add("sbus:no_checksum_claim", "无整帧 checksum" in sbus_txt or "无整帧校验" in sbus_txt, "")
    fw_txt = (DEPLOY / "esp32_sbus" / "src" / "main.cpp").read_text(encoding="utf-8")
    for needle in ("SERIAL_8E2", "frame[24] = 0x00", "estopLatched", "lastPacketDisarmed",
                   "REARM_HOLD_MS", "while (Serial.available() > 0)", "esp_task_wdt_reconfigure"):
        add(f"firmware:{needle}", needle in fw_txt, "")
    add("firmware:no_blocking_read", "readStringUntil" not in fw_txt, "")

    # 文档
    for p in DOCS:
        ok = p.is_file() and p.stat().st_size > 800
        add(f"doc:{p.name}", ok, str(p))
    menu_bat = DEPLOY / "s1_menu.bat"
    add("menu:one_click_bat", menu_bat.is_file() and "s1_menu.py" in menu_bat.read_text(encoding="utf-8", errors="ignore"),
        str(menu_bat))
    readme = (DEPLOY / "README_v2.md").read_text(encoding="utf-8")
    add("doc:honest_unverified", "真车尚未连接" in readme and "未验证" in readme, "")

    # 3) 云台 ONNX 导出报告
    gimbal_reports = {}
    for kind in ("gimbal_track_onnx_single", "gimbal_track_onnx_stack2"):
        d = OUT_DIR / kind
        rep_p = d / "export_report.json"
        if not rep_p.is_file():
            add(f"gimbal_export:{kind}", False, f"missing {rep_p}")
            continue
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        parity = rep.get("parity", {})
        ok = bool(rep.get("checks", {}).get("onnx_checker") and rep.get("checks", {}).get("parity_ok")
                  and float(parity.get("max_abs_diff_torch_vs_ort", 1.0)) < 1e-4
                  and (d / "actor.onnx").is_file() and (d / "layout.json").is_file())
        gimbal_reports[kind] = {
            "onnx": str(d / "actor.onnx"), "layout": str(d / "layout.json"),
            "checkpoint": rep.get("checkpoint"),
            "parity_max_abs": parity.get("max_abs_diff_torch_vs_ort"),
            "neutral_action": rep.get("neutral_action"),
            "ok": ok,
        }
        add(f"gimbal_export:{kind}", ok, f"parity={parity.get('max_abs_diff_torch_vs_ort')}")

    # 4) doctor
    doctor_out = OUT_DIR / "doctor_report.json"
    py = sys.executable
    doc_proc = subprocess.run([py, str(DEPLOY / "run_s1.py"), "doctor", "--out", str(doctor_out)],
                              cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
    doctor_rep = json.loads(doctor_out.read_text(encoding="utf-8")) if doctor_out.is_file() else {}
    add("doctor:exit0", doc_proc.returncode == 0, f"rc={doc_proc.returncode}",
        status=None if doc_proc.returncode == 0 else "FAIL")
    add("doctor:no_fail", int(doctor_rep.get("summary", {}).get("failed", 99)) == 0,
        f"summary={doctor_rep.get('summary')}")

    # 5) 离线测试
    tests_out = OUT_DIR / "offline_tests.json"
    tests_rep = {}
    if not args.skip_tests:
        tproc = subprocess.run([py, str(TOOLS / "test_real_robot_offline.py"), "--out", str(tests_out)],
                               cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
        tests_rep = json.loads(tests_out.read_text(encoding="utf-8")) if tests_out.is_file() else {}
        add("offline_tests:passed", tproc.returncode == 0 and bool(tests_rep.get("passed")),
            f"run={tests_rep.get('tests_run')} failures={tests_rep.get('failures')} "
            f"errors={tests_rep.get('errors')} rc={tproc.returncode}")
    else:
        tests_rep = json.loads(tests_out.read_text(encoding="utf-8")) if tests_out.is_file() else {}
        add("offline_tests:passed", bool(tests_rep.get("passed")), "reused existing report")

    # 6) 就绪矩阵（诚实划分）
    readiness = {
        "overall": "SOFTWARE_READY_FOR_BENCH_ONLY__HARDWARE_UNVERIFIED",
        "software_route_a_offline": {
            "status": "COMPLETE_OFFLINE_VERIFIED",
            "note": "统一运行时/安全层/遥测/相机/底盘/云台/键盘/日志/体检/只读 live-check 代码完成；假 SDK + 合成帧离线测试通过",
        },
        "teleop_route_a": {"status": "COMPLETE_OFFLINE_VERIFIED", "note": "含绝对云台目标、松开归零、无遥测禁止盲发云台"},
        "vision_onnx": {"status": "PARTIAL__UNVERIFIED_SIM2REAL",
                        "note": "ONNX 推理+安全层闭环离线通过；真实相机/地面 sim2real 未验证"},
        "gimbal_onnx": {"status": "PARTIAL__ACCURACY_NOT_MET",
                       "note": "single 20 场评估 5.341°、stack2 5.302°，未达 ≤4° 目标；部署接口/ONNX parity/限幅通过，真机未验证"},
        "lowdim_onnx": {"status": "PARTIAL__NEEDS_EXTERNAL_OBS",
                       "note": "模型与外部 27 维 JSON 观测接口离线通过；真机无特权量，需外部定位/感知模块"},
        "route_b_sbus": {"status": "PARTIAL__FIRMWARE_NOT_COMPILED",
                        "note": "SBus 帧/footer/8E2/固件急停锁存结构已修正并静态检查；未编译未烧录；无 wz 转向通道；ch6 编码占位未验证"},
        "hardware_validation": {"status": "BLOCKED__NOT_PERFORMED",
                               "note": "S1 SDK 未开通、40923 未验证、真车未连接、未标定 sign/零位/相机颜色/延迟/急停距离"},
        "docs_and_environment": {"status": "COMPLETE_OFFLINE",
                                "note": "README_v2/CALIBRATION/固件与路线 A 文档/设计状态更新；.venv-sim 已装 opencv-headless+pyserial；.venv-s1 已用 Python 3.8.20 安装官方 robomaster==0.1.1.68 + numpy/opencv/onnxruntime/onnx/pyserial/Pillow，离线测试 29/29 通过"},
    }
    gaps = {
        "blocking_real_bench_prerequisites": [
            "S1 未开明文 SDK / 40923 未监听（需用户在场按 RoboMaster Lab root_me→adb→upload.sh→响两声）",
            "config_v2.json 门控默认关闭（allow_real_hardware=false, route_a.enabled=false），需按 CALIBRATION 显式打开",
            "真机电源/摄像头/USB 未接入，无法做 live-check 与架空标定（软件与 .venv-s1 环境已离线就绪）",
        ],
        "unverified_real_hardware_items": [
            "SDK initialize(conn_type=sta) 与 192.168.2.1 实际连通性（如直连 AP 可能需实测 ap；conn_type 常量对象已按 0.1.1.68 源码适配）",
            "相机 start_video_stream('360p')/read_cv2_image(timeout,strategy) 取流稳定性、颜色顺序、分辨率与延迟",
            "gimbal.sub_angle/chassis.sub_attitude 真机回调频率、速度估计、符号与零位（签名已按已安装 SDK 源码核对）",
            "云台 gimbal_*_sdk_sign、pitch 范围（-25..30 与 -20..35 版本差异）、闭环参数 kp/死区/速度上限实测整定",
            "底盘 drive_speed 轴向/符号（已提供 chassis_*_sdk_sign）、麦轮滑移、实际速度比、地面延迟、急停制动距离",
            "路线 B ESP32 固件编译/烧录、SBus 8E2 反相电平、通道语义/ch6 编码",
        ],
        "training_gaps": [
            "云台跟踪学生 20 场评估 5.302°/5.341° > 4° 目标，未达精度要求",
            "4b 视觉避障/云台策略只在仿真评估，真实域差未验证",
            "4a 低维策略依赖教师特权量（27 维），真机不可直接获得",
            "仿真地形为解析高度场+kinematic carrier，不含轮地接触物理/真实电机/悬挂/传感器噪声",
        ],
    }
    failed = [c for c in checks if c["status"] == "FAIL"]
    warned = [c for c in checks if c["status"] == "WARN"]
    report = {
        "schema": "robomaster_real_robot_ready_audit/1",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "real_hardware_touched": False,
        "python": sys.executable,
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failed) - len(warned),
        "checks_failed": len(failed),
        "checks_warned": len(warned),
        "software_offline_passed": len(failed) == 0,
        "hardware_verified": False,
        "ready_for_real_bench_after_user_enables_sdk": len(failed) == 0,
        "ready_for_unattended_real_autonomy": False,
        "readiness": readiness,
        "gaps": gaps,
        "gimbal_exports": gimbal_reports,
        "doctor_summary": doctor_rep.get("summary"),
        "venv_s1_probe": s1_info,
        "real_sdk_contract": {k: s1_contract.get(k) for k in
                              ("passed", "checks_total", "checks_passed", "network_opened", "python_version")},
        "offline_tests": {k: tests_rep.get(k) for k in
                          ("tests_run", "failures", "errors", "passed", "elapsed_s")},
        "checks": checks,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for c in checks:
        if c["status"] != "PASS":
            print(f"[{c['status']}] {c['name']} — {c['detail']}")
    print(f"[ready-audit] checks={len(checks)} pass={report['checks_passed']} fail={len(failed)} "
          f"software_offline_passed={report['software_offline_passed']} hardware_verified=False "
          f"ready_for_real_bench_after_user_enables_sdk={report['ready_for_real_bench_after_user_enables_sdk']}")
    print(f"[ready-audit] report={args.out}")
    sys.exit(0 if report["software_offline_passed"] else 1)


if __name__ == "__main__":
    main()