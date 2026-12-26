#!/usr/bin/env python3
"""动力学响应阶跃测试（离线 MuJoCo 直连，不连真机）。

四项阶跃响应，输出 CSV + PNG + JSON 验收数据到 exports v2 `response_tests/`：

  A. 直线速度阶跃：act_bx 指令 0.30 m/s，记录 base_x 速度/位移；
  B. 转向角速度阶跃：act_byaw 指令 0.60 rad/s，记录 base_yaw 角速度/角度；
  C. 云台 yaw 位置阶跃：act_gyaw 目标 1.00 rad，记录 gimbal_yaw 角度/角速度；
  D. 云台 pitch 位置阶跃：act_gpitch 目标 0.30 rad，记录 gimbal_pitch 角度/角速度。

说明：
  * 直接用 `mujoco.MjModel` 加载 `assets/robomaster/robomaster_s1.xml`；
    若阶段 B 的 `robomaster_s1_v2.xml` 已落盘，可用 `--xml` 指定优先使用。
  * 仅仿真动力学响应；真机响应需上机标定（见 CALIBRATION.md）。
  * 云台限位/限速：yaw 控制 ±250°/机械 ±270°，pitch 控制 -20°~+35°/机械
    -24°~+41°，最大转速 540°/s（9.42 rad/s）；本测试目标值在限位内。

用法（仓库根目录，`.venv-sim`）：

    python tools/robomaster/response_tests.py \
        --out "exports/robomaster_sim2real_v2/response_tests"
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XML = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1.xml"
DT = 0.002
T_S = 2.0
N_STEPS = int(T_S / DT)

ACT_BX, ACT_BY, ACT_BYAW, ACT_GYAW, ACT_GPITCH = range(5)
J_X, J_Y, J_YAW, J_GYAW, J_GPITCH = range(5)


def _fresh_data(model: mujoco.MjModel) -> mujoco.MjData:
    d = mujoco.MjData(model)
    mujoco.mj_resetData(model, d)
    return d


def _record(model, data, joint: int, qpos: list[float], qvel: list[float], t: list[float]) -> None:
    adr = model.joint(joint).qposadr[0]
    qpos.append(float(data.qpos[adr]))
    qvel.append(float(data.qvel[adr]))
    t.append(float(data.time))


def _step_until(model, data, ctrl: np.ndarray, n: int, joint: int,
                qpos: list[float], qvel: list[float], t: list[float]) -> None:
    data.ctrl[:] = ctrl
    for _ in range(n):
        mujoco.mj_step(model, data)
        _record(model, data, joint, qpos, qvel, t)


def _metrics(t: np.ndarray, y: np.ndarray, target: float, kind: str) -> dict:
    """简易阶跃指标：稳态值、稳态误差、超调、上升时间（10%→90%）。"""
    ss = float(np.mean(y[-int(len(y) * 0.2):]))
    err = ss - target
    if target > 0:
        over = float((y.max() - target) / target) if y.max() > target else 0.0
    else:
        over = 0.0
    rise = None
    if kind == "velocity":
        lo, hi = 0.1 * target, 0.9 * target
        idx_lo = np.argmax(y >= lo) if np.any(y >= lo) else None
        idx_hi = np.argmax(y >= hi) if np.any(y >= hi) else None
        if idx_lo is not None and idx_hi is not None and idx_hi > idx_lo:
            rise = float(t[idx_hi] - t[idx_lo])
    return {"target": target, "steady_state": ss, "steady_state_error": err,
            "overshoot": over, "rise_time_10_90_s": rise,
            "max_abs": float(np.max(np.abs(y)))}


def run_test(model: mujoco.MjModel, name: str, ctrl: np.ndarray, joint: int,
             kind: str, target: float) -> dict:
    data = _fresh_data(model)
    t, qpos, qvel = [], [], []
    # 0.05s 静息后施加阶跃
    _step_until(model, data, np.zeros(model.nu), int(0.05 / DT), joint, qpos, qvel, t)
    _step_until(model, data, ctrl, N_STEPS - int(0.05 / DT), joint, qpos, qvel, t)
    t_a = np.array(t)
    y = np.array(qvel if kind == "velocity" else qpos)
    metrics = _metrics(t_a, y, target, kind)
    metrics["name"] = name
    metrics["kind"] = kind
    return {"t": t_a.tolist(), "qpos": qpos, "qvel": qvel, "metrics": metrics}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xml", type=Path, default=DEFAULT_XML, help="MuJoCo XML 路径")
    ap.add_argument("--out", type=Path, required=True, help="输出目录")
    args = ap.parse_args()

    xml_path = Path(args.xml).resolve()
    if not xml_path.is_file():
        raise SystemExit(f"[response] XML 不存在：{xml_path}")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    model.opt.timestep = DT

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    tests = [
        ("A_straight_vx_step", np.array([0.30, 0.0, 0.0, 0.0, 0.0]), J_X, "velocity", 0.30),
        ("B_yaw_wz_step", np.array([0.0, 0.0, 0.60, 0.0, 0.0]), J_YAW, "velocity", 0.60),
        ("C_gimbal_yaw_step", np.array([0.0, 0.0, 0.0, 1.00, 0.0]), J_GYAW, "position", 1.00),
        ("D_gimbal_pitch_step", np.array([0.0, 0.0, 0.0, 0.0, 0.30]), J_GPITCH, "position", 0.30),
    ]

    results: dict[str, dict] = {}
    for name, ctrl, joint, kind, target in tests:
        res = run_test(model, name, ctrl, joint, kind, target)
        results[name] = res
        # CSV
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "qpos", "qvel"])
            for ti, qp, qv in zip(res["t"], res["qpos"], res["qvel"]):
                w.writerow([f"{ti:.4f}", f"{qp:.6f}", f"{qv:.6f}"])
        print(f"[response] {name}: {res['metrics']}")

    # PNG 曲线
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (name, res) in zip(axes.flat, results.items()):
        t = np.array(res["t"])
        y = np.array(res["qvel"] if res["metrics"]["kind"] == "velocity" else res["qpos"])
        ax.plot(t, y, label="achieved")
        ax.axhline(res["metrics"]["target"], ls="--", color="r", label="target")
        ax.set_title(name)
        ax.set_xlabel("t (s)")
        ax.set_ylabel("velocity (rad/s|m/s)" if res["metrics"]["kind"] == "velocity" else "position (rad)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "response_curves.png", dpi=130)
    plt.close(fig)

    summary = {
        "xml": str(xml_path),
        "timestep_s": DT,
        "duration_s": T_S,
        "note": "MuJoCo 直连阶跃响应；真机响应需上机标定。云台目标值在官方控制/机械限位内。",
        "tests": {name: res["metrics"] for name, res in results.items()},
    }
    (out / "response_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[response] wrote {out}")


if __name__ == "__main__":
    main()
