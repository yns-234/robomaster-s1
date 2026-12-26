#!/usr/bin/env python3
"""S1 真机标定辅助：解析桥接 JSONL 日志，生成标定记录骨架。

**不连接真机、不打开串口/网络、不发任何运动指令。** 只做日志统计与模板填充。

输入：桥接服务写出的 JSONL（默认 `logs/robomaster_s1/bridge/bridge_<时间戳>.jsonl`），
每行字段：`ts, source, reason, vx, vy, wz, enable, estop, channels`。

输出：基于 `deploy/robomaster/calibration_template.json` 填好命令侧统计的标定 JSON；
实测速度/制动距离/延迟等需要人工现场测量的字段保留为空，按 `CALIBRATION.md` 补填。

用法（仓库根目录，`.venv-sim`）：

    # 生成一份空模板
    python tools/robomaster/calibrate_s1.py init-template --out my_calibration.json

    # 分析桥接日志，生成标定记录骨架
    python tools/robomaster/calibrate_s1.py analyze ^
        --log logs/robomaster_s1/bridge/bridge_20261220_200000.jsonl ^
        --out my_calibration.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from tasks.paths import REPO_ROOT

TEMPLATE_PATH = REPO_ROOT / "deploy" / "robomaster" / "calibration_template.json"


def load_template() -> dict:
    if not TEMPLATE_PATH.is_file():
        raise SystemExit(f"[calibrate] 模板不存在：{TEMPLATE_PATH}")
    return json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))


def parse_log(log_path: Path) -> list[dict]:
    """读取桥接 JSONL；跳过空行/坏行，返回记录列表。"""
    records: list[dict] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "min": None, "max": None, "std": None}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "std": round(statistics.pstdev(values), 4) if len(values) > 1 else 0.0,
    }


def summarize(records: list[dict]) -> dict:
    """汇总命令侧统计：指令分布、急停/失能步数、通道范围、发包率。"""
    vx = [r["vx"] for r in records if "vx" in r]
    vy = [r["vy"] for r in records if "vy" in r]
    wz = [r["wz"] for r in records if "wz" in r]
    estop = [r for r in records if r.get("estop")]
    disarmed = [r for r in records if not r.get("enable")]
    reasons: dict[str, int] = {}
    for r in records:
        reasons[r.get("reason", "?")] = reasons.get(r.get("reason", "?"), 0) + 1

    channels = [c for r in records for c in r.get("channels", [])]
    ts = [r["ts"] for r in records if "ts" in r]
    duration_s = (max(ts) - min(ts)) if len(ts) > 1 else 0.0
    hz = round(len(records) / duration_s, 2) if duration_s > 0 else None

    return {
        "total_steps": len(records),
        "duration_s": round(duration_s, 3),
        "packet_rate_hz": hz,
        "reason_counts": reasons,
        "estop_steps": len(estop),
        "disarmed_steps": len(disarmed),
        "cmd_vx": _stats(vx),
        "cmd_vy": _stats(vy),
        "cmd_wz": _stats(wz),
        "channel_min": min(channels) if channels else None,
        "channel_max": max(channels) if channels else None,
    }


def analyze(log_path: Path, out_path: Path) -> dict:
    if not log_path.is_file():
        raise SystemExit(f"[calibrate] 日志不存在：{log_path}")
    records = parse_log(log_path)
    summary = summarize(records)

    template = load_template()
    template["meta"]["date"] = (
        Path(log_path).stem.replace("bridge_", "")
    )
    template["open_issues"] = [
        "实测速度/制动距离/延迟需现场测量后补填（见 CALIBRATION.md）。",
        f"日志统计：{summary['total_steps']} 步，{summary['duration_s']} s，"
        f"急停 {summary['estop_steps']} 步，失能 {summary['disarmed_steps']} 步。",
    ]
    # 命令侧统计挂到模板旁注，便于回填 speed_mapping / adopted_limits。
    template["_log_summary"] = summary

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("init-template", help="生成一份空标定模板")
    p1.add_argument("--out", type=Path, required=True)

    p2 = sub.add_parser("analyze", help="分析桥接日志并生成标定骨架")
    p2.add_argument("--log", type=Path, required=True)
    p2.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()

    if args.cmd == "init-template":
        template = load_template()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[calibrate] 模板已写出：{args.out}")
    else:
        summary = analyze(args.log, args.out)
        print(f"[calibrate] 标定骨架已写出：{args.out}")
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
