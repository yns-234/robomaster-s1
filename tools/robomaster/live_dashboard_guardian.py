#!/usr/bin/env python3
"""Resident dashboard guardian for the v4 RoboMaster training watch.

Every ``--interval`` seconds (default 45, within the 30-60 s window) it:

* reads Stage-C (gimbal-track distill), Stage-B (vision hard distill) and
  Stage-A (gimbal v4 eval) results from their journals / reports / eval JSONs;
* snapshots the live process table (trainings, viewer, play window) via psutil;
* embeds ``window_latest.png`` and a v4 CAD model preview into ``dashboard.png``
  (clean 1920x1080-style layout, Chinese font, separate process-table panel) and
  writes a matching ``dashboard.html``;
* writes ``status.json`` with real iter / loss / eval metrics / screenshot paths.

The guardian only reads and renders -- it never kills another process. Every
cycle is wrapped in try/except so a single bad file or render cannot take it
down. It exits at ``--stop-hour`` (local, default 08:00) or on a stop file.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPORTS = (Path(__file__).resolve().parents[2] / 'exports')
STAGE_C_ROOT = EXPORTS / "robomaster_gimbal_track"
STAGE_B_ROOT = EXPORTS / "robomaster_vision_4c_hard"
STAGE_A_EVAL = EXPORTS / "robomaster_gimbal" / "v4_eval" / "eval_gimbal.json"
PREVIEW_ROOT = EXPORTS / "robomaster_model_cad" / "previews"
LIVE_DIR = PREVIEW_ROOT / "live"
INCIDENT_LOG = EXPORTS / "training_incident_log.md"
WATCHDOG_STATUS = EXPORTS / "watchdog_training_status.json"
VEL_WATCHDOG_STATUS = EXPORTS / "watchdog_gimbal_vel_status.json"

#: Reference Stage-C run named in the brief; all distill* dirs are scanned and
#: the newest-by-mtime journal is treated as the active run.
STAGE_C_PRIMARY = "distill_v4_224_res_bc"

PROCESS_MATCH = {
    "train_gimbal_track_distill": "StageC_train",
    "train_vision_distill_hard": "StageB_train",
    "live_view_v4": "Viewer_v4",
    "live_stageB_launcher": "StageB_launcher",
    "play.py": "play.py",
}

PREVIEW_PREF = [
    "v4_contact_sheet.png",
    "hero_frontleft.png",
    "front.png",
    "top.png",
    "v4_vision_hard_obs.png",
]

CJK_FONTS = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
             r"C:\Windows\Fonts\msyhbd.ttc"]


def _incident(msg: str) -> None:
    try:
        INCIDENT_LOG.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().isoformat(timespec="seconds")
        with INCIDENT_LOG.open("a", encoding="utf-8") as f:
            f.write(f"\n## {ts} [dashboard_guardian]\n\n- {msg}\n")
    except Exception:
        pass


def _read_json(path: Path) -> dict | None:
    try:
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8-sig", errors="ignore"))
    except Exception:
        return None


def _read_journal(path: Path) -> dict:
    iters, losses, lrs = [], [], []
    try:
        if not path.is_file():
            return {"iters": iters, "losses": losses, "lrs": lrs, "n": 0}
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "iter" in row:
                iters.append(int(row["iter"]))
                losses.append(float(row.get("loss", float("nan"))))
                lrs.append(float(row.get("lr", float("nan"))))
        return {"iters": iters, "losses": losses, "lrs": lrs, "n": len(iters)}
    except Exception:
        return {"iters": iters, "losses": losses, "lrs": lrs, "n": len(iters)}


def _log_tail(live_dir: Path, run_name: str) -> str | None:
    try:
        if not live_dir.is_dir():
            return None
        cands = [p for p in live_dir.glob("*.log")
                 if run_name in p.name or p.name.replace("distill_", "") in run_name]
        if not cands:
            return None
        cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        lines = cands[0].read_text(encoding="utf-8", errors="ignore").splitlines()
        for ln in reversed(lines):
            if ln.strip():
                return ln.strip()[-160:]
    except Exception:
        return None
    return None


def _scan_distill_runs(root: Path) -> dict[str, dict]:
    runs: dict[str, dict] = {}
    if not root.is_dir():
        return runs
    live_dir = root / "live"
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name == "live":
            continue
        if not d.name.startswith("distill"):
            continue
        journal = d / "journal.jsonl"
        report = d / "distill_report.json"
        if not journal.is_file() and not report.is_file():
            continue
        mtime = journal.stat().st_mtime if journal.is_file() else report.stat().st_mtime
        runs[d.name] = {
            "dir": str(d),
            "journal": _read_journal(journal) if journal.is_file() else None,
            "report": _read_json(report) if report.is_file() else None,
            "mtime": mtime,
            "log_tail": _log_tail(live_dir, d.name),
        }
    return runs


def _active_run(runs: dict[str, dict]) -> dict | None:
    if not runs:
        return None
    return max(runs.values(), key=lambda r: r.get("mtime") or 0)


def _read_watchdog() -> dict:
    wd = _read_json(WATCHDOG_STATUS) or {}
    vwd = _read_json(VEL_WATCHDOG_STATUS) or {}
    if not wd and not vwd:
        return {"available": False}
    # 04:26: the main watchdog (pid 29880, Stage B only) was stopped after the
    # Stage B DAgger rounds kept hanging/OOM-ing on the shared 8 GB GPU (INC-18).
    # The active guardian for Stage C is watchdog_gimbal_vel.ps1 (v4-vel rounds).
    main_pid = wd.get("pid")
    main_alive = False
    try:
        main_alive = bool(main_pid) and _alive(int(main_pid))
    except Exception:
        main_alive = False
    b_pids = list(wd.get("b_pids") or []) if main_alive else []
    times = [t for t in (wd.get("time") if main_alive else None, vwd.get("time")) if t]
    return {
        "available": True,
        "pid": vwd.get("pid") if vwd else main_pid,
        "time": max(times) if times else None,
        "c_pids": list(vwd.get("c_pids") or []) if vwd else list(wd.get("c_pids") or []) if main_alive else [],
        "b_pids": b_pids,
        "c_best": vwd.get("v_best") if vwd else wd.get("c_best"),
        "b_best": wd.get("b_best"),
        "vel_watchdog_pid": vwd.get("pid"),
        "vel_watchdog_time": vwd.get("time"),
        "main_watchdog_pid": main_pid,
        "main_watchdog_alive": main_alive,
        "note": "Stage C v4-vel watchdog is active (watchdog_gimbal_vel.ps1); main Stage-B watchdog stopped 04:26 (INC-18), Stage B frozen at round1 best",
    }


def _stage_a_metrics() -> dict:
    ej = _read_json(STAGE_A_EVAL)
    if not ej:
        return {"available": False, "eval_file": str(STAGE_A_EVAL)}
    s = ej.get("summary") or {}
    keys = ("num_episodes", "success_count", "success_rate", "mean_composite_deg",
            "mean_abs_yaw_deg", "mean_abs_pitch_deg", "p95_abs_yaw_deg",
            "p95_abs_pitch_deg", "mean_abs_yaw_tail_deg",
            "mean_abs_pitch_tail_deg", "over_limit_rate")
    return {
        "available": True,
        "created": ej.get("created"),
        "checkpoint": ej.get("checkpoint"),
        "meets_target": ej.get("meets_target"),
        "summary": {k: s.get(k) for k in keys},
        "eval_file": str(STAGE_A_EVAL),
    }


_C_ROUND_RE = re.compile(r"^distill_v4_(?:ss_round|vel_round)(\d+)$")
_C_EVAL_RE = re.compile(
    r"eval iter (\d+): mean_comp=([\d.]+)deg tail=([\d.]+) in_view=([\d.]+) gate3=([\d.]+)")
_C_BEST_RE = re.compile(r"saved best student .*\(comp=([\d.]+)deg\)")
_B_EVAL_RE = re.compile(
    r"eval iter (\d+): success=([\d.]+) collision=([\d.]+) oob=([\d.]+) timeout=([\d.]+) "
    r"final_x=([\d.]+) canonical=(\w+)")
STAGE_B_INDEPENDENT_EVAL = (STAGE_B_ROOT / "v4_eval_bc_round1" / "eval_hard.json")
STAGE_C_TARGET_DEG = 4.0


def _parse_c_live_log(log_path: Path) -> tuple[dict | None, float | None]:
    """Latest in-training eval line and latest `saved best ... (comp=Xdeg)` of a Stage-C round log."""
    last_eval, best = None, None
    try:
        if not log_path.is_file():
            return None, None
        for ln in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = _C_EVAL_RE.search(ln)
            if m:
                last_eval = {"iter": int(m.group(1)),
                             "mean_composite_deg": float(m.group(2)),
                             "tail_mean_composite_deg": float(m.group(3)),
                             "in_view_ratio": float(m.group(4)),
                             "gate_3deg_ratio": float(m.group(5))}
            m = _C_BEST_RE.search(ln)
            if m:
                best = float(m.group(1))
    except Exception:
        pass
    return last_eval, best


def _parse_b_live_log(log_path: Path) -> dict | None:
    """Latest in-training random-layout eval line of a Stage-B round log."""
    last_eval = None
    try:
        if not log_path.is_file():
            return None
        for ln in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = _B_EVAL_RE.search(ln)
            if m:
                last_eval = {"iter": int(m.group(1)),
                             "success_rate": float(m.group(2)),
                             "collision_rate": float(m.group(3)),
                             "out_of_bounds_rate": float(m.group(4)),
                             "timeout_rate": float(m.group(5)),
                             "mean_final_x": float(m.group(6)),
                             "canonical": m.group(7)}
    except Exception:
        pass
    return last_eval


def _stage_c_metrics(runs: dict[str, dict]) -> dict:
    out: dict = {"runs": runs, "active": None, "reference": None,
                 "last_eval": None, "eval_files": [], "primary_iter": None,
                 "primary_loss": None, "log_tail": None,
                 "target_deg": STAGE_C_TARGET_DEG, "meets_target": None,
                 "global_best": None, "rounds_summary": [],
                 "current_round": None, "current_round_best_deg": None,
                 "last_eval_source": None}
    live_dir = STAGE_C_ROOT / "live"
    active = _active_run(runs)
    active_name = Path(active["dir"]).name if active else None
    if active is not None:
        out["active"] = active["dir"]
        out["log_tail"] = active.get("log_tail")
        j = active.get("journal")
        if j and j["iters"]:
            out["primary_iter"] = j["iters"][-1]
            out["primary_loss"] = j["losses"][-1]
    # --- per-round best composite (report preferred, live log as fallback) ---
    rounds = {n: r for n, r in runs.items() if _C_ROUND_RE.match(n)}
    gbest = None
    parsed: dict[str, tuple[dict | None, float | None]] = {}
    for name in sorted(rounds, key=lambda n: int(_C_ROUND_RE.match(n).group(1))):
        r = rounds[name]
        k = int(_C_ROUND_RE.match(name).group(1))
        le, lb = _parse_c_live_log(live_dir / f"{name}.log")
        parsed[name] = (le, lb)
        rep = r.get("report") or {}
        rb = rep.get("best_mean_composite_deg")
        val = rb if rb is not None else lb
        out["rounds_summary"].append({
            "round": k, "name": name,
            "best_deg": round(float(val), 3) if val is not None else None,
            "finished": bool(rep), "iters": (r.get("journal") or {}).get("n"),
        })
        if val is not None and (gbest is None or float(val) < gbest["metric"]):
            gbest = {"dir": name, "metric": round(float(val), 3),
                     "checkpoint": str(Path(r["dir"]) / "student_best.pt")}
    out["global_best"] = gbest
    if gbest is not None:
        out["meets_target"] = bool(gbest["metric"] <= STAGE_C_TARGET_DEG)
        out["reference"] = rounds.get(gbest["dir"], {}).get("dir")
    # --- current round = active run when it is a round, else newest round ---
    if active_name in rounds:
        cur = active_name
    elif rounds:
        cur = max(rounds, key=lambda n: rounds[n].get("mtime") or 0)
    else:
        cur = None
    if cur is not None:
        out["current_round"] = cur
        le, lb = parsed.get(cur) or _parse_c_live_log(live_dir / f"{cur}.log")
        rep = rounds[cur].get("report") or {}
        rb = rep.get("best_mean_composite_deg")
        cur_best = rb if rb is not None else lb
        out["current_round_best_deg"] = round(float(cur_best), 3) if cur_best is not None else None
        if le is not None:
            out["last_eval"] = {
                "episodes": 24, "round": cur, "iter": le["iter"],
                "mean_composite_deg": le["mean_composite_deg"],
                "tail_mean_composite_deg": le["tail_mean_composite_deg"],
                "in_view_ratio": le["in_view_ratio"],
                "gate_3deg_ratio": le["gate_3deg_ratio"],
                "source": "in-training eval of the CURRENT round (24 eps, play=True)",
            }
            out["last_eval_source"] = str(live_dir / f"{cur}.log")
        elif rep.get("last_eval"):
            rle = rep["last_eval"]
            out["last_eval"] = {
                "episodes": rle.get("episodes"), "round": cur,
                "mean_composite_deg": rle.get("mean_composite_deg"),
                "tail_mean_composite_deg": rle.get("tail_mean_composite_deg"),
                "in_view_ratio": rle.get("in_view_ratio"),
                "gate_3deg_ratio": rle.get("gate_3deg_ratio"),
                "source": "distill_report.json last_eval of the CURRENT round",
            }
            out["last_eval_source"] = str(Path(rounds[cur]["dir"]) / "distill_report.json")
    if STAGE_C_ROOT.is_dir():
        for p in sorted(STAGE_C_ROOT.rglob("eval_track_*.json")):
            out["eval_files"].append(str(p))
    return out


def _stage_b_metrics(runs: dict[str, dict]) -> dict:
    out: dict = {"runs": runs, "active": None, "eval_files": [], "eval_hard": None,
                 "train_eval": None, "train_best_random_success": None,
                 "best_train_run": None, "primary_iter": None, "primary_loss": None,
                 "best_random_success": None, "log_tail": None}
    live_dir = STAGE_B_ROOT / "live"
    active = _active_run(runs)
    if active is not None:
        an = Path(active["dir"]).name
        out["active"] = active["dir"]
        out["log_tail"] = active.get("log_tail")
        j = active.get("journal")
        if j and j["iters"]:
            out["primary_iter"] = j["iters"][-1]
            out["primary_loss"] = j["losses"][-1]
        # current round: in-training random-layout eval (NOT the 64-episode independent eval)
        le = _parse_b_live_log(live_dir / f"{an}.log")
        rep = active.get("report") or {}
        rl = (rep.get("last_eval") or {}).get("random_layouts") or {}
        if le is not None:
            out["train_eval"] = {"round": an, **le,
                                 "source": "in-training eval of the CURRENT round (single checkpoint during DAgger)"}
        elif rl:
            out["train_eval"] = {"round": an,
                                 "success_rate": rl.get("success_rate"),
                                 "collision_rate": rl.get("collision_rate"),
                                 "out_of_bounds_rate": rl.get("out_of_bounds_rate"),
                                 "timeout_rate": rl.get("timeout_rate"),
                                 "mean_final_x": rl.get("mean_final_x"),
                                 "source": "distill_report.json last_eval of the CURRENT round"}
    # best in-training random success over all Stage-B runs (round1 best = 0.9531)
    best = None
    for name, r in runs.items():
        rep = r.get("report") or {}
        v = rep.get("best_random_success")
        if v is not None and (best is None or float(v) > best[1]):
            best = (name, float(v))
    if best is not None:
        out["train_best_random_success"] = round(best[1], 4)
        out["best_train_run"] = best[0]
        out["best_random_success"] = round(best[1], 4)
    # independent standard 64-episode held-out eval of the round1 best checkpoint
    ind = _read_json(STAGE_B_INDEPENDENT_EVAL)
    if ind:
        s = ind.get("summary") or {}
        out["eval_hard"] = {
            "label": "round1 best 独立标准 64 集评估 (v4_eval_bc_round1)",
            "episodes": 64,
            "checkpoint": ind.get("checkpoint"),
            "created": ind.get("created"),
            "success_rate": s.get("random_success_rate"),
            "collision_rate": s.get("random_collision_rate"),
            "out_of_bounds_rate": s.get("random_out_of_bounds_rate"),
            "timeout_rate": s.get("random_timeout_rate"),
            "stall_rate": s.get("random_stall_rate"),
            "mean_final_x": s.get("random_mean_final_x"),
            "mean_max_abs_y": s.get("random_mean_max_abs_y"),
            "success_max_abs_y": s.get("random_success_max_abs_y"),
            "canonical_success": s.get("canonical_success"),
            "meets_target": s.get("meets_target"),
            "source_file": str(STAGE_B_INDEPENDENT_EVAL),
        }
    if STAGE_B_ROOT.is_dir():
        for p in sorted(STAGE_B_ROOT.rglob("eval_hard.json")):
            out["eval_files"].append(str(p))
    return out


def _process_table() -> list[dict]:
    rows: list[dict] = []
    try:
        import psutil
    except Exception as e:
        _incident(f"psutil unavailable: {e!r}")
        return rows
    for p in psutil.process_iter(["pid", "name", "cmdline", "memory_info", "create_time"]):
        try:
            cmd = " ".join(p.info.get("cmdline") or [])
            if not cmd:
                continue
            match = next((label for kw, label in PROCESS_MATCH.items() if kw in cmd), None)
            if match is None:
                continue
            mem = p.info.get("memory_info")
            rows.append({
                "pid": p.info["pid"],
                "name": p.info.get("name"),
                "match": match,
                "alive": True,
                "mem_mb": round(mem.rss / 1024 / 1024, 1) if mem else None,
                "started": datetime.fromtimestamp(p.info["create_time"]).strftime(
                    "%H:%M:%S") if p.info.get("create_time") else None,
                "cmdline_tail": cmd[-160:],
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        except Exception:
            continue
    rows.sort(key=lambda r: r["pid"])
    return rows


def _read_pid_file(path: Path) -> int | None:
    try:
        if path.is_file():
            return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return None
    return None


def _alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        return False


def _pick_preview() -> Path | None:
    for name in PREVIEW_PREF:
        p = PREVIEW_ROOT / name
        if p.is_file():
            return p
    pngs = sorted(PREVIEW_ROOT.glob("*.png"), key=lambda x: x.stat().st_mtime,
                  reverse=True)
    return pngs[0] if pngs else None


def _compact_stage(stage: dict) -> dict:
    out = dict(stage)
    runs = out.get("runs")
    if isinstance(runs, dict):
        compact: dict[str, dict] = {}
        for name, info in runs.items():
            info = dict(info)
            info.pop("report", None)  # large per-eval arrays already extracted above
            j = info.get("journal")
            if isinstance(j, dict):
                info["journal"] = {
                    "n": j.get("n", 0),
                    "last_iter": j["iters"][-1] if j.get("iters") else None,
                    "last_loss": j["losses"][-1] if j.get("losses") else None,
                }
            compact[name] = info
        out["runs"] = compact
    return out


def _setup_font() -> None:
    from matplotlib import font_manager
    for fp in CJK_FONTS:
        if os.path.exists(fp):
            try:
                font_manager.fontManager.addfont(fp)
            except Exception:
                pass
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _render_dashboard(stage_c: dict, stage_b: dict, stage_a: dict,
                      procs: list[dict], runtime: dict | None,
                      watchdog: dict | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    _setup_font()
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0],
                          width_ratios=[1.05, 1.05, 1.25],
                          hspace=0.34, wspace=0.22)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alive = sum(1 for r in procs if r["alive"])
    b_alive = any(r.get("match") == "StageB_train" and r.get("alive") for r in procs)
    fig.suptitle(f"RoboMaster S1 v4 训练实时看板 · {now} · 匹配进程 {alive}/{len(procs)}",
                 fontsize=17, fontweight="bold")

    # --- Stage C loss curve (only the latest 6 v4-vel rounds; keeps legend readable) ---
    ax = fig.add_subplot(gs[0, 0])
    vel_runs: list[tuple[int, str, dict]] = []
    for name, info in stage_c["runs"].items():
        m = re.search(r"vel_round(\d+)$", name)
        if m:
            vel_runs.append((int(m.group(1)), name, info))
    vel_runs.sort(key=lambda x: x[0])
    plot_runs = [(n, info) for _, n, info in vel_runs[-6:]] or list(stage_c["runs"].items())
    for i, (name, info) in enumerate(plot_runs):
        j = info.get("journal")
        if j and j["iters"]:
            short = re.sub(r"^distill_v4_vel_round", "vel_r", name)
            ax.plot(j["iters"], j["losses"], lw=1.8,
                    label=f"{short} (n={j['n']})", color=f"C{i}")
    ax.set_title("阶段 C · 云台蒸馏 loss（最近 6 轮）", fontsize=12)
    ax.set_xlabel("iter"); ax.set_ylabel("loss"); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # --- Stage B loss curve ---
    ax = fig.add_subplot(gs[0, 1])
    for i, (name, info) in enumerate(stage_b["runs"].items()):
        j = info.get("journal")
        if j and j["iters"]:
            ax.plot(j["iters"], j["losses"], lw=1.8,
                    label=f"{name} (n={j['n']})", color=f"C{i+2}")
    ax.set_title("阶段 B · 视觉避障蒸馏 loss", fontsize=12)
    ax.set_xlabel("iter"); ax.set_ylabel("loss"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")

    # --- live window frame ---
    ax = fig.add_subplot(gs[0, 2])
    win = LIVE_DIR / "window_latest.png"
    if win.is_file():
        try:
            img = np.asarray(Image.open(win).convert("RGB"))
            ax.imshow(img)
            ax.set_title("实时视图 window_latest.png", fontsize=12)
        except Exception as e:
            ax.text(0.1, 0.5, f"窗口图读取失败: {e}", fontsize=10)
    else:
        ax.text(0.1, 0.5, "window_latest.png 尚未产出", fontsize=10)
    ax.axis("off")

    # --- model preview ---
    ax = fig.add_subplot(gs[1, 0])
    prev = _pick_preview()
    if prev and prev.is_file():
        try:
            img = np.asarray(Image.open(prev).convert("RGB"))
            ax.imshow(img)
            ax.set_title(f"v4 建模预览 · {prev.name}", fontsize=12)
        except Exception:
            ax.text(0.1, 0.5, "预览图读取失败", fontsize=10)
    else:
        ax.text(0.1, 0.5, "未找到建模预览 PNG", fontsize=10)
    ax.axis("off")

    # --- metrics text (own panel, no stacking) ---
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    lines = ["【阶段 A · v4 云台复评】"]
    if stage_a.get("available"):
        s = stage_a.get("summary") or {}
        lines += [
            f"  成功率 {s.get('success_rate')} · 回合 {s.get('num_episodes')}",
            f"  复合角 {s.get('mean_composite_deg')}°",
            f"  偏航 {s.get('mean_abs_yaw_deg')}° / 俯仰 {s.get('mean_abs_pitch_deg')}°",
            f"  尾段偏航 {s.get('mean_abs_yaw_tail_deg')}° / 俯仰 {s.get('mean_abs_pitch_tail_deg')}°",
            f"  超限率 {s.get('over_limit_rate')} · 达标 {stage_a.get('meets_target')}",
        ]
    else:
        lines.append("  尚无 v4_eval 结果")
    lines += ["", "【阶段 C 活跃】"]
    if stage_c.get("active"):
        lines.append(f"  {Path(stage_c['active']).name}")
        if stage_c.get("primary_iter") is not None:
            lines.append(f"  iter {stage_c['primary_iter']} · loss {stage_c['primary_loss']:.4f}")
        if stage_c.get("log_tail"):
            lines.append(f"  日志: {stage_c['log_tail'][:110]}")
    le = stage_c.get("last_eval") or {}
    if le:
        lines.append("  当前轮评测(24局训练内): " + " · ".join(x for x in [
            f"复合角 {le.get('mean_composite_deg'):.2f}°" if le.get("mean_composite_deg") is not None else None,
            f"入镜率 {le.get('in_view_ratio'):.2f}" if le.get("in_view_ratio") is not None else None,
            f"3°命中 {le.get('gate_3deg_ratio'):.2f}" if le.get("gate_3deg_ratio") is not None else None,
        ] if x))
    gb = stage_c.get("global_best") or {}
    if gb:
        lines.append(f"  累计最佳 {gb.get('metric')}° ({gb.get('dir')}) · 目标≤{stage_c.get('target_deg')}° 达标={stage_c.get('meets_target')}")
    if stage_c.get("current_round_best_deg") is not None:
        lines.append(f"  当前轮 {Path(stage_c.get('current_round') or '').name} 最佳 {stage_c.get('current_round_best_deg')}°")
    lines += ["", "【阶段 B 活跃】" if b_alive else "【阶段 B 已冻结 · 最佳 round1】"]
    if b_alive and stage_b.get("active"):
        lines.append(f"  {Path(stage_b['active']).name}")
        if stage_b.get("primary_iter") is not None:
            lines.append(f"  iter {stage_b['primary_iter']} · loss {stage_b['primary_loss']:.4f}")
        if stage_b.get("log_tail"):
            lines.append(f"  日志: {stage_b['log_tail'][:110]}")
    elif not b_alive:
        lines.append("  无训练进程 · 已冻结于 round1 best")
    bh = stage_b.get("eval_hard") or {}
    if bh:
        lines.append("  ★round1 best 独立标准64集: " + " · ".join(x for x in [
            f"成功率 {bh.get('success_rate', 0):.3f}",
            f"碰撞 {bh.get('collision_rate', 0):.3f}",
            f"出界 {bh.get('out_of_bounds_rate', 0):.3f}",
            f"达标 {bh.get('meets_target')}",
        ] if x))
    te = stage_b.get("train_eval") or {}
    if te:
        lines.append(f"  {te.get('round', '?')} 训练内随机评估(iter {te.get('iter', '?')}): " + " · ".join(x for x in [
            f"成功率 {te['success_rate']:.3f}" if te.get("success_rate") is not None else None,
            f"碰撞 {te['collision_rate']:.3f}" if te.get("collision_rate") is not None else None,
            f"终点x {te['mean_final_x']:.2f}m" if te.get("mean_final_x") is not None else None,
        ] if x))
    if watchdog and watchdog.get("available"):
        lines += ["", "【训练看门狗】",
                  f"  pid={watchdog.get('pid')} time={watchdog.get('time')}",
                  f"  C pids={watchdog.get('c_pids')} B pids={watchdog.get('b_pids')}"]
    if runtime:
        lines += ["", "【Viewer_v4 运行时】",
                  f"  steps={runtime.get('steps')} episodes={runtime.get('episodes')}",
                  f"  envs={runtime.get('num_envs')} device={runtime.get('device')}",
                  f"  window_open={runtime.get('window_open')} alive={runtime.get('window_alive')}"]
    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, fontsize=8.4, va="top", linespacing=1.25)

    # --- process table (own panel) ---
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    head = f"{'PID':>7} {'标签':<16} {'内存MB':>8} {'启动':>9}"
    plines = [head, "-" * len(head)]
    for r in procs:
        plines.append(f"{r['pid']:>7} {r['match']:<16} {str(r['mem_mb']):>8} {str(r['started']):>9}")
    if not procs:
        plines.append("（未匹配到训练/视图进程）")
    ax.text(0.02, 0.98, "\n".join(plines), transform=ax.transAxes, fontsize=9.5, va="top")

    fig.savefig(LIVE_DIR / "dashboard.png", bbox_inches="tight")
    plt.close(fig)


def _render_html(stage_c: dict, stage_b: dict, stage_a: dict,
                 procs: list[dict], runtime: dict | None,
                 watchdog: dict | None) -> None:
    def rows_runs(runs: dict) -> str:
        out = []
        for name, info in runs.items():
            j = info.get("journal") or {}
            it = j.get("iters", [-1])[-1] if j.get("iters") else "-"
            out.append(f"<tr><td>{name}</td><td>{it}</td></tr>")
        return "".join(out)

    c_active = Path(stage_c["active"]).name if stage_c.get("active") else "—"
    b_alive = any(r.get("match") == "StageB_train" and r.get("alive") for r in procs)
    b_active = Path(stage_b["active"]).name if (stage_b.get("active") and b_alive) else "已冻结 (round1 best)"
    sa = stage_a.get("summary") or {}
    prev = _pick_preview()
    prev_src = "preview.png"
    if prev:
        try:
            shutil.copy2(prev, LIVE_DIR / prev_src)
        except Exception:
            prev_src = prev.name
    proc_rows = "".join(
        f"<tr><td>{r['pid']}</td><td>{r['match']}</td><td>{r['mem_mb']}</td><td>{r['started']}</td></tr>"
        for r in procs)
    _gb = stage_c.get("global_best") or {}
    _le = stage_c.get("last_eval") or {}
    c_note = ""
    if _le or _gb:
        c_note = (f"<p><b>当前轮 {Path(stage_c.get('current_round') or '').name}</b> 训练内评测(24局): "
                  f"复合角 {_le.get('mean_composite_deg')}° · 入镜 {_le.get('in_view_ratio')} · 3°命中 {_le.get('gate_3deg_ratio')}<br>"
                  f"<b>累计最佳</b> {_gb.get('metric')}° ({_gb.get('dir')}) · 目标 ≤{stage_c.get('target_deg')}° · 达标 {stage_c.get('meets_target')}</p>")
    _bh = stage_b.get("eval_hard") or {}
    _te = stage_b.get("train_eval") or {}
    b_note = ""
    if _bh or _te:
        b_note = (f"<p><b>round1 best 独立标准 64 集评估</b>: 成功率 {_bh.get('success_rate')} · 碰撞 {_bh.get('collision_rate')} · "
                  f"出界 {_bh.get('out_of_bounds_rate')} · 达标 {_bh.get('meets_target')}<br>"
                  f"<b>当前轮 {_te.get('round')} 训练内随机评估</b>: 成功率 {_te.get('success_rate')} · 碰撞 {_te.get('collision_rate')} "
                  f"(iter {_te.get('iter')})</p>")
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>S1 v4 训练看板</title><style>
body{{font-family:'Microsoft YaHei',sans-serif;margin:16px;background:#f3f5f7;color:#1a1a1a}}
h1{{font-size:20px}} .grid{{display:flex;flex-wrap:wrap;gap:16px}}
.card{{background:#fff;border-radius:10px;padding:14px;box-shadow:0 1px 4px rgba(0,0,0,.12)}}
img{{max-width:100%;border-radius:8px}} table{{border-collapse:collapse;font-size:13px}}
td,th{{padding:3px 10px;border-bottom:1px solid #eee}} th{{text-align:left}}
.muted{{color:#666;font-size:12px}}
</style></head><body>
<h1>RoboMaster S1 v4 训练实时看板 <span class="muted">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</span></h1>
<div class="grid">
<div class="card"><h3>实时视图</h3><img src="window_latest.png" alt="live"></div>
<div class="card"><h3>建模预览</h3><img src="{prev_src}" alt="preview"></div>
<div class="card"><h3>阶段 A · v4 云台复评</h3>
<table><tr><td>成功率</td><td>{sa.get('success_rate')}</td></tr>
<tr><td>复合角</td><td>{sa.get('mean_composite_deg')}°</td></tr>
<tr><td>偏航/俯仰</td><td>{sa.get('mean_abs_yaw_deg')}° / {sa.get('mean_abs_pitch_deg')}°</td></tr>
<tr><td>尾段偏航/俯仰</td><td>{sa.get('mean_abs_yaw_tail_deg')}° / {sa.get('mean_abs_pitch_tail_deg')}°</td></tr>
<tr><td>超限率/达标</td><td>{sa.get('over_limit_rate')} / {stage_a.get('meets_target')}</td></tr></table></div>
<div class="card"><h3>阶段 C 活跃: {c_active}</h3>{c_note}<table>{rows_runs(stage_c['runs'])}</table></div>
<div class="card"><h3>阶段 B {('活跃: ' + b_active) if b_alive else '已冻结: ' + b_active}</h3>{b_note}<table>{rows_runs(stage_b['runs'])}</table></div>
<div class="card"><h3>进程表</h3><table><tr><th>PID</th><th>标签</th><th>内存MB</th><th>启动</th></tr>{proc_rows}</table></div>
</div>
<p class="muted">看门狗 pid={watchdog.get('pid') if watchdog else '—'} · Viewer steps={runtime.get('steps') if runtime else '—'}</p>
</body></html>"""
    (LIVE_DIR / "dashboard.html").write_text(html, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interval", type=float, default=45.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--stop-hour", type=int, default=8)
    ap.add_argument("--stop-file", type=Path, default=None)
    args = ap.parse_args(argv)

    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    pid_path = LIVE_DIR / "dashboard.pid"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    print(f"[dash] pid={os.getpid()} live={LIVE_DIR}", flush=True)

    t0 = time.time()
    while True:
        try:
            if args.stop_file and args.stop_file.exists():
                print("[dash] stop file found -> exit", flush=True)
                break
            if args.duration and (time.time() - t0) > args.duration * 60:
                print("[dash] duration reached -> exit", flush=True)
                break
            now = datetime.now()
            if now.hour >= args.stop_hour and args.duration == 0:
                print(f"[dash] past {args.stop_hour:02d}:00 local -> exit", flush=True)
                break

            stage_c = _stage_c_metrics(_scan_distill_runs(STAGE_C_ROOT))
            stage_b = _stage_b_metrics(_scan_distill_runs(STAGE_B_ROOT))
            stage_a = _stage_a_metrics()
            procs = _process_table()
            runtime = _read_json(LIVE_DIR / "runtime_v4.json")
            watchdog = _read_watchdog()

            viewer_pid = _read_pid_file(LIVE_DIR / "viewer_v4.pid")
            dash_pid = _read_pid_file(LIVE_DIR / "dashboard.pid")
            for r in procs:
                if viewer_pid and r["pid"] == viewer_pid:
                    r["match"] = "Viewer_v4"
            if viewer_pid:
                procs.append({"pid": viewer_pid, "name": "python", "match": "Viewer_v4",
                              "alive": _alive(viewer_pid), "mem_mb": None,
                              "started": None, "cmdline_tail": "from viewer_v4.pid"})
            if dash_pid:
                procs.append({"pid": dash_pid, "name": "python", "match": "Dashboard",
                              "alive": _alive(dash_pid), "mem_mb": None,
                              "started": None, "cmdline_tail": "from dashboard.pid"})
            if watchdog.get("available"):
                wd_pids = {int(p): "StageC_wd" for p in (watchdog.get("c_pids") or [])}
                wd_pids.update({int(p): "StageB_wd" for p in (watchdog.get("b_pids") or [])})
                known = {r["pid"] for r in procs}
                for pid, label in wd_pids.items():
                    if pid not in known:
                        procs.append({"pid": pid, "name": "python", "match": label,
                                      "alive": _alive(pid), "mem_mb": None,
                                      "started": None, "cmdline_tail": "watchdog status"})
            seen = set()
            procs = [r for r in procs if not (r["pid"] in seen or seen.add(r["pid"]))]

            _render_dashboard(stage_c, stage_b, stage_a, procs, runtime, watchdog)
            _render_html(stage_c, stage_b, stage_a, procs, runtime, watchdog)

            screenshots = [str(LIVE_DIR / "window_latest.png"),
                           str(LIVE_DIR / "dashboard.png")]
            prev = _pick_preview()
            if prev:
                screenshots.append(str(prev))

            status = {
                "updated": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                "updated_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "processes": procs,
                "stage_a": stage_a,
                "stage_c": _compact_stage(stage_c),
                "stage_b": _compact_stage(stage_b),
                "watchdog": watchdog,
                "stage_a_note": "Stage-A v4 gimbal eval source: robomaster_gimbal/v4_eval/eval_gimbal.json",
                "stage_c_note": "last_eval = 当前最新轮次(roundN)的训练内 24 局评测; global_best = 各轮 distill_report best_mean_composite_deg 的最小值; target_deg=4.0",
                "stage_b_note": "eval_hard = round1 best 的独立标准 64 集评估 (v4_eval_bc_round1/eval_hard.json, 已达标); train_eval = 当前轮训练内随机评估 (DAgger 中途, 不代表最终); train_best_random_success = 各轮训练内最优",
                "screenshots": screenshots,
                "files": {
                    "window_latest": str(LIVE_DIR / "window_latest.png"),
                    "dashboard_png": str(LIVE_DIR / "dashboard.png"),
                    "dashboard_html": str(LIVE_DIR / "dashboard.html"),
                    "status": str(LIVE_DIR / "status.json"),
                    "runtime": str(LIVE_DIR / "runtime_v4.json"),
                    "preview": str(prev) if prev else None,
                },
            }
            (LIVE_DIR / "status.json").write_text(
                json.dumps(status, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8")
            print(f"[dash] cycle ok · {len(procs)} procs · "
                  f"C iter={stage_c.get('primary_iter')} B iter={stage_b.get('primary_iter')}",
                  flush=True)
        except Exception as e:
            _incident(f"dashboard cycle failed: {e!r}")
            traceback.print_exc()
        time.sleep(max(15.0, args.interval))
    print("[dash] guardian loop ended", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
