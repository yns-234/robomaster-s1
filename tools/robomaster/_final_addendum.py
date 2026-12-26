import json, re, pathlib, datetime

EXP = (pathlib.Path(__file__).resolve().parents[2] / 'exports')
C = EXP / "robomaster_gimbal_track"
LIVE = EXP / "robomaster_model_cad" / "previews" / "live"
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

rounds = []
for d in C.iterdir():
    m = re.match(r"^distill_v4_vel_round(\d+)$", d.name)
    if not m:
        continue
    rep = d / "distill_report.json"
    if rep.is_file():
        try:
            j = json.loads(rep.read_text(encoding="utf-8"))
        except Exception:
            continue
        b = j.get("best_mean_composite_deg")
        if b is not None:
            rounds.append({"n": int(m.group(1)), "best": round(float(b), 3), "le": j.get("last_eval"), "dir": d.name})
rounds.sort(key=lambda r: r["n"])
tbl = "，".join(f"round{r['n']}={r['best']}°" for r in rounds)
best = min(rounds, key=lambda r: r["best"])
le = best.get("le") or {}
tail = round(float(le["tail_mean_composite_deg"]), 3) if le.get("tail_mean_composite_deg") is not None else "n/a"

def rd(p):
    try:
        return json.loads(pathlib.Path(p).read_text(encoding="utf-8-sig"))
    except Exception:
        return {}

wd = rd(EXP / "watchdog_gimbal_vel_status.json")
dash_pid = (LIVE / "dashboard.pid").read_text(encoding="utf-8").strip() if (LIVE / "dashboard.pid").is_file() else "n/a"
view_pid = (LIVE / "viewer_v4.pid").read_text(encoding="utf-8").strip() if (LIVE / "viewer_v4.pid").is_file() else "n/a"
ckpt = str(C / best["dir"] / "student_best.pt")

lines = [
    "", "---", "",
    f"## {now} 主控最终快照（阶段 C v4-vel 全轮次，截至 07:50 收尾）", "",
    f"- **v4-vel 各轮训练内 24 集 eval 最佳 composite**：{tbl}。",
    f"- **累计最佳（截至 {now}）**：**{best['best']}°**，ckpt `{ckpt}`；该轮 last_eval：in_view_ratio={le.get('in_view_ratio', 'n/a')}、gate_3deg={le.get('gate_3deg_ratio', 'n/a')}、over_limit={le.get('over_limit_rate', 'n/a')}、tail={tail}°。旧架构累计最佳 ss_round8 6.779°。",
    "- **对照**：teacher（特权观测、含关节速度）2.12°；阶段 C 目标 ≤4°，**未达标**（最佳 5.40° 级 vs 4.0°，差距约 1.4°）；05:40 之后在 5.40–5.65° 平台震荡（每轮 400 iter、lr 1e-4、DAgger noise 0.08、resume 自身最佳、40 分钟/轮上限）。",
    "- **阶段 B**：04:26 冻结在 round1 best（标准 64 集 64/64 success、collision 0、oob 0、timeout 0、stall 0、meets_target=true，`exports\\robomaster_vision_4c_hard\\v4_eval_bc_round1\\eval_hard.json`）；round2/3/4 为 DAgger 探索轮（训练内随机评估 0–23.4%，属过程噪声），因 Warp 显存耗尽挂起/OOM（INC-18）已停，不影响 round1 best 的达标结果。",
    "- **阶段 A**：v4 64/64、meets_target=true（尾部 yaw 0.753°/pitch 0.373°、over_limit 0.0026）。",
    "- **残余风险 / 未完成**：① 阶段 C 未达 ≤4°（最佳 %s°，残余误差主要是 yaw 相位滞后，pitch 已约 0.8–0.9°）；② 阶段 C 正式 64 集标准 eval（eval_gimbal_track.py --episodes 64）尚未产出，只有训练内 24 集 eval；③ 免重训尝试（旧架构残差增益 g=1.85→5.77°、岭回归线性 head→8.60°、PD lead→5.80°；v4-vel 增益粗扫 g=1.40→5.505°/8 局未复测、16 局仅 g=1.0=6.1228°）均未达 ≤4°；④ 8 GB 显存下 Stage B/C 32-env 训练并发 + 64 局 eval 会 Warp OOM，故 B 冻结、仅 C v4-vel 看门狗守护至 08:00（训练可能仍有小幅改善）；⑤ 环境 proprio 由 2 维改为 4 维（含云台角速度），旧 ckpt 通过 _clip_proprio 切片兼容；⑥ 真机阶段（adb/root/串口/悬空核对/低速标定）未执行；Viewer 为离屏渲染（window_alive=false）。" % best["best"],
    f"- **运行进程（{now}）**：vel 看门狗 PID {wd.get('pid', 'n/a')}（状态时间 {wd.get('time', 'n/a')}），vel 训练 PID {'/'.join(str(x) for x in (wd.get('c_pids') or [])) or 'n/a'}，Dashboard PID {dash_pid}，Viewer PID {view_pid}。",
]
block = "\n".join(lines) + "\n"
for name in ("robomaster_final_report_0750.md", "robomaster_acceptance_log.md"):
    p = EXP / name
    with p.open("a", encoding="utf-8") as f:
        f.write(block)
    print("appended", p, p.stat().st_size)
print("best", best["dir"], best["best"], "rounds", len(rounds))
st = rd(LIVE / "status.json")
sc = st.get("stage_c", {}); sb = st.get("stage_b", {})
print("status updated:", st.get("updated_local"), "| C active:", pathlib.Path(sc.get("active") or "").name,
      "| cur_best:", sc.get("current_round_best_deg"), "| global_best:", (sc.get("global_best") or {}).get("metric"),
      (sc.get("global_best") or {}).get("dir"), "| B eval_hard:", (sb.get("eval_hard") or {}).get("success_rate"),
      "| B train_eval:", (sb.get("train_eval") or {}).get("round"), (sb.get("train_eval") or {}).get("success_rate"))