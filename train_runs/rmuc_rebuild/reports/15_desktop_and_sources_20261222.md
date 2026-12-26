# 15 · 纠正后真实桌面实跑 / 截图链路修正 / spec 来源刷新（2026-12-22）

> 本报告只记录**本轮新增的实测与修正**，不替代 `reports/14_corrections_20261222.md`。
> 所有数字均为本机实测，未实测的一律标注"未验证"。

---

## 1. 纠正后场景的真实桌面 MuJoCo 窗口实跑（固定口径）

命令（固定口径，未改参数）：

```
ROBOMASTER_FOVY_OVERRIDE=80.6
python train_runs\scripts\eval_sweep_v2.py --scenes 101 102 103 --steps 300 --num-envs 8 \
  --seed 2026 --visual-dr --sensor-dr --bg-dr \
  --student-ckpt train_runs\student_v9_latency\student_best.pt \
  --out-report train_runs\rmuc_rebuild\reports\ws5_sweep_rmuc_report.json \
  --shot-dir train_runs\rmuc_rebuild\shots
```

窗口确认：三条场景均打印 `[visible] REAL MuJoCo desktop window opened on lane 0`，
运行期间由**独立进程**用纯 Python（`ctypes.EnumWindows` + `PIL.ImageGrab`）枚举到可见窗口并截图：

| 场景 | 窗口标题（实测） | 独立进程截图 |
|---|---|---|
| 101 | `MuJoCo : rmuc_a_north_bypass_v2` | `shots/sweep_v2_s101.png`（评估脚本自截） |
| 102 | `MuJoCo : rmuc_b_south_road_v2` | `shots/organizer_rmuc_b_south_road_v2_1797938252.png` |
| 103 | `MuJoCo : rmuc_c_full_field_north_v2` | `shots/organizer_rmuc_c_full_field_north_v2_1797938328.png` |

指标（`reports/ws5_sweep_rmuc_report.json`，seed 2026，8 env × 300 步）：

| 场景 | progress_mean (m) | progress_min (m) | err_mean (°) | err_median (°) | err_p95 (°) | worst_env_err (°) | wall_hit | tip | fail | envs_failed |
|---|---|---|---|---|---|---|---|---|---|---|
| 101 | 5.422 | 5.000 | 74.348 | 76.979 | 127.183 | 116.533 | 0 | 0 | 0 | 0 |
| 102 | 1.314 | 0.548 | 99.407 | 127.173 | 127.260 | 118.764 | 0 | 0 | 0 | 0 |
| 103 | 4.646 | 4.164 | 82.553 | 79.633 | 127.244 | 112.887 | 0 | 0 | 0 | 0 |
| 均值 | 3.794 | 3.237 | 85.436 | 94.595 | 127.229 | 116.061 | 0 | 0 | 0 | 0 |

如实说明：
* 本轮**只验证了"纠正后的场地能跑、窗口真实可见、无撞墙/翻车/失败事件"**；
* 策略本身**没有**在新场地上训练过，`progress` 与 `err` 数字**不代表**策略性能，
  只能作为"新场地可运行"的证据；102（南侧公路区、压 6 处 11 mm 凸起）最差，
  与"凸起会扰动底盘"的物理事实一致；
* **未验证**：更长步数、更多 seed、训练后的策略表现。

---

## 2. 截图链路修正（两处，均已备份旧版）

### 2.1 评估脚本窗口截图（`train_runs\scripts\eval_sweep_v2.py`）

* 旧行为：枚举一次窗口 → 找不到就报 `no MuJoCo window found`；按 `GetWindowRect`
  的 bbox 裁剪截图。
* 实测问题：
  1. 首轮实跑 101 场景报过 `no MuJoCo window found`（**根因未完全查明**，
     推测是窗口刚创建/标题未刷新时枚举落空）；
  2. `GetWindowRect` 的 bbox 与真实可见窗口存在偏移，实测裁剪图左侧混入了
     其它应用窗口像素。
* 新行为（备份 `eval_sweep_v2.py.bak_wave3`）：
  1. 枚举**重试最多 16 次 × 0.5 s**；
  2. 主证据改为**全屏截图**（`ImageGrab.grab()`，纯 Python，保证画面内含真实窗口）；
  3. 另用 `DwmGetWindowAttribute(DWMWA_EXTENDED_FRAME_BOUNDS)` 裁一张
     `sweep_v2_s{sid}_win.png` 窗口图（失败则跳过，不影响主证据）。
* 仍**未验证**：旧版 101 场景 "no window found" 的确切根因（现已用重试+全屏兜底，
  但没有复现原故障）。

### 2.2 可视窗口相机（`train_runs\scripts\train_visible.py`）

* 旧行为：`mjCAMERA_FREE` + `lookat=(0,0,0)`、`distance=4.0`，
  即**固定盯着战场中心**——实测三张截图画面几乎一致，且**看不到机器人**
  （机器人位于 |y|≈7 的外侧走廊，落在视野外）。
* 新行为（备份 `train_visible.py.bak_wave3`）：
  `mjCAMERA_TRACKING` + `trackbodyid=base_link`、`distance=3.2`、`elevation=-28`、
  `azimuth=90`；找不到 `base_link` 时回退到原自由相机。
* 冒烟验证（**仅冒烟，不是正式结果**）：
  `--scenes 101 --steps 60 --num-envs 8 --seed 2026`（其余同固定口径），
  日志 `cam=tracking base_link`，截图
  `shots/smoke_cam/sweep_v2_s101.png`（全屏）与 `shots/smoke_cam/sweep_v2_s101_win.png`
  （窗口裁剪）中**可见 S1 机器人、粉色目标球、围挡**。
* 相机改动**不影响任何指标**（viewer 相机与策略观测无关）。

---

## 3. `central_high` 自检脚本改为"实心平台 / 无隧道"自检

* 文件：`tools/central_high/selfcheck_central_high.py`（备份
  `selfcheck_central_high.py.bak_wave2_tunnel`）。
* 删除：原"隧道净空实测"（沿隧道中心扫描探测盒）全部逻辑。
* 新增 4 项（实测结果）：

| 检查 | 结果 |
|---|---|
| 名称黑名单（tunnel/corridor/roof/arch/portal/through） | 命中 **0** |
| 平台实心性（footprint 内 z∈{0.05,0.20,0.35} 共 429 采样点） | inside=429，solid_ratio=**1.0** |
| 地面层**不可通行**（探测盒 0.30×0.24×0.30，z=0.15，15×7=105 采样） | 被 `central_platform` 阻挡 **105/105**，blocked_ratio=**1.0** |
| 外侧地面通道**可通行**（y=+6.95 / y=-6.85，x∈[-12,12] 各 49 采样，底面抬到 z=0.02） | Z1 49/49 clear、Z2 49/49 clear |

* 脚本总 verdict：**PASS**（`modules/central_high/selfcheck_central_high.json`）。
* 说明：该自检只包含 `central_high` 模块 geoms；全场（含建筑/围挡）的通道净空
  由 `tools/verify/verify_field.py` 与 keep-clear 检查负责。

---

## 4. spec 来源登记表刷新

* 新增工具：`tools/spec/refresh_sources.py`（不改 spec、不删任何既有条目；
  刷新前自动备份 `spec/field_spec_sources.json.bak_before_refresh`）。
* 结果：spec 叶子键 **205** 条，来源条目 **205** 条；值一致 **182** 条；
  标记 `stale=true` **6** 条；新增（source=assumption，待补出处）**17** 条。

`stale` 6 条（**原来源条目未同步，需人工确认后再改 source/ref**）：

| key | 旧值 | 新值 | 原 source |
|---|---|---|---|
| `modules/central_high/tunnel/enabled` | true | **false** | official |
| `modules/road_zone/height` | 0.4 | **0.0** | assumption |
| `modules/road_zone/bumps/height` | 0.2 | **0.011** | assumption |
| `modules/road_zone/note` | （旧文案） | （地面层新文案） | assumption |
| `modules/start_zone_red/center[0]` | -12.8 | -11.9075 | assumption |
| `modules/start_zone_blue/center[0]` | 12.8 | 11.9075 | assumption |

---

## 5. 手册文字与用户口径的冲突（如实记录，不做隐瞒）

* 手册原文（来源登记表原 ref）：**2025 §4.3.2 "中央高地两侧设高地隧道"**；
  同一 ref 记录 **2026 §4.3.2 已取消高地隧道**。
* 用户 2026-12-22 最高优先级口径：**中央高地是实心抬升平台，参考图里看不到隧道，
  一律不建隧道**；通行走高地外侧地面。
* 本项目执行结果：`central_high.tunnel.enabled=false / modeled=false`，
  场地内**不存在任何隧道/穿廊/顶板几何**（自检黑名单命中 0，105/105 探测点被实心平台阻挡）。
* 遗留风险（**未验证**）：若 2025 真实场地在高地**两侧**确有带顶棚的通道，
  本模型只保留了地面通行空间、**没有建顶棚**；手册图 4-1~4-5 因 PDF 加密无法导出，
  无法用官方图核对。是否需要补"两侧顶棚"，需用户拍板。

---

## 6. 本轮仍未完成 / 未验证清单

1. Wave 3 五个细节子任务（A1 围挡 / A2 建筑 / A3 地面标识 / A4 高地公路 / A5 灯光自发光）
   仍在进行，产物未集成；**集成后必须重跑** `compose_field` + `verify_field` +
   三条任务线探针 + 撞障实测，并**重跑一次固定口径真实桌面实跑**（本报告第 1 节
   的数字对应的是**Wave 3 集成前**的场地）。
2. 102 场景在最严口径（任何持续负距离即失败）下会被判失败
   （`persistent_embedding_count=22`，最大 0.463 mm），当前按"≥5 步且 >1 mm 才判失败"
   的口径判 PASS；需用户拍板。
3. 手册图 4-1~4-5 仍无法导出；用户 2025 官方战场截图仍不可得（附件目录已被系统清理）。
4. 公路区宽 3.63 m（官方 4.125 m）、坡道所在侧、梯形高地高 0.40 m、
   各模块全场中心坐标等仍为 assumption。
