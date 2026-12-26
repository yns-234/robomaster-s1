# 2026-12-21 11:10–12:05 云台跟踪 · 阶段 C 强化轮次与模型修正 总览

环境：env_id=`client:1044603:3999380787442392`（DESKTOP-B6NKE6G，RTX 4060 Laptop 8GB，串行）

## A. 模型修正（装甲灯环）

- v4 XML：底盘前/后装甲由左右两个灯环 → 正中央唯一灯环（y=0，z=-0.002）；侧面原本居中单环未动；云台侧环/12 个 STL 桶/关节执行器未动。geom 26→22，mesh 15，njnt 5，nu 5。
- 前后对比图 & 说明：`exports\robomaster_model_cad\previews\armor_center_ring\`（README.md 索引；compare_front_before_after.png、compare_rear_hero_before_after.png、before\、after\、v4_multiview_after_armorfix.png）
- 校验脚本：`tools\robomaster\render_s1_v4_preview.py`（MuJoCo 同管线离屏渲染）。

## B. 阶段 C 训练（真实 MuJoCo 窗口 20 台 S1，逐阶段整窗截图 1732×1137 + 整屏截图）

| 轮次 | 目录 | 配置要点 | best(24集) | 备注 |
|---|---|---|---|---|
| 全局最佳（前序） | distill_v4_vel6_round1 | lr1e-4 noise0.08 seed91 proprio6 | 5.3466° | 正式 64 集 5.341° / gate3 0.436 |
| round40 | distill_v4_vel6_round2 | lr1e-4 noise0.08 seed92 | 5.5188° | 未改进；首启窗口被误缩放→重起，留档 aborted 日志 |
| round41 | distill_v4_vel6_round3 | noise0.12 seed93 | 8.08→9.25 发散 | iter≈152 中止（噪声过大） |
| round42 | distill_v4_vel6_round4 | lr5e-5 noise0.08 seed94 | 5.4547° | 未改进 |

- 正式评估（对全局最佳 vel6_round1 student_best.pt，64 集，seed 11，窗口 20 台）：`exports\robomaster_gimbal_track\v4_eval_vel6_round1\eval_track_student.json` → composite mean 5.341° / tail 5.345° / yaw 4.904° / pitch 1.259° / gate3 0.436 / in_view 1.0 / over_limit 0 / meets_target=false（目标 ≤4° 未达）。
- 真图：每轮 `desktop_live_train_start.png` / `_mid.png` / `_end.png` + `*_screen.png`；评估 `v4_eval_vel6_round1\desktop_live_eval.png`、`desktop_live_eval_window.png`。
- 计划：`exports\robomaster_gimbal_track\STRICT_TRAINING_PLAN_round40plus.md`（含阶段 D 严苛测试矩阵 D1–D8、阶段 E 真机 Gate）。

## C. 文档（两个并行子智能体交付，只读调研不改资产）

- `D:\robomaster project\docs\MuJoCo使用与手动测试教程.md`（42.4 KB）
- `D:\robomaster project\docs\真机适配层设计_RoboMasterS1_v1.md`（51.2 KB）

## D. 新增工具脚本（tools\robomaster）

- `render_s1_v4_preview.py`（v4 预览渲染）
- `capture_desktop_shot.ps1`（整屏桌面截图）
- `capture_window_shot.ps1`（DPI 感知 PrintWindow 整窗截图，1732×1137）
- `focus_mujoco_window.ps1`、`place_mujoco_window.ps1`（⚠ 缩放窗口会破坏 20 台取景，仅作记录不建议用）