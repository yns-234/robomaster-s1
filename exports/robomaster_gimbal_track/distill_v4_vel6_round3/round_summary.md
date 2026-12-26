# round41 = distill_v4_vel6_round3（dagger-noise 0.12 试验）— 提前中止

- 启动 11:40:36（pid 30316，窗口 pid 25816），resume=vel6_round1 best（全局最佳），**dagger-noise 0.12**，lr 1e-4，seed 93，其余同 round40。
- 结果：eval 持续恶化 —— iter20 8.083° / 40 8.489 / 60 9.140 / 80 8.747 / 100 8.956 / 120 9.252（24 集 composite°），明显差于 5.35° 平台；判断是 DAgger 噪声过大引入的自伤（34 轮 0.08 的规模下从未出现此量级）。
- 处置：11:47:20 iter≈152 时**提前中止**（保存 GPU 时间）；日志留档 `train_live_aborted_noise012.log/.err`，`student_*.pt` 已删；`distill_report.json` 仅留作证据（best=8.083，不会被选为 resume 源）。
- 真图：`desktop_live_train_start.png`（11:41:07，1732×1137，20 台 S1）、`desktop_live_train_start_screen.png`（2560×1600 整屏）。
- 结论：dagger-noise 0.12 配方失败 → round42 回到 noise 0.08，并试 lr 5e-5（更稳的收敛步长）。