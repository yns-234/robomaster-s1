# round42 = distill_v4_vel6_round4 轮次记录

- 时间：2026-12-21 11:46:21 → 11:59:10（约 12.9 min），400 iter 完成。
- 配置：stage C DAgger，resume=`distill_v4_vel6_round1\student_best.pt`（全局最佳），**lr 5e-5** cosine→5e-6，dagger-noise 0.08，seed 94，其余同 round40（num_envs 32，rollout 24，batch 256，epochs 4，buffer 20000，eval 20/24 集，save 20，image 224×126，proprio 6 维，residual，spatial softmax）。
- 真实窗口：`[distill-live] REAL MuJoCo training window opened ... drawn=20/32 grid=4x5`，窗口 `MuJoCo : mjlab scene`（pid 36708）。
- 指标（训练内 24 集 eval，composite°）：20 5.610 / 40 5.886 / 60 5.930 / 80 5.888 / 100 5.758 / 120 5.762 / 140 **5.455** / 160 5.680 / 180 5.778 / … / 300 5.609 / 320 5.731 / 400 5.557 → best=**5.4547°**。
  → 仍 > 全局最佳 5.3466°（vel6_round1）→ **未改进**。
- 真图：`desktop_live_train_start.png`（11:46:51）、`desktop_live_train_mid.png`（11:52:57，iter≈200）、`desktop_live_train_end.png`（11:58:50，iter≈380），整屏 `*_screen.png`（2560×1600）。
- 附：`round1` best 5.3466 / `round2(noise0.08,lr1e-4,seed92)` best 5.5188 / `round3(noise0.12)` 中止 / `round4(lr5e-5,noise0.08,seed94)` best 5.4547。
- 结论：vel 系列（33 轮，noise0.08 + lr1e-4）已收敛平台 ~5.35–5.55°；单纯调 noise / lr 不能再突破。下一步应换结构/观测（如相机延迟随机化、速度前馈观测、yaw 专项加权、更大 rollout/buffer 或加 recurrent 记忆），需与 MainAgent 确认后再动任务代码。