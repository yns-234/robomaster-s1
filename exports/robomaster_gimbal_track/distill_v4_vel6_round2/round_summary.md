# round40 = distill_v4_vel6_round2 轮次记录

- 时间：2026-12-21 11:23:34 → 11:37:20（约 13.7 min），400 iter，完成退出。
- 配置：stage C distill DAgger，resume=`distill_v4_vel6_round1\student_best.pt`，num_envs=32，rollout 24，batch 256，epochs 4，lr 1e-4 cosine→1e-5，buffer 20000，eval-every 20 / 24 集，save 20，dagger-noise 0.08，kp_weight 1.0，image 224×126，proprio_dim 6（pos 2 + vel 2 + last_action 2，residual），spatial softmax，seed 92，cuda:0。
- 真实窗口：`[distill-live] REAL MuJoCo training window opened ... drawn=20/32 grid=4x5 spacing=2.2x1.45 camera_dist=12.77`，窗口 `MuJoCo : mjlab scene`（pid 31784）。
- 指标（训练内 24 集 eval，composite°）：iter20 5.752 / 40 5.559 / 60 5.823 / 80 **5.519（轮内 best）** / 100 5.817 / 120 5.815 / 140 5.9+（见日志）/ 160 5.745 / 180 5.645 / … / 380 5.743 / 400 5.722。
  → best=5.5188° > 全局最佳 5.3466°（vel6_round1）→ **本轮未改进**，全局最佳不变。
- 事故/处置：第一次启动（11:19:21）后被对窗口做最大化/缩放导致 20 台取景被裁（截图只见 6 台）；11:22 杀掉重起（pid 7712/13524→31848/31784），日志改名 `train_live_aborted_windowresize.log/.err` 留档；改为只做 `PrintWindow(PW_RENDERFULLCONTENT)` 整窗截图 + DPI 感知脚本（`tools\robomaster\capture_window_shot.ps1`），不动窗口尺寸。
- 真图：`desktop_live_train_start.png`（11:24:03，1732×1137，20 台 S1 + 目标球）、`desktop_live_train_mid.png`（11:30:11，iter≈189，机器人云台已对准移动目标）、`desktop_live_train_end.png`（11:37:01，iter≈395）；整屏：`desktop_live_train_start_screen.png` / `_mid_screen.png` / `_end_screen.png`（1280×800 逻辑屏）。
- 下一步：round41 = `distill_v4_vel6_round3`（resume 全局最佳 vel6_round1，dagger-noise 0.12，seed 93）已于 11:40:36 启动。