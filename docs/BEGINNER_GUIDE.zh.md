# 零基础保姆级指南：从零训练你的 RoboMaster S1 到安全上真机

这份指南写给**完全没接触过强化学习或 MuJoCo 的初学者**。你只需要照着步骤一条条复制命令，就能在自己电脑上把仓库跑起来、训练机器人、查看效果，并在准备好后安全接入真车。

---

## 第 0 步：先准备两个东西

1. **安装 Git**：到 https://git-scm.com 下载并一直点“下一步”安装。
2. **安装 Python 3.12**（用于仿真与训练）：到 https://www.python.org 下载时，**一定要勾选底部的 `Add Python to PATH`**！
   - *说明：如果你将来要接路线 A 真机（官方 `robomaster` SDK），才需要额外装一个独立的 **Python 3.8**；只做仿真训练或路线 B（ESP32）完全不需要。*

---

## 第 1 步：下载仓库并一键装环境

打开 **PowerShell**（Windows 开始菜单搜索 PowerShell）：

```powershell
# 1. 下载本仓库
git clone https://github.com/yns-234/robomaster-s1.git
cd robomaster-s1

# 2. 一键安装仿真/训练环境 (.venv-sim) 并自动体检
powershell -ExecutionPolicy Bypass -File scripts\setup_sim.ps1
```

> Linux / macOS 用户执行：`bash scripts/setup_sim.sh`

**预期看到什么？**  
脚本跑完后会自动打印 6 个 `robomaster.*` 任务列表，并显示 `doctor` 体检汇总 `FAIL=0`（看到 2 个 `WARN` 是正常的，因为还没装真机 SDK 和固件编译器）。

---

## 第 2 步：每次打开新终端，先激活环境

```powershell
cd robomaster-s1
.\.venv-sim\Scripts\Activate.ps1
```

看到命令前面出现 `(.venv-sim)` 就说明已经进对环境了！

---

## 第 3 步：直接体验已经训练好的模型（不需要等训练！）

我们先不碰真车，在电脑上验证 3 套**仓库自带的预训练 ONNX 模型**和**安全保护层**：

```powershell
# 1. 运行安全层与 SBUS 协议单元测试（预期全部 passed）
python -m pytest deploy/s1_hal/test_safety_layer.py deploy/s1_hal/test_blind_guard.py deploy/route_b/tests/ -q

# 2. 干跑遥操作 / 视觉避障 / 云台跟踪（完全不碰硬件，预期 estop=0 policy_errors=0）
python deploy/robomaster/run_s1.py drive --dry-run --steps 60 --auto-arm --mode teleop
python deploy/robomaster/run_s1.py drive --dry-run --steps 60 --auto-arm --mode vision_onnx
python deploy/robomaster/run_s1.py drive --dry-run --steps 40 --auto-arm --mode gimbal_onnx
```

也可以在 MuJoCo 里回放已经训练好的避障策略：

```powershell
python scripts/play.py --task robomaster.avoid --checkpoint logs/robomaster_s1/robomaster.avoid/2026-12-20_19-52-59/model_799.pt
```

---

## 第 4 步：在自己电脑上从零训练你的第一台 RoboMaster S1

没有独立显卡（GPU）也能跑！先用最简单的 **平地速度跟踪** 练手：

```powershell
# CPU 训练（适合所有笔记本，先跑起来看效果）
python scripts/train.py --task robomaster.flat --backend native --device cpu --num-envs 8

# 如果你有 NVIDIA 显卡（RTX 3060 / 4060 等），可以改用 GPU 加速：
python scripts/train.py --task robomaster.flat --backend warp --device cuda --num-envs 64
```

想换模型版本？在命令前设置环境变量即可：
```powershell
$env:ROBOMASTER_MODEL="v5"   # 可选 v1 | v2 | v3 | v4(默认) | v5
python scripts/train.py --task robomaster.avoid --backend native --device cpu --num-envs 8
```

想把训练好的模型导出给真机部署（ONNX 格式）：
```powershell
python scripts/export.py --task robomaster.flat --checkpoint <你的logs目录>/model_xxx.pt
```

---

## 第 5 步：看懂我是怎么一步步训出来的

打开 [`docs/ITERATION_TIMELINE.md`](ITERATION_TIMELINE.md)，里面按时间顺序记录了：
- 机器人建模从 `v1` 到 `v6` 怎么改进的；
- 避障任务怎么从前 3 次失败（`v2.3` 塌缩、`v2.4` 几何无解、`v2.5` 换道悬崖）一路排查到 `v2.6` **64/64（100%）** 成功；
- 视觉避障、云台跟踪、七大地形场景与 RMUC-2025 官方场地重建的每一轮数据和代码位置。

---

## 第 6 步：安全接入你的 RoboMaster S1 真车

> **安全第一！第一次接真车一定要把车架空（四个轮子悬空）！**

### 路线 A（推荐：Wi-Fi + 官方明文 SDK，可跑视觉避障与云台跟踪）
1. 安装独立 Python 3.8 后，运行一键脚本：
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_s1.ps1
   ```
2. 按 [`deploy/robomaster/CALIBRATION.md`](../deploy/robomaster/CALIBRATION.md) 和 [`train_runs/docs/06_真机接入保姆级教程.md`](../train_runs/docs/06_真机接入保姆级教程.md) 完成 S1 联网与台架方向标定。
3. 打开 [`deploy/robomaster/bridge/config_v2.json`](../deploy/robomaster/bridge/config_v2.json)，核对：
   - `hotspot_password`（默认出厂 `12341234`）
   - `chassis_*_sdk_sign` 与 `gimbal_*_sdk_sign`（方向反了就把对应项改 `-1.0`）
   - 确认架空安全后，才把 `allow_real_hardware` 和 `route_a.enabled` 改为 `true`。
4. 启动控制（也可以直接双击 `deploy/robomaster/s1_menu.bat` 使用图形化编号菜单）：
   - `live-check`（只看不动，验证画面与编码器）
   - `drive --real --mode teleop`（键盘遥操作）
   - `drive --real --mode vision_onnx`（视觉避障）
   - `drive --real --mode gimbal_onnx`（云台跟踪）
5. 键盘急救键（记住这 4 个）：**`Enter` = 使能/失能**，**`Space` = 急停**，**`C` = 清急停**，**`X` = 退出**。

### 路线 B（备用：不改机，ESP32 + SBUS）
参考 [`deploy/route_b/README.md`](../deploy/route_b/README.md) 与 [`deploy/robomaster/esp32_sbus/README.md`](../deploy/robomaster/esp32_sbus/README.md)。

---

## 第 7 步：遇到报错怎么办？

| 报错现象 | 解决方法 |
|---|---|
| `python` 不是内部或外部命令 | 重装 Python 3.12，勾选 `Add Python to PATH`，重开 PowerShell |
| `pip install` 很慢或超时 | 加国内镜像源，如 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| PowerShell 提示“禁止运行脚本” | 命令前加 `powershell -ExecutionPolicy Bypass -File ...` |
| `robomaster` SDK 装不上 | 官方 wheel 只支持 Python 3.8，必须用 `scripts\setup_s1.ps1` 建独立 `.venv-s1` |
| 找不到 `D:\...` 路径 | 本开源仓库已全部改为相对路径；若遇到某历史脚本报路径错，请从仓库根目录运行 |
| 想让 AI 帮你改代码/排查 | 把报错贴给 AI 助手，并让它先读仓库根目录的 `AGENTS.md` |
