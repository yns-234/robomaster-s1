# v3 随机目标参数目录（targets_v3_random.py）

- 模块：`tools/robomaster/world_track_phys/targets_v3_random.py`（独立新增，未改动任何既有文件）
- 抽样种子：`296`，样本数：20，规划路径长度：30.0 m
- 验证方式：仅 CPU 数值抽样 + `mujoco.MjModel.from_xml_string` 离线编译；**未启动桌面窗口、未渲染/截图、未做 GPU 训练或策略评估**。
- MuJoCo 版本：3.11.0（Python 3.12，numpy 2.5.5）。

## 1. 形状 / 尺寸随机范围

| 形状 | MuJoCo 表示 | 参数 | 范围 |
|---|---|---|---|
| sphere 球 | 原生 `sphere` geom | radius | 0.05–0.11 m |
| box 立方体 | 原生 `box` geom | hx, hy, hz | 各 0.04–0.10 m |
| cylinder 圆柱 | 原生 `cylinder` geom | radius / height | 0.05–0.09 m / 0.08–0.18 m |
| cone 锥体 | 凸网格（顶点 + n 边形底面扇形三角化） | radius / height / seg | 0.05–0.09 m / 0.09–0.18 m / 7–11 边 |
| polyhedron 多面体 | 双锥式凸网格（上下顶点 + 赤道环） | radius / seg | 0.06–0.10 m / 5–8 边 |
| torus 环 | 参数化网格（14×8 网格，四边形拆三角） | R / r | 0.08–0.12 m / 0.025–0.045 m |
| composite 组合体 | 2–3 个子 geom（球/盒/圆柱）挂同一 body | 局部偏移 | ±0.05 m |

## 2. 颜色随机范围

- 主色 `rgba` 与强调色 `accent`：RGB 各通道独立均匀采样 `[0.15, 0.95]`，alpha = 1.0。

## 3. 纹理随机范围

| 纹理 | 实现方式 | 说明 |
|---|---|---|
| solid 纯色 | 无贴图，geom rgba | 原生 |
| checker 格纹 | 原生 `<texture builtin="checker">` + `<material>` | 原生可编译；rgb1=主色，rgb2=强调色 |
| gradient 渐变 | 原生 `<texture builtin="gradient">` + `<material>` | 原生可编译；rgb1/rgb2 同上 |
| stripe 条纹 | **近似**：强调色赤道环带 geom（多 geom 组合） | MuJoCo 3.11 无 stripe 内置贴图，非真实条纹 shader |
| noise 噪点 | **近似**：纯色 rgba | MuJoCo 3.11 无 noise 内置贴图，无程序化噪点 |

> 已实测：MuJoCo 3.11 的 `builtin` 仅接受 `flat / gradient / checker`；`stripe / noise / photo` 均报 `invalid keyword`。

## 4. 运动模式随机范围

| 模式 | 描述 | 主要参数范围 |
|---|---|---|
| linear 匀速直线 | 沿 +x 匀速前进，仅垂向 bob | v 0.6–1.8 m/s |
| sine 正弦摆动 | 前进 + 横向正弦扫描 | amp 0.10–0.35 m，freq 0.15–0.60 Hz |
| circle 圆周 | 轨道中心随之前进（0.3v），本体绕圆 | amp=半径 0.10–0.35 m，freq 0.15–0.60 Hz |
| figure8 八字 | Lissajous 8 字轨迹，中心缓进 | amp / freq 同圆周 |
| waypoint 折线 | 4–7 个随机路点分段线性插值 | 横向 ±0.35 m，纵向铺开至路径长度；顶点处速度分段跳变（位置连续） |
| pause_pulse 启停 | 占空比方波速度包络，停-走交替 | duty 0.40–0.70，period 1.5–3.0 s；开关处速度跳变（位置连续） |

公共垂向参数：`z_base` 0.22–0.34 m，`bob_amp` 0.02–0.06 m，`bob_freq` 0.30–0.70 Hz，`phase` 0–2π。

## 5. 固定种子抽样清单（seed=296, n=20）

| # | 形状 | 尺寸 | 主色 | 强调色 | 纹理 | 运动模式与参数 |
|---|---|---|---|---|---|---|
| 0 | polyhedron | {radius: 0.08, seg: 5} | (0.26, 0.49, 0.45) | (0.77, 0.64, 0.36) | checker | linear | v=1.22 amp=0.28 f=0.21Hz z=0.25 bob=0.03@0.59Hz |
| 1 | box | {hx: 0.066, hy: 0.069, hz: 0.061} | (0.70, 0.72, 0.93) | (0.57, 0.78, 0.17) | checker | pause_pulse | v=1.45 amp=0.34 f=0.34Hz z=0.27 bob=0.02@0.30Hz | duty=0.49 T=2.41s |
| 2 | sphere | {radius: 0.053} | (0.35, 0.62, 0.59) | (0.42, 0.43, 0.88) | gradient | sine | v=0.93 amp=0.10 f=0.55Hz z=0.25 bob=0.03@0.47Hz |
| 3 | sphere | {radius: 0.051} | (0.60, 0.60, 0.58) | (0.25, 0.30, 0.73) | stripe | circle | v=1.05 amp=0.13 f=0.16Hz z=0.32 bob=0.03@0.32Hz |
| 4 | cone | {radius: 0.074, height: 0.147, seg: 8} | (0.26, 0.72, 0.23) | (0.46, 0.67, 0.45) | solid | circle | v=0.78 amp=0.28 f=0.27Hz z=0.33 bob=0.06@0.64Hz |
| 5 | polyhedron | {radius: 0.067, seg: 8} | (0.75, 0.64, 0.67) | (0.27, 0.88, 0.75) | solid | linear | v=1.49 amp=0.16 f=0.34Hz z=0.24 bob=0.04@0.39Hz |
| 6 | composite | parts[3]: cylinder@(-0.024, 0.01, 0.0) {radius:0.05, height:0.073}; cylinder@(0.02, -0.005, 0.0) {radius:0.044, height:0.105}; cylinder@(0.001, 0.032, 0.0) {radius:0.037, height:0.069} | (0.92, 0.18, 0.55) | (0.51, 0.63, 0.17) | gradient | sine | v=1.10 amp=0.14 f=0.38Hz z=0.29 bob=0.05@0.57Hz |
| 7 | sphere | {radius: 0.062} | (0.40, 0.81, 0.26) | (0.58, 0.84, 0.45) | checker | waypoint | v=1.16 amp=0.32 f=0.24Hz z=0.31 bob=0.04@0.36Hz | wp=6 (0.0,0.0) (4.9,-0.3) (9.9,0.0) (12.8,-0.2) (20.3,0.1) (28.1,0.2) |
| 8 | cylinder | {radius: 0.05, height: 0.134} | (0.34, 0.93, 0.17) | (0.94, 0.31, 0.87) | gradient | pause_pulse | v=1.31 amp=0.21 f=0.19Hz z=0.23 bob=0.06@0.56Hz | duty=0.47 T=1.58s |
| 9 | torus | {R: 0.083, r: 0.038} | (0.88, 0.68, 0.88) | (0.91, 0.70, 0.34) | checker | sine | v=1.74 amp=0.17 f=0.41Hz z=0.22 bob=0.03@0.35Hz |
| 10 | composite | parts[3]: cylinder@(0.029, 0.002, 0.0) {radius:0.04, height:0.109}; cylinder@(0.03, -0.031, 0.0) {radius:0.051, height:0.104}; cylinder@(0.003, 0.001, 0.0) {radius:0.043, height:0.087} | (0.67, 0.65, 0.19) | (0.58, 0.38, 0.28) | solid | figure8 | v=1.28 amp=0.12 f=0.50Hz z=0.32 bob=0.06@0.55Hz |
| 11 | box | {hx: 0.043, hy: 0.053, hz: 0.1} | (0.18, 0.58, 0.69) | (0.47, 0.45, 0.92) | checker | waypoint | v=0.70 amp=0.21 f=0.37Hz z=0.28 bob=0.05@0.51Hz | wp=7 (0.0,0.0) (4.9,-0.1) (8.6,0.2) (14.3,-0.1) (18.5,0.2) (21.4,-0.2) (27.1,-0.3) |
| 12 | sphere | {radius: 0.06} | (0.49, 0.88, 0.95) | (0.43, 0.20, 0.69) | noise | figure8 | v=1.50 amp=0.35 f=0.35Hz z=0.28 bob=0.05@0.52Hz |
| 13 | sphere | {radius: 0.067} | (0.16, 0.81, 0.45) | (0.69, 0.69, 0.36) | solid | sine | v=1.56 amp=0.27 f=0.23Hz z=0.33 bob=0.04@0.50Hz |
| 14 | torus | {R: 0.112, r: 0.025} | (0.59, 0.70, 0.63) | (0.24, 0.33, 0.77) | solid | sine | v=0.95 amp=0.20 f=0.56Hz z=0.30 bob=0.03@0.40Hz |
| 15 | torus | {R: 0.113, r: 0.025} | (0.57, 0.37, 0.33) | (0.78, 0.36, 0.27) | checker | linear | v=0.89 amp=0.13 f=0.58Hz z=0.27 bob=0.03@0.36Hz |
| 16 | cylinder | {radius: 0.078, height: 0.169} | (0.20, 0.35, 0.72) | (0.71, 0.71, 0.53) | gradient | sine | v=1.30 amp=0.22 f=0.43Hz z=0.30 bob=0.05@0.48Hz |
| 17 | torus | {R: 0.08, r: 0.034} | (0.77, 0.34, 0.18) | (0.89, 0.54, 0.61) | checker | waypoint | v=1.17 amp=0.27 f=0.49Hz z=0.28 bob=0.03@0.69Hz | wp=7 (0.0,0.0) (3.6,0.3) (9.5,-0.0) (11.4,-0.3) (14.9,0.3) (18.7,0.0) (24.1,0.2) |
| 18 | torus | {R: 0.084, r: 0.026} | (0.29, 0.80, 0.49) | (0.17, 0.35, 0.69) | noise | pause_pulse | v=1.24 amp=0.31 f=0.46Hz z=0.22 bob=0.05@0.51Hz | duty=0.55 T=2.87s |
| 19 | composite | parts[2]: sphere@(0.038, -0.039, 0.0) {radius:0.038}; cylinder@(-0.004, -0.017, 0.0) {radius:0.042, height:0.06} | (0.33, 0.91, 0.78) | (0.90, 0.35, 0.66) | solid | sine | v=1.36 amp=0.24 f=0.55Hz z=0.23 bob=0.04@0.67Hz |
