# 06 · 报告骨架与归档工具说明

## 1. 本子任务做了什么

在**不修改任何既有建模代码、不打开任何可视化窗口、不编造任何数字**的前提下，完成两件交付物：

1. 最终总报告骨架：`reports\00_report_skeleton.md`；
2. 归档脚本：`tools\archive\archive.py`（只复制，不删除 / 不移动原文件），并已真实运行产出归档快照与 `MANIFEST.json` / `MANIFEST.md`。

边界遵守（CONTRACT §0）：

- 新增文件仅位于 `train_runs\rmuc_rebuild\reports\` 与 `train_runs\rmuc_rebuild\tools\archive\`；
- 未修改受保护代码（`phys_scenes_v2.py`、`chassis_guard.py`、`mecanum_physics.py`、`eval_sweep_v2.py`）及其余既有文件；
- 未创建 MuJoCo 可视窗口、未创建 Renderer、未做 GPU 渲染；未碰真机 / ADB / 串口；未安装新软件包。

## 2. 总报告骨架说明（`reports\00_report_skeleton.md`）

### 2.1 章节结构（8 章 + 结论位）

| 章节 | 内容 |
|---|---|
| 0. 一句话结论 | 占位：集成复测完成后给出 PASS / FAIL 一句话结论 |
| 1. 任务目标与验收口径 | 验收口径 A1–A7：最大穿透 < 1 mm、无持续嵌入、无穿围挡/高地/建筑、姿态不翻车、真实桌面窗口可见、只改项目内文件、不碰真机 |
| 2. 官方数值 vs assumption 对照表 | 引用 01 规则核查报告与 `spec\field_spec.json`；official / assumption 逐行对照 |
| 3. 战场模块清单 | 模块名 / 尺寸 / 官方值出处 / assumption 说明 / 建模文件绝对路径 |
| 4. 碰撞与物理参数 | 引用 02 报告 + `tools\phys_params\contact_params.json`；推荐策略 P_static_C6 / P_wheel_C2 / 禁用 B_soft_C5 |
| 5. 穿透实测验收表 | 场景 101 / 102 / 103 × {最大穿透深度、持续嵌入、穿围挡/高地/建筑、深穿透、参数快照、位移、姿态、判定} |
| 6. 真实桌面 MuJoCo 窗口截图清单 | 截图绝对路径 / 场景 / 阶段 / 采集时间；离屏 Renderer 图不得入表 |
| 7. 未完成 / 未验证项与风险 | 未完成项 U1–U6 + 已知风险 1–10（引自 02 / 03 / 04 报告） |
| 8. 交付清单 | 全部产物绝对路径，按子任务分组 |

### 2.2 占位与不编造约定

- 所有数字位一律标注 `【待 Organizer 实测填入】`（或 `【待 01 规则核查填入】`）；骨架未填入任何未实测数值。
- 集成前基线（03 报告 scene 101：峰值 2.658 mm、7 起持续嵌入、FAIL）仅在 §5.1 作基线对照引用，**不得誊抄**进 §5 验收列。
- 02 报告中已由 headless 微实验实测的接触参数（solref / solimp / friction 推荐值）可在 §4 引用，标注来源为 02 报告；其余几何尺寸、摩擦 μ 均为 provisional / assumption，留待 official 核查与实测回填。
- 骨架中链接到尚未落盘的产物（`reports\01_rules_params.md`、05 集成产物等）均显式标注"待落盘后填入"。

## 3. 归档脚本用法（`tools\archive\archive.py`）

### 3.1 运行命令

```powershell
& "D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe" `
  "D:\robomaster project\train_runs\rmuc_rebuild\tools\archive\archive.py"
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--root <dir>` | 脚本上两级目录（即 `rmuc_rebuild\`） | 归档源根目录 |
| `--out <dir>` | `root\archive\<YYYYMMDD_HHMMSS>\` | 归档输出目录；必须位于 `root\archive\` 之下（安全护栏，防止写到项目外） |

### 3.2 归档范围与排除

- 纳入：`spec\`、`modules\`、`tools\`、`reports\`、`ref_images\`、`docs\` 下全部文件，以及根目录 `CONTRACT.md`。
- 排除：`archive\` 输出目录自身（避免自递归）、`__pycache__\` 目录、`*.pyc` 文件。

### 3.3 产物清单

归档目录内按相对路径原样复制文件，并生成：

- `MANIFEST.json` —— 机读清单，顶层字段：`source_root`、`archive_root`、`created_at`、`file_count`、`total_bytes`、`entries[]`；每个条目含：

| 字段 | 含义 |
|---|---|
| `rel_path` | 相对源根目录的 POSIX 路径 |
| `abs_path` | 源文件绝对路径 |
| `bytes` | 字节数 |
| `sha256` | 文件内容 SHA-256（分块读取） |
| `subtask` | 所属子任务归类标签 |
| `mtime` | 源文件修改时间（ISO 8601，秒级） |

- `MANIFEST.md` —— 可读版清单，按 `subtask` 分组的表格（相对路径 / 字节数 / sha256 前 16 位 / 修改时间）。

### 3.4 子任务归类规则

| 路径前缀 | 归类标签 |
|---|---|
| `tools\01_rules_params\`、`docs\`、`ref_images\` | `01_rules_params` |
| `tools\phys_params\`、`reports\02_*` | `02_contact_params` |
| `tools\contact_probe\`、`reports\03_*` | `03_contact_probe` |
| `modules\ground_paint\`、`tools\ground_paint\`、`reports\04_*` | `04_ground_paint` |
| `tools\integrate\`、`reports\05_*` | `05_integrate` |
| `tools\verify\` | `verify` |
| `tools\archive\`、`reports\06_*` | `06_archive` |
| `reports\00_*` | `00_report_skeleton` |
| `spec\` | `organizer_spec` |
| `CONTRACT.md` | `contract` |

### 3.5 安全保证

- 仅调用 `shutil.copy2` 复制；**不删除、不移动、不覆盖**源根目录内任何既有文件。
- 输出目录护栏：不在 `root\archive\` 之下则拒绝运行（退出码 2）。
- 脚本不打开窗口、不渲染、不联网、不安装包。

## 4. 已归档内容概览（截至本报告生成时）

### 4.1 最新快照

- 归档目录：`D:\robomaster project\train_runs\rmuc_rebuild\archive\20261222_184041\`
- 文件数：**90**；总字节：**35,690,325**
- 校验结果：90 个条目的字节数、SHA-256、归档副本与源文件逐一双向比对**全部一致（0 处不匹配）**；清单无自递归条目；必填字段无缺失。

| 所属子任务 | 文件数 |
|---|---:|
| `00_report_skeleton` | 1 |
| `01_rules_params` | 56 |
| `02_contact_params` | 4 |
| `03_contact_probe` | 3 |
| `04_ground_paint` | 8 |
| `05_integrate` | 1 |
| `06_archive` | 2 |
| `contract` | 1 |
| `organizer_spec` | 2 |
| `verify` | 12 |

### 4.2 历史快照（保留未删）

- `archive\20261222_183747\`（首次试运行，69 文件）
- `archive\20261222_183830\`（75 文件；运行时 `tools\verify\verify_field.py` 正被并行子任务写入，事后复核发现该文件副本与源不一致——属并行写入竞态，非脚本缺陷）
- `archive\20261222_183911\`（86 文件，写入平息后重跑，零不一致）
- `archive\20261222_184001\`（88 文件）
- `archive\20261222_184041\`（90 文件，纳入更新后的本报告与并行新增产物，当前有效快照）

### 4.3 说明与边界

- 本报告 `06_archive.md` 已收录于最新快照 `184001`；后续若再有产物落盘，需重跑脚本生成新时间戳快照。
- `tools\verify\renders\` 下为离屏 `mujoco.Renderer` 渲染图，归档仅作留存；按 §6 口径，它们**不属于**真实桌面窗口截图，不得填入总报告 §6 清单。
- 归档是**时点快照**：后续子任务新增 / 修改产物后，需重跑 `archive.py` 生成新时间戳快照；旧快照保留不删。

## 5. 复核方式

可随时用契约解释器重算校验（示例）：

```powershell
& "D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe" -c "
import json, hashlib, pathlib
snap = pathlib.Path(r'D:\robomaster project\train_runs\rmuc_rebuild\archive\20261222_184041')
man = json.loads((snap/'MANIFEST.json').read_text(encoding='utf-8'))
bad = []
for e in man['entries']:
    b = pathlib.Path(e['abs_path']).read_bytes()
    if len(b) != e['bytes'] or hashlib.sha256(b).hexdigest() != e['sha256']:
        bad.append(e['rel_path'])
print('entries:', len(man['entries']), 'mismatches:', bad)
"
```

## 6. 未解决 / 风险

1. **并行写入竞态**：多子任务同时落盘时归档可能取到文件中间态；建议各子任务写入稳定后再执行归档，或交付前以最新快照复核。
2. **快照不自动刷新**：归档不会监听文件变化；验收前必须重跑脚本生成包含最终产物的快照。
3. **归类标签兜底**：未在 §3.4 表内的新工具目录会落入 `tools/<目录名>` 兜底标签，需事后人工核对归属。
4. 本快照不含 01 规则核查报告、05 集成产物与桌面窗口截图（对应子任务尚未落盘，见总报告 §7.1）。

## 7. 交付清单（绝对路径）

- `D:\robomaster project\train_runs\rmuc_rebuild\reports\00_report_skeleton.md` —— 最终总报告骨架（数字位全部占位）
- `D:\robomaster project\train_runs\rmuc_rebuild\tools\archive\archive.py` —— 归档脚本（只复制，含安全护栏）
- `D:\robomaster project\train_runs\rmuc_rebuild\reports\06_archive.md` —— 本报告
- `D:\robomaster project\train_runs\rmuc_rebuild\archive\20261222_184041\MANIFEST.json` —— 当前有效快照机读清单
- `D:\robomaster project\train_runs\rmuc_rebuild\archive\20261222_184041\MANIFEST.md` —— 当前有效快照可读清单
