#!/usr/bin/env bash
# 一键搭建 RoboMaster S1 仿真/训练虚拟环境 (.venv-sim) — Linux / macOS
# 用法：bash scripts/setup_sim.sh

set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

echo "=== [1/4] 检测 Python (需要 3.10 - 3.13) ==="
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -c 'import sys; assert (3, 10) <= sys.version_info[:2] < (3, 14), f"Need Python 3.10-3.13, got {sys.version}"'

if [ ! -d ".venv-sim" ]; then
  echo "=== [2/4] 创建虚拟环境 .venv-sim ==="
  "$PYTHON_BIN" -m venv .venv-sim
else
  echo "=== [2/4] .venv-sim 已存在，跳过创建 ==="
fi

VPY="$REPO/.venv-sim/bin/python"
echo "=== [3/4] 安装项目与运行依赖 ==="
"$VPY" -m pip install --upgrade pip
"$VPY" -m pip install -e ".[dev]"
"$VPY" -m pip install -r deploy/robomaster/bridge/requirements.txt

echo "=== [4/4] 执行安装自检 ==="
"$VPY" scripts/train.py --list
"$VPY" deploy/robomaster/run_s1.py doctor

echo ""
echo "安装完成！请阅读 docs/BEGINNER_GUIDE.zh.md 开始训练或离线测试。"
