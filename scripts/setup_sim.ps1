# 一键搭建 RoboMaster S1 仿真/训练虚拟环境 (.venv-sim) — Windows PowerShell
# 用法：在仓库根目录右键 -> 使用 PowerShell 运行，或执行：
#   powershell -ExecutionPolicy Bypass -File scripts\setup_sim.ps1

$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Repo

Write-Host "=== [1/4] 检测 Python (需要 3.10 - 3.13) ===" -ForegroundColor Cyan
$pyCmd = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }
if ($pyCmd -eq "py") {
    $ver = & py -3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
} else {
    $ver = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
}
Write-Host "检测到 Python 版本: $ver"

$Venv = Join-Path $Repo ".venv-sim"
if (-not (Test-Path $Venv)) {
    Write-Host "=== [2/4] 创建虚拟环境 .venv-sim ===" -ForegroundColor Cyan
    if ($pyCmd -eq "py") { & py -3 -m venv $Venv } else { & python -m venv $Venv }
} else {
    Write-Host "=== [2/4] .venv-sim 已存在，跳过创建 ===" -ForegroundColor Yellow
}

$VPy = Join-Path $Venv "Scripts\python.exe"
Write-Host "=== [3/4] 安装项目与开发依赖 (pip install -e .[dev]) ===" -ForegroundColor Cyan
& $VPy -m pip install --upgrade pip
& $VPy -m pip install -e ".[dev]"
& $VPy -m pip install -r (Join-Path $Repo "deploy\robomaster\bridge\requirements.txt")

Write-Host "=== [4/4] 执行安装自检 ===" -ForegroundColor Cyan
& $VPy (Join-Path $Repo "scripts\train.py") --list
& $VPy (Join-Path $Repo "deploy\robomaster\run_s1.py") doctor

Write-Host ""
Write-Host "安装完成！接下来请先阅读 docs\BEGINNER_GUIDE.zh.md 开始训练或离线测试。" -ForegroundColor Green
