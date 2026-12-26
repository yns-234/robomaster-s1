# 一键搭建 RoboMaster S1 路线 A 真机独立环境 (.venv-s1, Python 3.8)
# 官方 robomaster==0.1.1.68 SDK 仅支持 Python 3.6 - 3.8，严禁装入 .venv-sim！
# 建议先安装 Python 3.8（或用 pyenv / conda / uv 提供 Python 3.8）。

$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Repo

$py38 = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    try {
        & py -3.8 -c "import sys; print(sys.version)" | Out-Null
        $py38 = @("py", "-3.8")
    } catch {}
}
if (-not $py38) {
    Write-Error "未检测到 Python 3.8！请先安装 Python 3.8（例如 python.org 下载 3.8.x 或使用 uv python install 3.8），然后重跑本脚本。"
    exit 1
}

$Venv = Join-Path $Repo ".venv-s1"
if (-not (Test-Path $Venv)) {
    Write-Host "=== 创建真机隔离环境 .venv-s1 (Python 3.8) ===" -ForegroundColor Cyan
    & $py38[0] $py38[1] -m venv $Venv
}

$VPy = Join-Path $Venv "Scripts\python.exe"
Write-Host "=== 安装官方 RoboMaster SDK 与真机推理依赖 ===" -ForegroundColor Cyan
& $VPy -m pip install --upgrade pip
& $VPy -m pip install -r (Join-Path $Repo "deploy\robomaster\requirements-s1.txt")

Write-Host "=== 执行真机前只读体检 ===" -ForegroundColor Cyan
& $VPy (Join-Path $Repo "deploy\robomaster\run_s1.py") doctor --real

Write-Host ""
Write-Host ".venv-s1 安装完成！连接真机前请务必阅读 deploy\robomaster\CALIBRATION.md 并按步骤完成标定。" -ForegroundColor Green
