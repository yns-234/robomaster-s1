param(
  [string]$Until = "08:00",
  [int]$PollSeconds = 15
)
# Watchdog for the Stage-C v4-vel student (gimbal_track with 4-channel proprio:
# gimbal joint position + joint-rate).  Same loop contract as the main
# watchdog_training.ps1: every PollSeconds, if no train_gimbal_track_distill
# process is alive, start the next round `distill_v4_vel_round{n}` resuming from
# the best v4-vel checkpoint so far.  Round 1 is BC from scratch
# (--proprio-dim 4); round >=2 is DAgger on top of the best v4-vel ckpt.
# Never kills anything.  Writes its own log/status files so it does not clash
# with the main watchdog (which keeps running Stage B only).
$ErrorActionPreference = 'Continue'
$REPO    = 'D:\robomaster project\jumper-main\jumper-main'
$PY      = Join-Path $REPO '.venv-sim\Scripts\python.exe'
$EXPORTS = 'D:\robomaster project\exports'
$C_ROOT  = Join-Path $EXPORTS 'robomaster_gimbal_track'
$LOG     = Join-Path $EXPORTS 'watchdog_gimbal_vel.log'
$STATUS  = Join-Path $EXPORTS 'watchdog_gimbal_vel_status.json'
$env:ROBOMASTER_MODEL = 'v4'

function Write-Log([string]$m) {
  $line = "$(Get-Date -Format 'HH:mm:ss') $m"
  Add-Content -Path $LOG -Value $line -Encoding UTF8
}

function Get-Deadline([string]$until) {
  $now = Get-Date
  $parts = $until.Split(':')
  $t = Get-Date -Year $now.Year -Month $now.Month -Day $now.Day -Hour ([int]$parts[0]) -Minute ([int]$parts[1]) -Second 0
  if ($t -le $now) { $t = $t.AddDays(1) }
  return $t
}

function Get-Running {
  @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'train_gimbal_track_distill' })
}

function Read-JsonFile([string]$p) {
  try { if (Test-Path $p) { return (Get-Content -Raw -Path $p -Encoding UTF8 | ConvertFrom-Json) } } catch {}
  return $null
}

function Get-VBest {
  $best = $null; $bestMetric = [double]::MaxValue
  $dirs = @(Get-ChildItem $C_ROOT -Directory -ErrorAction SilentlyContinue | Where-Object {
      $_.Name -like 'distill_v4_vel_round*' -and (Test-Path (Join-Path $_.FullName 'student_best.pt'))
  })
  foreach ($d in $dirs) {
    $r = Read-JsonFile (Join-Path $d.FullName 'distill_report.json')
    if ($r -eq $null -or $null -eq $r.best_mean_composite_deg) { continue }
    $m = [double]$r.best_mean_composite_deg
    if ($m -lt $bestMetric) { $bestMetric = $m; $best = $d }
  }
  if ($best -eq $null) { return $null }
  return @{ path = (Join-Path $best.FullName 'student_best.pt'); metric = $bestMetric; dir = $best.Name }
}

function Start-VRound {
  $n = 1
  $existing = @(Get-ChildItem $C_ROOT -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^distill_v4_vel_round(\d+)$' })
  if ($existing.Count -gt 0) { $n = 1 + ($existing | ForEach-Object { [int]($_.Name -replace '^distill_v4_vel_round', '') } | Measure-Object -Maximum).Maximum }
  $out = Join-Path $C_ROOT "distill_v4_vel_round$n"
  $live = Join-Path $C_ROOT 'live'
  $log = Join-Path $live "distill_v4_vel_round$n.log"
  $err = Join-Path $live "distill_v4_vel_round$n.err"
  $vb = Get-VBest
  if ($n -eq 1 -or $vb -eq $null) {
    $mode = 'bc'; $lr = 1.0e-3; $noise = 0.0; $resume = $null
  } else {
    $lrs = @(3e-4, 2e-4, 1.5e-4, 1e-4)
    $mode = 'dagger'; $lr = $lrs[[Math]::Min($n - 2, $lrs.Count - 1)]; $noise = 0.08; $resume = $vb.path
  }
  $arg = 'tools\robomaster\train_gimbal_track_distill.py --teacher-checkpoint "logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt" --out "' + $out + '" --mode ' + $mode
  if ($resume -ne $null) { $arg += ' --resume "' + $resume + '"' }
  $arg += " --num-envs 32 --iterations 400 --eval-every 15 --eval-episodes 24 --save-interval 15 --dagger-noise $noise --lr $lr --lr-min-frac 0.1 --max-minutes 40 --device cuda:0 --image-width 224 --image-height 126 --residual-proprio 1 --spatial-softmax 1 --kp-weight 1.0 --proprio-dim 4 --seed $((42 + $n))"
  $p = Start-Process -FilePath $PY -ArgumentList $arg -WorkingDirectory $REPO -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
  $p.Id | Set-Content (Join-Path $live 'distill_v4_vel_round_current.pid')
  Write-Log "V4VEL round $n ($mode) launched pid=$($p.Id) lr=$lr resume=$resume (best=$($vb.metric)) out=$out"
}

$deadline = Get-Deadline $Until
Write-Log "vel-watchdog start pid=$PID until=$($deadline.ToString('yyyy-MM-dd HH:mm'))"
$lastLaunch = [datetime]::MinValue
while ((Get-Date) -lt $deadline) {
  $snap = @{ time = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'); pid = $PID }
  try {
    $pc = Get-Running
    if ($pc.Count -eq 0 -and ((Get-Date) - $lastLaunch).TotalSeconds -ge 60) {
      Start-VRound
      $lastLaunch = Get-Date
      Start-Sleep -Seconds 3
      $pc = Get-Running
    }
    $snap.c_pids = @($pc | ForEach-Object { $_.ProcessId })
    $vb = Get-VBest; if ($vb -ne $null) { $snap.v_best = $vb }
  } catch { Write-Log "loop error: $_" }
  try { $snap | ConvertTo-Json -Depth 5 | Set-Content -Path $STATUS -Encoding UTF8 } catch {}
  Start-Sleep -Seconds $PollSeconds
}
Write-Log "vel-watchdog exit: deadline $($deadline.ToString('HH:mm')) reached"