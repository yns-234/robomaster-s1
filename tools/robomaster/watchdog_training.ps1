param(
  [string]$Until = "08:00",
  [int]$PollSeconds = 15,
  [switch]$StageCOnly,
  [switch]$StageBOnly,
  [switch]$NoLaunch
)
# Watchdog for Stage B (vision_avoid_hard) and Stage C (gimbal_track) v4 distillation.
# Runs from Windows PowerShell (not python) so that a python cleanup never kills it.
# Every PollSeconds: if no training process is alive for a stage, start the next
# round resuming from the best checkpoint found so far.  Each round has its own
# output dir and log.  Loop until -Until (local clock, HH:mm).  Never kills anything.
$ErrorActionPreference = 'Continue'
$REPO    = 'D:\robomaster project\jumper-main\jumper-main'
$PY      = Join-Path $REPO '.venv-sim\Scripts\python.exe'
$EXPORTS = 'D:\robomaster project\exports'
$C_ROOT  = Join-Path $EXPORTS 'robomaster_gimbal_track'
$B_ROOT  = Join-Path $EXPORTS 'robomaster_vision_4c_hard'
$LOG     = Join-Path $EXPORTS 'watchdog_training.log'
$STATUS  = Join-Path $EXPORTS 'watchdog_training_status.json'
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

function Get-Running([string]$pattern) {
  @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'watchdog_training' })
}

function Read-JsonFile([string]$p) {
  try { if (Test-Path $p) { return (Get-Content -Raw -Path $p -Encoding UTF8 | ConvertFrom-Json) } } catch {}
  return $null
}

# ---------------------------------------------------------------- Stage C ----
function Get-CBest {
  # candidate dirs: spatial-softmax students ('ss' in name) or the legacy plain run
  $best = $null; $bestMetric = [double]::MaxValue
  $dirs = @(Get-ChildItem $C_ROOT -Directory -ErrorAction SilentlyContinue | Where-Object {
      ($_.Name -like 'distill_v4_224_ss*' -or $_.Name -like 'distill_v4_ss_round*') -and (Test-Path (Join-Path $_.FullName 'student_best.pt'))
  })
  foreach ($d in $dirs) {
    $r = Read-JsonFile (Join-Path $d.FullName 'distill_report.json')
    $m = [double]::MaxValue
    if ($r -ne $null -and $null -ne $r.best_mean_composite_deg) { $m = [double]$r.best_mean_composite_deg }
    # prefer dirs that actually saved a non-initial best checkpoint
    if ($m -lt $bestMetric -or ($best -eq $null)) { $bestMetric = $m; $best = $d }
  }
  if ($best -eq $null) {
    $fallback = Join-Path $C_ROOT 'distill_v4_224_ss_bc\student_best.pt'
    if (Test-Path $fallback) { return @{ path = $fallback; metric = 39.2; dir = 'distill_v4_224_ss_bc' } }
    return $null
  }
  return @{ path = (Join-Path $best.FullName 'student_best.pt'); metric = $bestMetric; dir = $best.Name }
}

function Start-CRound {
  $n = 1
  $existing = @(Get-ChildItem $C_ROOT -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^distill_v4_ss_round(\d+)$' })
  if ($existing.Count -gt 0) { $n = 1 + ($existing | ForEach-Object { [int]($_.Name -replace '^distill_v4_ss_round', '') } | Measure-Object -Maximum).Maximum }
  $out = Join-Path $C_ROOT "distill_v4_ss_round$n"
  $cb = Get-CBest
  $lrs = @(5e-4, 3e-4, 2e-4, 1.5e-4, 1e-4)
  $lr = $lrs[[Math]::Min($n - 1, $lrs.Count - 1)]
  $live = Join-Path $C_ROOT 'live'
  $log = Join-Path $live "distill_v4_ss_round$n.log"
  $err = Join-Path $live "distill_v4_ss_round$n.err"
  $arg = 'tools\robomaster\train_gimbal_track_distill.py --teacher-checkpoint "logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt" --out "' + $out + '" --mode dagger'
  if ($cb -ne $null) { $arg += ' --resume "' + $cb.path + '"' }
  $arg += " --num-envs 32 --iterations 400 --eval-every 15 --eval-episodes 24 --save-interval 15 --dagger-noise 0.08 --lr $lr --lr-min-frac 0.1 --max-minutes 45 --device cuda:0 --image-width 224 --image-height 126 --residual-proprio 1 --spatial-softmax 1 --kp-weight 1.0 --seed $((42 + $n))"
  $p = Start-Process -FilePath $PY -ArgumentList $arg -WorkingDirectory $REPO -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
  $p.Id | Set-Content (Join-Path $live 'distill_v4_ss_round_current.pid')
  Write-Log "STAGE C round $n launched pid=$($p.Id) lr=$lr resume=$($cb.path) (best_metric=$($cb.metric)) out=$out"
}

# ---------------------------------------------------------------- Stage B ----
function Get-BBest {
  $best = $null; $bestMetric = [double]::MinValue
  $dirs = @(Get-ChildItem $B_ROOT -Directory -ErrorAction SilentlyContinue | Where-Object {
      ($_.Name -like 'distill_v4*') -and (Test-Path (Join-Path $_.FullName 'student_best.pt'))
  })
  foreach ($d in $dirs) {
    $r = Read-JsonFile (Join-Path $d.FullName 'distill_report.json')
    $m = 0.0
    if ($r -ne $null -and $null -ne $r.best_random_success) { $m = [double]$r.best_random_success }
    if ($m -gt $bestMetric -or $best -eq $null) { $bestMetric = $m; $best = $d }
  }
  if ($best -eq $null) { return $null }
  return @{ path = (Join-Path $best.FullName 'student_best.pt'); metric = $bestMetric; dir = $best.Name }
}

function Start-BRound {
  $n = 1
  $existing = @(Get-ChildItem $B_ROOT -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^distill_v4_round(\d+)$' })
  if ($existing.Count -gt 0) { $n = 1 + ($existing | ForEach-Object { [int]($_.Name -replace '^distill_v4_round', '') } | Measure-Object -Maximum).Maximum }
  $out = Join-Path $B_ROOT "distill_v4_round$n"
  $bb = Get-BBest
  $teacher = 'logs\robomaster_s1_v2\robomaster.vision_avoid_hard\2026-12-20_20-55-06\model_799.pt'
  if (-not (Test-Path (Join-Path $REPO $teacher))) {
    $teacher = (Get-ChildItem (Join-Path $REPO 'logs\robomaster_s1_v2\robomaster.vision_avoid_hard') -Recurse -Filter 'model_799.pt' | Select-Object -First 1).FullName
  }
  $live = Join-Path $B_ROOT 'live'
  $log = Join-Path $live "distill_v4_round$n.log"
  $err = Join-Path $live "distill_v4_round$n.err"
  if ($n -eq 1) {
    $mode = 'bc'; $lr = 1.0e-3; $iters = 600; $ev = 25; $noise = 0.0
  } else {
    $mode = 'dagger'; $lr = 5.0e-4; $iters = 400; $ev = 20; $noise = 0.05
  }
  $arg = 'tools\robomaster\train_vision_distill_hard.py --teacher-checkpoint "' + $teacher + '" --out "' + $out + '" --mode ' + $mode
  if ($bb -ne $null) { $arg += ' --resume "' + $bb.path + '"' }
  $arg += " --image-width 96 --image-height 54 --num-envs 32 --iterations $iters --eval-every $ev --eval-episodes 64 --save-interval $ev --lr $lr --lr-min-frac 0.1 --max-minutes 45 --dagger-noise $noise --seed $((42 + $n)) --device cuda:0"
  $p = Start-Process -FilePath $PY -ArgumentList $arg -WorkingDirectory $REPO -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
  $p.Id | Set-Content (Join-Path $live 'distill_v4_round_current.pid')
  Write-Log "STAGE B round $n ($mode) launched pid=$($p.Id) lr=$lr resume=$($bb.path) (best_success=$($bb.metric)) out=$out"
}

# ------------------------------------------------------------------- main ----
$deadline = Get-Deadline $Until
Write-Log "watchdog start pid=$PID until=$($deadline.ToString('yyyy-MM-dd HH:mm')) StageCOnly=$StageCOnly StageBOnly=$StageBOnly NoLaunch=$NoLaunch"
while ((Get-Date) -lt $deadline) {
  $snap = @{ time = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'); pid = $PID }
  try {
    if (-not $StageBOnly) {
      $pc = Get-Running 'train_gimbal_track_distill'
      if ($pc.Count -eq 0 -and -not $NoLaunch) { Start-CRound; Start-Sleep -Seconds 3; $pc = Get-Running 'train_gimbal_track_distill' }
      $snap.c_pids = @($pc | ForEach-Object { $_.ProcessId })
      $cb = Get-CBest; if ($cb -ne $null) { $snap.c_best = $cb }
    }
    if (-not $StageCOnly) {
      $pb = Get-Running 'train_vision_distill_hard'
      if ($pb.Count -eq 0 -and -not $NoLaunch) { Start-BRound; Start-Sleep -Seconds 3; $pb = Get-Running 'train_vision_distill_hard' }
      $snap.b_pids = @($pb | ForEach-Object { $_.ProcessId })
      $bb = Get-BBest; if ($bb -ne $null) { $snap.b_best = $bb }
    }
  } catch { Write-Log "loop error: $_" }
  try { $snap | ConvertTo-Json -Depth 5 | Set-Content -Path $STATUS -Encoding UTF8 } catch {}
  Start-Sleep -Seconds $PollSeconds
}
Write-Log "watchdog exit: deadline $($deadline.ToString('HH:mm')) reached"
