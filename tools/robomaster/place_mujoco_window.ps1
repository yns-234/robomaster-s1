param([string]$Title = 'MuJoCo', [int]$X = 0, [int]$Y = 0, [int]$W = 1280, [int]$H = 800)
# Restore the MuJoCo viewer window and place it at an exact rectangle on the primary screen (so desktop screenshots show the whole scene).
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class WinPlace {
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT r);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr hWnd, IntPtr after, int x, int y, int cx, int cy, uint flags);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
}
"@
$procs = Get-Process | Where-Object { $_.MainWindowTitle -like "*$Title*" }
if (-not $procs) { Write-Output "no window matching $Title"; exit 1 }
foreach ($p in $procs) {
  $h = $p.MainWindowHandle
  $r = New-Object WinPlace+RECT
  [WinPlace]::GetWindowRect($h, [ref]$r) | Out-Null
  Write-Output ("before rect: L={0} T={1} R={2} B={3} ({4}x{5})" -f $r.L, $r.T, $r.R, $r.B, ($r.R - $r.L), ($r.B - $r.T))
  [WinPlace]::ShowWindow($h, 9) | Out-Null   # SW_RESTORE
  Start-Sleep -Milliseconds 400
  [WinPlace]::SetWindowPos($h, [IntPtr]::Zero, $X, $Y, $W, $H, 0x0040) | Out-Null  # SWP_SHOWWINDOW
  [WinPlace]::SetForegroundWindow($h) | Out-Null
  Start-Sleep -Milliseconds 400
  [WinPlace]::GetWindowRect($h, [ref]$r) | Out-Null
  Write-Output ("after  rect: L={0} T={1} R={2} B={3} ({4}x{5})" -f $r.L, $r.T, $r.R, $r.B, ($r.R - $r.L), ($r.B - $r.T))
}
Start-Sleep -Milliseconds 600