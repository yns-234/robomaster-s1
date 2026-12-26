param([string]$Title = 'MuJoCo')
# Bring the real MuJoCo viewer window to the foreground and maximise it so the desktop screenshot shows all 20 S1 robots.
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class WinFocus {
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr hWnd, IntPtr hWndInsertAfter, int X, int Y, int cx, int cy, uint uFlags);
}
"@
$procs = Get-Process | Where-Object { $_.MainWindowTitle -like "*$Title*" }
if (-not $procs) { Write-Output "no window matching $Title"; exit 1 }
foreach ($p in $procs) {
  $h = $p.MainWindowHandle
  [WinFocus]::ShowWindow($h, 3) | Out-Null          # SW_MAXIMIZE
  [WinFocus]::SetWindowPos($h, [IntPtr]::Zero, 0, 0, 0, 0, 0x0043) | Out-Null  # topmost-ish: NOSIZE|NOMOVE|SHOWWINDOW
  [WinFocus]::BringWindowToTop($h) | Out-Null
  [WinFocus]::SetForegroundWindow($h) | Out-Null
  Write-Output ("focused [{0}] pid={1} title={2}" -f $p.ProcessName, $p.Id, $p.MainWindowTitle)
}
Start-Sleep -Milliseconds 900