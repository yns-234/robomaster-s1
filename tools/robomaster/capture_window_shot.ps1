param(
  [string]$Title = 'MuJoCo',
  [Parameter(Mandatory=$true)][string]$Out
)
# Capture the WHOLE MuJoCo viewer window (even if larger than the screen) with PrintWindow(PW_RENDERFULLCONTENT).
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class WinCap2 {
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT r);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hwnd, IntPtr hdcBlt, uint nFlags);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
}
"@
[WinCap2]::SetProcessDPIAware() | Out-Null
$procs = Get-Process | Where-Object { $_.MainWindowTitle -like "*$Title*" }
if (-not $procs) { Write-Output "no window matching $Title"; exit 1 }
$p = $procs[0]
$h = $p.MainWindowHandle
$r = New-Object WinCap2+RECT
[WinCap2]::GetWindowRect($h, [ref]$r) | Out-Null
$w = $r.R - $r.L; $hh = $r.B - $r.T
$bmp = New-Object System.Drawing.Bitmap $w, $hh
$g = [System.Drawing.Graphics]::FromImage($bmp)
$hdc = $g.GetHdc()
$ok = [WinCap2]::PrintWindow($h, $hdc, 2)   # PW_RENDERFULLCONTENT
$g.ReleaseHdc($hdc)
$g.Dispose()
$dir = Split-Path -Parent $Out
if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()
Write-Output ("PrintWindow ok={0} size={1}x{2} -> {3} at {4}" -f $ok, $w, $hh, $Out, (Get-Date -Format 'HH:mm:ss'))