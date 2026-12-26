param(
  [Parameter(Mandatory=$true)][string]$Out,
  [switch]$ListWindows
)
# Capture the real Windows desktop (all screens) to a PNG, proving the real MuJoCo window is on screen.
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$vs = [System.Windows.Forms.SystemInformation]::VirtualScreen
$bmp = New-Object System.Drawing.Bitmap $vs.Width, $vs.Height
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($vs.Left, $vs.Top, 0, 0, $vs.Size)
$g.Dispose()
$dir = Split-Path -Parent $Out
if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()
Write-Output ("saved {0} {1}x{2} at {3}" -f $Out, $vs.Width, $vs.Height, (Get-Date -Format 'HH:mm:ss'))
if ($ListWindows) {
  Get-Process | Where-Object { $_.MainWindowTitle } | ForEach-Object { "window: [{0}] pid={1} title={2}" -f $_.ProcessName, $_.Id, $_.MainWindowTitle }
}