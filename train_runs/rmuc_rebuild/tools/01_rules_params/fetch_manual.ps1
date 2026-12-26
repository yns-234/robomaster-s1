# Download official RMUC rule manuals into project docs folder.
# Only writes inside D:\robomaster project. No existing files touched.
$ErrorActionPreference = 'Stop'
$docs = 'D:\robomaster project\train_runs\rmuc_rebuild\docs'
New-Item -ItemType Directory -Force -Path $docs | Out-Null

$targets = @(
    @{
        Out = Join-Path $docs 'RMUC2025_rule_manual_V2.1.0.pdf'
        Url = 'https://terra-1-g.djicdn.com/b2a076471c6c4b72b574a977334d3e05/RM2025/RoboMaster%202025%20%E6%9C%BA%E7%94%B2%E5%A4%A7%E5%B8%88%E8%B6%85%E7%BA%A7%E5%AF%B9%E6%8A%97%E8%B5%9B%E6%AF%94%E8%B5%9B%E8%A7%84%E5%88%99%E6%89%8B%E5%86%8CV2.1.0%EF%BC%8820250802%EF%BC%89.pdf'
    },
    @{
        Out = Join-Path $docs 'RMUC2026_rule_manual_V1.4.0.pdf'
        Url = 'https://bbs-web-static.robomaster.com/38afa6d7914345f7bb5d496692fd429b1773977681621/RoboMaster%202026%20%E6%9C%BA%E7%94%B2%E5%A4%A7%E5%B8%88%E8%B6%85%E7%BA%A7%E5%AF%B9%E6%8A%97%E8%B5%9B%E6%AF%94%E8%B5%9B%E8%A7%84%E5%88%99%E6%89%8B%E5%86%8CV1.4.0%EF%BC%8820260320%EF%BC%89.pdf'
    }
)

foreach ($t in $targets) {
    if (Test-Path -LiteralPath $t.Out) {
        Write-Output ("EXISTS: " + $t.Out)
        continue
    }
    try {
        Invoke-WebRequest -Uri $t.Url -OutFile $t.Out -UseBasicParsing -TimeoutSec 90
        $f = Get-Item -LiteralPath $t.Out
        Write-Output ("OK: " + $f.FullName + " bytes=" + $f.Length)
    } catch {
        Write-Output ("ERR: " + $t.Url + " :: " + $_.Exception.Message)
    }
}
