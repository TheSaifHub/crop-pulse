<#
.SYNOPSIS
  Starts CropPulse at http://127.0.0.1:8000 (one local process: API + UI).
.EXAMPLE
  .\demo.ps1 -Profile quick
  .\demo.ps1 -Profile quick -Reset      # fresh simulated session (keeps scans, devices, models)
  .\demo.ps1 -SensorSource device       # show only readings posted by real devices
#>
[CmdletBinding()]
param(
    [ValidateSet("quick", "full")][string]$Profile = "quick",
    [ValidateSet("simulated", "device")][string]$SensorSource = "simulated",
    [int]$Port = 8000,
    [switch]$Reset,
    [switch]$NoBrowser
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $VPy)) { Write-Host "Run .\setup.ps1 first." -ForegroundColor Red; exit 1 }
if (-not (Test-Path -LiteralPath (Join-Path $Root "frontend\dist\index.html"))) {
    Write-Host "UI build missing. Run .\setup.ps1 (or: cd frontend; npm run build)." -ForegroundColor Red; exit 1
}
$env:CROPPULSE_PROFILE = $Profile
$env:CROPPULSE_SENSOR_SOURCE = $SensorSource
$env:CROPPULSE_ROOT = $Root
if ($Reset) { & "$VPy" -m croppulse_api.reset }

$url = "http://127.0.0.1:$Port"
Write-Host ""
Write-Host "CropPulse  ($Profile profile, $SensorSource sensors)" -ForegroundColor Green
Write-Host "Open:      $url"
Write-Host "Stop:      Ctrl+C"
Write-Host ""
if (-not $NoBrowser) {
    Start-Job -ScriptBlock { param($u) Start-Sleep -Seconds 3; Start-Process $u } -ArgumentList $url | Out-Null
}
& "$VPy" -m croppulse_api.server --port $Port
