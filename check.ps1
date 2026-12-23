<#
.SYNOPSIS
  Preflight checks before a demo: environment, application database schema, model, labels, sample inference,
  stored-prediction reproducibility, Grad-CAM, metrics, offline UI assets and the
  full demo path (scan -> Grad-CAM -> alert -> comparison -> PDF), with outbound
  network blocked. Optional: -Tests also runs the pytest suite.
.EXAMPLE
  .\check.ps1 -Profile quick
  .\check.ps1 -Profile quick -Tests
#>
[CmdletBinding()]
param(
    [ValidateSet("quick", "full")][string]$Profile = "quick",
    [switch]$Tests
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $VPy)) { Write-Host "Run .\setup.ps1 first." -ForegroundColor Red; exit 1 }
$env:CROPPULSE_ROOT = $Root
$env:CROPPULSE_PROFILE = $Profile
$env:TORCH_HOME = Join-Path $Root "data\torch-cache"
& "$VPy" -m croppulse_api.check --profile $Profile
$code = $LASTEXITCODE
if ($Tests -and $code -eq 0) {
    Write-Host "Running test suite (network disabled for tests)..." -ForegroundColor Cyan
    & "$VPy" -m pytest (Join-Path $Root "tests") -q -p no:cacheprovider
    $code = $LASTEXITCODE
}
exit $code
