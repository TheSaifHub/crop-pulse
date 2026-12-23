<#
.SYNOPSIS
  CropPulse preparation: obtain data, train both models, evaluate, run the research
  analyses and write the results sheet. Resumable - re-run after any interruption.
.EXAMPLE
  .\prepare.ps1 -Profile quick                       # ~15-25 min on a laptop CPU, ~12 MB download
  .\prepare.ps1 -Profile quick -LocalDir 'D:\datasets\PlantVillage-Dataset'
  .\prepare.ps1 -Profile quick -Zip 'D:\downloads\data.zip'
  .\prepare.ps1 -Profile full                        # all ~5,450 tomato images; 1-3 h CPU
  .\prepare.ps1 -Profile quick -Retrain -FreshFeatures   # retrain from scratch, honest timings
  .\prepare.ps1 -Profile quick -RebuildValidator        # refit the input validator (~1.45 GB download on first use)
#>
[CmdletBinding()]
param(
    [ValidateSet("quick", "full")][string]$Profile = "quick",
    [string]$LocalDir,
    [string]$Zip,
    [switch]$Retrain,
    [switch]$FreshFeatures,
    [switch]$SkipResearch,
    [switch]$RebuildValidator
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$VPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $VPy)) { Write-Host "Run .\setup.ps1 first." -ForegroundColor Red; exit 1 }
$env:CROPPULSE_ROOT = $Root
$env:TORCH_HOME = Join-Path $Root "data\torch-cache"
$env:PYTHONIOENCODING = "utf-8"

$args2 = @("-m", "croppulse_ml.pipeline", "--profile", $Profile)
if ($LocalDir) { $args2 += @("--local-dir", $LocalDir) }
if ($Zip) { $args2 += @("--zip", $Zip) }
if ($Retrain) { $args2 += "--retrain" }
if ($FreshFeatures) { $args2 += "--fresh-features" }
if ($SkipResearch) { $args2 += "--skip-research" }
if ($RebuildValidator) { $args2 += "--rebuild-validator" }

$free = (Get-PSDrive -Name ((Get-Item -LiteralPath $Root).PSDrive.Name)).Free / 1GB
Write-Host ("Free disk space: {0:N1} GB" -f $free)
if ($free -lt 2) { Write-Host "Less than 2 GB free; preparation may fail." -ForegroundColor Yellow }

& "$VPy" @args2
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nPreparation stopped (exit $LASTEXITCODE). Fix the message above and re-run the same command; finished steps are reused." -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "`nNext: .\check.ps1 -Profile $Profile   then   .\demo.ps1 -Profile $Profile" -ForegroundColor Green
