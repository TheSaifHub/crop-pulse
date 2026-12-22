<#
.SYNOPSIS
  Fresh simulated session for rehearsal. Keeps uploaded scans, saved comparisons, device records and trained models.
  Stop the running demo first (Ctrl+C), or use the "Reset simulation" button in the app.
#>
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$env:CROPPULSE_ROOT = $Root
& (Join-Path $Root ".venv\Scripts\python.exe") -m croppulse_api.reset
