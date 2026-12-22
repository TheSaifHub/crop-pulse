<#
.SYNOPSIS
  CropPulse setup: creates the isolated Python 3.11 environment, installs pinned
  dependencies, installs locked frontend packages and builds the UI.
.DESCRIPTION
  Safe to re-run: existing environments and packages are reused.
  Prerequisites: Python 3.11 (python.org installer, available as `py -3.11`),
  Node.js 18+ with npm. No administrator rights or Docker needed.
  If script execution is disabled, run:
    powershell -ExecutionPolicy Bypass -File .\setup.ps1
#>
[CmdletBinding()]
param(
    [switch]$SkipBrowsers,
    [switch]$SkipFrontend
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location -LiteralPath $Root

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Green }
function Fail($msg) { Write-Host "`nSETUP FAILED: $msg" -ForegroundColor Red; exit 1 }

Step "Checking prerequisites"
$pyExe = $null; $pyArgs = @()
try { $v = & py -3.11 --version 2>$null; if ($LASTEXITCODE -eq 0) { $pyExe = "py"; $pyArgs = @("-3.11") } } catch {}
if (-not $pyExe) {
    try { $v = & python --version 2>$null; if ($v -match "3\.11\.") { $pyExe = "python" } } catch {}
}
if (-not $pyExe) { Fail "Python 3.11 not found. Install it from https://www.python.org/downloads/release/python-3119/ (tick 'py launcher')." }
Write-Host "Python: $v"
$node = Get-Command node -ErrorAction SilentlyContinue
if (-not $node -and -not $SkipFrontend) { Fail "Node.js not found. Install Node 18+ from https://nodejs.org/" }
if ($node) { Write-Host "Node:   $(node --version)" }

$Venv = Join-Path $Root ".venv"
$VPy = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $VPy)) {
    Step "Creating virtual environment in .venv"
    & $pyExe @pyArgs -m venv "$Venv"
    if ($LASTEXITCODE -ne 0) { Fail "Could not create the virtual environment." }
}

Step "Installing pinned Python packages (PyTorch CPU build; first run downloads ~250 MB)"
& "$VPy" -m pip install --disable-pip-version-check -q --upgrade "pip==24.3.1" "setuptools==75.6.0" wheel
& "$VPy" -m pip install --disable-pip-version-check --default-timeout=300 --retries 8 -r (Join-Path $Root "requirements-torch.txt")
if ($LASTEXITCODE -ne 0) { Fail "PyTorch install failed. Check your connection and re-run .\setup.ps1 (completed downloads are cached)." }
& "$VPy" -m pip install --disable-pip-version-check --default-timeout=300 --retries 8 -r (Join-Path $Root "requirements.lock.txt")
if ($LASTEXITCODE -ne 0) { Fail "pip install failed. Check your connection and re-run .\setup.ps1 (completed downloads are cached)." }
& "$VPy" -m pip install --disable-pip-version-check -q --no-deps -e "$Root"
if ($LASTEXITCODE -ne 0) { Fail "Editable install of the CropPulse packages failed." }

if (-not $SkipFrontend) {
    Step "Installing locked frontend packages (npm ci)"
    Push-Location -LiteralPath (Join-Path $Root "frontend")
    try {
        npm ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { Fail "npm ci failed." }
        Step "Building the production UI"
        npm run build
        if ($LASTEXITCODE -ne 0) { Fail "Frontend build failed." }
        if (-not $SkipBrowsers) {
            Step "Installing the Playwright Chromium browser for UI tests (~150 MB, once)"
            npx playwright install chromium
            if ($LASTEXITCODE -ne 0) { Write-Host "Playwright browser install failed; UI tests will be skipped until it succeeds." -ForegroundColor Yellow }
        }
    } finally { Pop-Location }
}

Step "Setup complete"
Write-Host "Next: .\prepare.ps1 -Profile quick   (downloads data, trains and evaluates; ~15-25 min on CPU)"
