# Windows setup: checks what exists first, installs only what is missing.
# Usage (PowerShell, in the project folder):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Train
param([switch]$Train)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

Write-Host "== Checks =="
$py = Get-Command py -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host "Python launcher 'py' not found. Install Python 3.11+ from python.org (tick 'Add to PATH')."
    exit 1
}
$ver = & py -3 -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
Write-Host "python: $ver"
& py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) { Write-Host "Python 3.11+ required."; exit 1 }

if (Test-Path ".venv") {
    Write-Host ".venv: already exists"
} else {
    Write-Host ".venv: missing -> creating"
    & py -3 -m venv .venv
}
& .\.venv\Scripts\Activate.ps1

$extras = "dev,infer"
if ($Train) { $extras = "dev,infer,train" }

python -m pip install --upgrade pip -q
python -m pip install -e ".[$extras]" -q
# Tip: on a PC with an NVIDIA GPU, install the CUDA build of torch from pytorch.org
# before running with -Train; otherwise the CPU build is installed.

Write-Host "== Verify =="
python -m pytest -q
smartbin doctor
Write-Host "Done. Activate later with: .\.venv\Scripts\Activate.ps1"
