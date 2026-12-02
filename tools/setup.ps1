<#
.SYNOPSIS
  Sets up a clone of Ode to Joy for building the map: the R.U.S.E. 2.0 engine submodule, our engine patch, and a
  Python environment (.venv). Runs tools\setup.py with Python 3.12. Windows PowerShell 5.1 or PowerShell 7.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File tools\setup.ps1
  powershell -ExecutionPolicy Bypass -File tools\setup.ps1 -Check      # change nothing, only report
  powershell -ExecutionPolicy Bypass -File tools\setup.ps1 -NoVenv     # engine and patch only
#>
param(
    [switch]$Check,
    [switch]$NoVenv,
    [string]$Python      # a python.exe to use instead of the one found (3.12, 64-bit)
)

$root = Split-Path -Parent $PSScriptRoot

function Find-Python {
    if ($Python) { return ,@($Python) }
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        & py -3.12 -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) { return ,@('py', '-3.12') }
    }
    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python) {
        & python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 11) else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) { return ,@('python') }
    }
    return $null
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: git was not found. Install Git for Windows (https://git-scm.com) and run this again."
    exit 1
}
$cmd = Find-Python
if (-not $cmd) {
    Write-Host "ERROR: Python 3.12 was not found. Install it from https://www.python.org (64-bit, with the 'py' launcher) and run this again."
    exit 1
}

$argsList = @()
if ($cmd.Count -gt 1) { $argsList += $cmd[1..($cmd.Count - 1)] }
$argsList += (Join-Path $root 'tools\setup.py')
if ($Check) { $argsList += '--check' }
if ($NoVenv) { $argsList += '--no-venv' }

$env:PYTHONIOENCODING = 'utf-8'
& $cmd[0] @argsList
exit $LASTEXITCODE
