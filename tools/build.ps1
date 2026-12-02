<#
.SYNOPSIS
  Builds Ode to Joy: downloads the open data (once), generates the mod (mod\OdeToJoy) and, with -Instance, builds a
  playable modded copy of R.U.S.E. there. Run tools\setup.ps1 first. Windows PowerShell 5.1 or PowerShell 7.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Instance D:\Games\RUSE-OdeToJoy
  powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Check          # the full engine build, writing nothing
  powershell -ExecutionPolicy Bypass -File tools\build.ps1                 # only mod\OdeToJoy
  powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Instance E:\Games\OdeToJoy -Game E:\SteamLibrary\steamapps\common\R.U.S.E

.NOTES
  Exit codes: 0 done; 1 data download incomplete or setup missing; 2 the engine build found errors (nothing written);
  3 the movement check (-MovementCheck) found a problem. The game folder is only read, never written.
#>
param(
    [string]$Instance,       # build a playable copy of the game in this folder (never the Steam install)
    [string]$Game,           # the R.U.S.E. folder, when Steam can't tell (or set $env:RUSE_GAME_DIR)
    [switch]$Check,          # run the engine build too, writing nothing (ignored with -Instance)
    [switch]$MovementCheck,  # work the movement out offline too (a few minutes)
    [switch]$Fresh,          # make the groundwork (relief, land cover, towns, hex plan) again
    [switch]$SkipFetch       # don't download or check data\raw
)

$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    Write-Host "ERROR: no .venv. Run tools\setup.ps1 first."
    exit 1
}
if (-not (Test-Path (Join-Path $root 'RUSE-2.0-Project\src\rusemod'))) {
    Write-Host "ERROR: the engine (RUSE-2.0-Project) is not checked out. Run tools\setup.ps1 first."
    exit 1
}
$env:PYTHONIOENCODING = 'utf-8'
$started = Get-Date

Push-Location (Join-Path $root 'generator')
try {
    if (-not $SkipFetch) {
        Write-Host "== data: downloading what is missing into data\raw, then checking it"
        & $py fetch_data.py
        if ($LASTEXITCODE -eq 1) { Write-Host "ERROR: the data is incomplete; run this again."; exit 1 }
        if ($LASTEXITCODE -eq 2) { Write-Host "WARNING: the data differs from the release's; the map will too." }
    }
    $buildArgs = @('build_v2.py')
    if ($Instance) { $buildArgs += @('--instance', $Instance) }
    elseif ($Check) { $buildArgs += '--check' }
    if ($Game) { $buildArgs += @('--game', $Game) }
    if ($MovementCheck) { $buildArgs += '--movement-check' }
    if ($Fresh) { $buildArgs += '--fresh' }
    Write-Host "== map: python $($buildArgs -join ' ')"
    & $py @buildArgs
    $code = $LASTEXITCODE
}
finally {
    Pop-Location
}
$minutes = ((Get-Date) - $started).TotalMinutes
Write-Host ("== done in {0:N1} min (exit {1})" -f $minutes, $code)
if ($code -eq 0 -and $Instance) {
    Write-Host "Start the game from $Instance\RUSE.exe with Steam running (tools\start-game.bat `"$Instance`")."
    Write-Host "Players who want to play together need the same join code (printed above, 'join code: RUSE1:...')."
}
exit $code
