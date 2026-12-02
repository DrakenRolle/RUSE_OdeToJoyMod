@echo off
rem Starts R.U.S.E. from a modded copy built by tools\build.ps1 or tools\make_instance.py.
rem   tools\start-game.bat "D:\Games\RUSE-OdeToJoy"
rem (or set ODE_INSTANCE to the folder and run it without an argument). Steam must be running and signed in.
setlocal
set "INSTANCE=%~1"
if "%INSTANCE%"=="" set "INSTANCE=%ODE_INSTANCE%"
if "%INSTANCE%"=="" (
    echo Usage: %~nx0 "folder of the modded copy"   ^(or set ODE_INSTANCE^)
    exit /b 1
)
if not exist "%INSTANCE%\RUSE.exe" (
    echo No RUSE.exe in "%INSTANCE%": build the copy first ^(tools\build.ps1 -Instance "%INSTANCE%"^).
    exit /b 1
)
tasklist /FI "IMAGENAME eq steam.exe" /NH | find /I "steam.exe" >nul || (
    echo Steam is not running: starting it. Sign in, then press a key here to go on.
    start "" "steam://open/main"
    pause
)
cd /d "%INSTANCE%"
start "" "RUSE.exe"
