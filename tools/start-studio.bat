@echo off
rem Opens RUSE Studio (the R.U.S.E. 2.0 Project's map editor) from this repository's patched engine, to look at the
rem generated map: Maps tab, top menu "Open a mod folder...", pick mod\OdeToJoy. An installed Studio release lacks
rem our engine patch (patches\ruse20-engine-all.patch) and cannot open this map. Run tools\setup.ps1 first; the
rem Studio window also needs pywebview, once: .venv\Scripts\python -m pip install pywebview
set "PYTHONPATH=%~dp0..\RUSE-2.0-Project\src"
"%~dp0..\.venv\Scripts\python.exe" -m ruse_studio
