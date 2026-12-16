@echo off
setlocal
cd /d "%~dp0\..\.."
if exist ".venv\Scripts\python.exe" (
  set "NOSD_PY=.venv\Scripts\python.exe"
) else (
  set "NOSD_PY=python"
)
"%NOSD_PY%" scripts\real_robot\system_ctl.py status %*
endlocal
