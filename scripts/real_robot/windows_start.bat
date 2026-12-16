@echo off
setlocal
cd /d "%~dp0\..\.."
if "%NOSD_JETSON_HOST%"=="" set NOSD_JETSON_HOST=192.168.124.36
if "%NOSD_JETSON_PORT%"=="" set NOSD_JETSON_PORT=8766
if "%NOSD_WINDOWS_CONFIG%"=="" set NOSD_WINDOWS_CONFIG=configs\real_robot\windows_host.example.yaml
if "%NOSD_WINDOWS_HOST%"=="" set NOSD_WINDOWS_HOST=127.0.0.1
if "%NOSD_WINDOWS_PORT%"=="" set NOSD_WINDOWS_PORT=8765
if exist ".venv\Scripts\python.exe" (
  set "NOSD_PY=.venv\Scripts\python.exe"
) else (
  set "NOSD_PY=python"
)
echo Starting unified Windows capture app (preview/recording only; no robot motion endpoints)...
echo Jetson target: %NOSD_JETSON_HOST%:%NOSD_JETSON_PORT%
"%NOSD_PY%" -m real_robot windows-app --config "%NOSD_WINDOWS_CONFIG%" --host "%NOSD_WINDOWS_HOST%" --port "%NOSD_WINDOWS_PORT%" --jetson-host "%NOSD_JETSON_HOST%" --jetson-port "%NOSD_JETSON_PORT%" %*
endlocal
