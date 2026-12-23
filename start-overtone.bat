@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start-overtone.ps1" %*
set "OVT_EXIT=%ERRORLEVEL%"
if not "%OVT_EXIT%"=="0" (
  echo.
  echo Overtone exited with code %OVT_EXIT%.
  pause
)
exit /b %OVT_EXIT%
