@echo off
setlocal
rem Do NOT run "chcp 65001" here: in cmd.exe it can consume redirected stdin, which
rem breaks piped/automated input to the CLI. Python's -X utf8 + console Unicode I/O
rem handles Chinese display without changing the console code page.
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "ELECTRON_RUN_AS_NODE="
cd /d "%~dp0"
set "PY=D:\SurgeMind\.venv\Scripts\python.exe"
if not exist "%PY%" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo [SurgeChat] Python not found. Edit start_surge_chat.bat and set PY to your Python executable.
    pause
    exit /b 1
  )
  set "PY=python"
)
"%PY%" -X utf8 -m surge_chat --conversation main %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo [SurgeChat] exited with code %RC%.
  pause
)
exit /b %RC%
