@echo off
rem SurgeMind OLD STRING-CORE launcher: experimental --string mode (fast 6 + slow 6 + behavior soft-prefix; no raw history in prompt).
rem Kept for comparison / old experiments; 拟人弦·实时 is the default via start_surgemind.bat.
setlocal EnableExtensions
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "ELECTRON_RUN_AS_NODE="
cd /d "%~dp0"
set "VENV_PY=D:\SurgeMind\.venv\Scripts\python.exe"
set "VENV_PYW=D:\SurgeMind\.venv\Scripts\pythonw.exe"
if defined SURGECHAT_CONSOLE goto :console
if not exist "%VENV_PYW%" goto :console
"%VENV_PYW%" -X utf8 "%~dp0main.py" --string %*
exit /b %ERRORLEVEL%
:console
if not exist "%VENV_PY%" (
  echo [SurgeMind] Python runtime not found: %VENV_PY%
  pause
  exit /b 1
)
"%VENV_PY%" -X utf8 "%~dp0main.py" --string %*
exit /b %ERRORLEVEL%
