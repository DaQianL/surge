@echo off
rem SurgeMind OLD HYBRID launcher: 拟人弦 v2 hybrid (--humanlike, WITHOUT --humanlike-realtime).
rem fast facts recall + recent raw turns in prompt + slow+FiLM; no background realtime ticks.
rem Use this if the new realtime pure-string mode has issues or for comparison.
setlocal EnableExtensions
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "ELECTRON_RUN_AS_NODE="
cd /d "%~dp0"
set "VENV_PY=D:\SurgeMind\.venv\Scripts\python.exe"
set "VENV_PYW=D:\SurgeMind\.venv\Scripts\pythonw.exe"
if defined SURGECHAT_CONSOLE goto :console
if not exist "%VENV_PYW%" goto :console
"%VENV_PYW%" -X utf8 "%~dp0main.py" --humanlike %*
exit /b %ERRORLEVEL%
:console
if not exist "%VENV_PY%" (
  echo [SurgeMind] Python runtime not found: %VENV_PY%
  pause
  exit /b 1
)
"%VENV_PY%" -X utf8 "%~dp0main.py" --humanlike %*
exit /b %ERRORLEVEL%
