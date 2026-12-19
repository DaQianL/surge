@echo off
rem SurgeMind desktop launcher (Windows) - DEFAULT = 拟人弦·实时（纯弦上下文：--humanlike --humanlike-realtime）.
rem   - adds --humanlike --humanlike-realtime by default; --string or --classic in the arguments disables that auto-add
rem   - old hybrid (--humanlike without realtime): start_surgemind_hybrid.bat
rem   - sets PYTHONUTF8=1, clears ELECTRON_RUN_AS_NODE, cd's to this app dir
rem   - uses the workspace .venv Python (never a system Python)
rem   - passes all arguments through (e.g. --mock, --auto-test, --auto-turns 3, --conversation gui_main)
rem Old modes: start_surgemind_hybrid.bat (hybrid) / start_surgemind_classic.bat (history+field) / start_surgemind_string.bat (old --string).
rem Set SURGECHAT_CONSOLE=1 to run with python.exe in the current console instead of pythonw.
setlocal EnableExtensions
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "ELECTRON_RUN_AS_NODE="
cd /d "%~dp0"
set "VENV_PY=D:\SurgeMind\.venv\Scripts\python.exe"
set "VENV_PYW=D:\SurgeMind\.venv\Scripts\pythonw.exe"
set "HL_ARGS=--humanlike --humanlike-realtime"
echo %* | findstr /i /c:"--string" >nul && set "HL_ARGS="
echo %* | findstr /i /c:"--classic" >nul && set "HL_ARGS="
if defined SURGECHAT_CONSOLE goto :console
if not exist "%VENV_PYW%" goto :console
"%VENV_PYW%" -X utf8 "%~dp0main.py" %HL_ARGS% %*
exit /b %ERRORLEVEL%
:console
if not exist "%VENV_PY%" (
  echo [SurgeMind] Python runtime not found: %VENV_PY%
  echo Please check D:\SurgeMind\.venv or edit VENV_PY in start_surgemind.bat.
  pause
  exit /b 1
)
"%VENV_PY%" -X utf8 "%~dp0main.py" %HL_ARGS% %*
exit /b %ERRORLEVEL%
