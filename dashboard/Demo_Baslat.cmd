@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 demo.py
) else (
  python demo.py
)
if %errorlevel% neq 0 (
  echo.
  echo Dashboard demo failed to start. Make sure Python 3 is installed.
  pause
)
