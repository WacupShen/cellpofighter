@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run setup.ps1 using Python 3.11. See README_CN.txt.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" learning_curve.py doctor
if errorlevel 1 goto fail
".venv\Scripts\python.exe" learning_curve.py verify-data
if errorlevel 1 goto fail
".venv\Scripts\python.exe" learning_curve.py smoke --batch 4 --accum 4
if errorlevel 1 goto fail
".venv\Scripts\python.exe" learning_curve.py first-pass --batch 4 --accum 4
if errorlevel 1 goto fail
echo First pass complete (including cross-dataset PSC test). See outputs\report.
pause
exit /b 0
:fail
echo Stopped on an error. Preserve the console text. Completed runs and checkpoints are kept.
pause
exit /b 1
