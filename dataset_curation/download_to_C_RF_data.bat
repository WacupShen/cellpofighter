@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

set "ROOT=C:\RF_data"
set "TIER=core"
if not "%~1"=="" set "TIER=%~1"
if not "%~2"=="" set "ROOT=%~2"

echo ====================================================================
echo  cellpofighter Multimodal Dataset Downloader (Windows)
echo  Target Root : %ROOT%
echo  Tier        : %TIER%   (options: base ^| p0 ^| p1 ^| core ^| all)
echo ====================================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3 not found in PATH. Please install Python 3.10+ or activate your conda env.
    pause
    exit /b 1
)

python "%~dp0download_datasets.py" --root "%ROOT%" --tier "%TIER%"
set "RC=%ERRORLEVEL%"

echo.
echo Finished with exit code %RC%.
echo Check "%ROOT%\MANUAL_DOWNLOADS.md" for any login/terms-gated datasets.
echo To run 3-point health check next:
echo   python "%~dp0inspect_datasets.py" --root "%ROOT%"
echo.
pause
exit /b %RC%
