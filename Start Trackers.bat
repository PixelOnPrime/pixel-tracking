@echo off
title Pixel Tracking
cd /d "%~dp0"
if not exist "%~dp0utk_bridge.py" goto :zipped
call "%~dp0setup.bat"
if errorlevel 1 goto :fail
start "" ".venv\Scripts\pythonw.exe" "%~dp0utk_bridge.py" app
exit /b 0
:zipped
echo.
echo  This only works after unpacking.
echo  Right-click the ZIP file, choose "Extract All", and start it from the new folder.
echo.
:fail
pause
exit /b 1
