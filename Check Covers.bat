@echo off
title Cover check
cd /d "%~dp0"
if not exist ".venv\installed.flag" (
  echo Start "Start Trackers.bat" first, it sets everything up.
  pause
  exit /b 1
)
if not exist "vision\cv2" (
  echo Installing the camera part, one time only...
  ".venv\Scripts\python.exe" -m pip install --no-deps --only-binary :all: --target vision opencv-python-headless==5.1.0.95
)
if not exist "vision\cv2" (
  echo The camera part could not be installed. Check your internet and try again.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -u marker_check.py
timeout /t 15 >nul
