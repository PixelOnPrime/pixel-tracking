@echo off
rem Sets everything up inside this folder (only the first time, needs internet).
cd /d "%~dp0"
if exist ".venv\installed.flag" exit /b 0
echo.
echo  Setting up Pixel Tracking. This happens only once and takes a few minutes.
echo  Everything stays in this folder.
echo.
if exist ".venv\Scripts\python.exe" goto :parts

rem Python 3.11 to 3.15 (what the parts below exist for)
set "FITS=import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 15))"
set "PY="
for %%v in (3.13 3.14 3.12 3.11 3.15) do if not defined PY py -%%v -c "%FITS%" >nul 2>nul && set "PY=py -%%v"
if not defined PY python -c "%FITS%" >nul 2>nul && set "PY=python"
if not defined PY if exist "%LocalAppData%\Programs\Python\Python313\python.exe" set PY="%LocalAppData%\Programs\Python\Python313\python.exe"
if defined PY goto :make

echo  This app needs Python, which is free, and it isn't on this PC yet.
where winget >nul 2>nul
if errorlevel 1 goto :by_hand
choice /c YN /m "  Install Python 3.13 now"
if errorlevel 2 goto :by_hand
winget install --id Python.Python.3.13 --exact --source winget --scope user
if exist "%LocalAppData%\Programs\Python\Python313\python.exe" set PY="%LocalAppData%\Programs\Python\Python313\python.exe"
if defined PY goto :make

:by_hand
echo.
echo  [!] Install Python 3.13 from https://www.python.org/downloads/ and start this again.
exit /b 1

:make
%PY% -m venv .venv
if not exist ".venv\Scripts\python.exe" goto :failed

:parts
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-deps --only-binary :all: --target vision opencv-python-headless==5.1.0.95
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" get_protocol.py
if errorlevel 1 goto :failed
echo ok> ".venv\installed.flag"
echo.
echo  Done. Pixel Tracking starts now.
exit /b 0

:failed
echo.
echo  [!] Setting up didn't work. Check your internet connection and start this again.
echo      Still stuck? Send me what it says above: pixel_onprime on Discord.
exit /b 1
