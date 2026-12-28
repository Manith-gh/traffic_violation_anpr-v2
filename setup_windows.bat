@echo off
REM One-time setup: creates a virtual environment and installs dependencies.
py -3.11 -m venv .venv
if errorlevel 1 (
  echo Python 3.11 was not found. Install it from python.org and try again.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup finished. Start the app with run_app.bat
pause
