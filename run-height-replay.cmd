@echo off
setlocal
set "PYTHONUTF8=1"
set "REPLAY_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%REPLAY_PYTHON%" (
    echo Project Python is missing. Run these commands from the project folder:
    echo   py -3.13 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    if "%~1"=="" pause
    exit /b 1
)
if "%~1"=="/?" (
    "%REPLAY_PYTHON%" "%~dp0run-height-replay.py" --help
    exit /b 0
)
"%REPLAY_PYTHON%" "%~dp0run-height-replay.py" %*
set "REPLAY_STATUS=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %REPLAY_STATUS%
