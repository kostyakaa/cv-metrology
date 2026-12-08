@echo off
setlocal
set "PYTHONUTF8=1"
set "REPLAY_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%REPLAY_PYTHON%" (
    echo Project Python is missing. Set up .venv using the project's requirements.txt.
    if "%~1"=="" pause
    exit /b 1
)
"%REPLAY_PYTHON%" "%~dp0run-height-replay.py" %*
set "REPLAY_STATUS=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %REPLAY_STATUS%
