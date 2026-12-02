@echo off
cd /d "%~dp0"
python scripts\metrology.py
if errorlevel 1 pause
