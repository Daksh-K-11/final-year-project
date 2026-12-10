@echo off
REM Starts the AeroSense DL dashboard and opens it in the default browser.
cd /d "%~dp0"
start "" http://localhost:8000
venv\Scripts\python.exe -m src.server
