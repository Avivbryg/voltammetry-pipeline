@echo off
rem CV Explorer in the program's own environment (.venv); setup_env.bat creates it.
rem Files or folders dropped on this file are loaded at start.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" call setup_env.bat
start "" ".venv\Scripts\pythonw.exe" "explorer\cv_metrics_explorer.py" %*
