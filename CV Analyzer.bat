@echo off
rem CV Analyzer in the program's own environment (.venv); setup_env.bat creates it.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" call setup_env.bat
start "" ".venv\Scripts\pythonw.exe" "analyzer\cv_analyzer.py"
