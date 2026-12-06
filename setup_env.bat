@echo off
rem Creates the program's own Python environment in .venv (next to this file)
rem and installs the packages in requirements.txt there. The Python
rem installed on the computer is not changed. Run again to update.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating .venv ...
    py -3 -m venv .venv || python -m venv .venv || goto :fail
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
echo.
echo Done. Start the programs with "CV Analyzer.bat" and "CV Explorer.bat".
pause
exit /b 0
:fail
echo.
echo Setup failed: see the messages above.
pause
exit /b 1
