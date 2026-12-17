@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "scripts\launch_desktop.py"
) else (
    ".venv\Scripts\python.exe" "scripts\launch_desktop.py"
)
