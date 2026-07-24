@echo off
cd /d "%~dp0"

powershell -NoProfile -WindowStyle Hidden -Command "Start-Process -FilePath '%~dp0.venv\Scripts\python.exe' -ArgumentList '-m','api' -WorkingDirectory '%~dp0' -WindowStyle Hidden"

timeout /t 8 /nobreak >nul

start "" "%~dp0.venv\Scripts\pythonw.exe" -m desktop

exit