@echo off
cd /d "%~dp0"
set "PY=%~dp0..\Desensitization_rate\venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=pythonw"
start "" "%PY%" "%~dp0annotate.py" %*
