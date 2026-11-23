@echo off
cd /d "%~dp0"
set "PY=%~dp0..\Desensitization_rate\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0annotate.py" %*
