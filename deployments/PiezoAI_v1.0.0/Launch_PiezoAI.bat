@echo off
setlocal
set "ROOT=%~dp0..\.."
set "VENV_PY=%ROOT%\.venvs\xrd_test\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [PiezoAI] Missing virtual environment: "%VENV_PY%"
    echo [PiezoAI] Create a Python 3.11 venv and install "%~dp0requirements.txt" before launching.
    pause
    exit /b 1
)
set "HEADLESS=false"
if /I "%PIEZOAI_HEADLESS%"=="1" set "HEADLESS=true"
echo [PiezoAI] Starting local server at http://127.0.0.1:8501 ...
"%VENV_PY%" -m streamlit run "%~dp0app.py" --server.address 127.0.0.1 --server.port 8501 --server.headless %HEADLESS%
if errorlevel 1 (
    echo [PiezoAI] Server exited with error code %ERRORLEVEL%.
    pause
    exit /b %ERRORLEVEL%
)
exit /b 0
