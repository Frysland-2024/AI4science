@echo off
setlocal
set "ROOT=%~dp0..\.."
"%ROOT%\.venvs\xrd_test\Scripts\python.exe" -m streamlit run "%~dp0app.py" --server.address 127.0.0.1 --server.port 8501 --server.headless true
exit /b %ERRORLEVEL%
