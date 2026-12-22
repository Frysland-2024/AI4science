@echo off
setlocal
set "ROOT=%~dp0..\.."
set "PYTHONUTF8=1"
start "" "%ROOT%\.venvs\xrd_test\Scripts\pythonw.exe" "%~dp0piezoai_gui.py" %*
exit /b 0
