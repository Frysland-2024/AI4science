@echo off
powershell.exe -NoLogo -NoProfile -File "%~dp0start_windows.ps1" -Mode plan
set "RC=%ERRORLEVEL%"
echo Exit code: %RC%
pause
exit /b %RC%
