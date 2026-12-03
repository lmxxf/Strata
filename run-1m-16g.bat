@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run-1m-16g.ps1" %*
exit /b %ERRORLEVEL%
