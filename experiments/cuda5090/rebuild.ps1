$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$cmd=@'
@echo off
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -u C:\Strata-Lab\Strata\experiments\cuda5090\build_target.py >> C:\Strata-Lab\build-cuda.log 2>&1
echo %ERRORLEVEL% > C:\Strata-Lab\build-cuda.exit
'@
Set-Content -Encoding ASCII C:\Strata-Lab\build-cuda.cmd $cmd
Start-ScheduledTask -TaskName 'Strata5090-build'
