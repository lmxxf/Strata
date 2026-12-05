$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
New-Item -ItemType Directory -Force C:/Strata-Lab/svd-fast-results | Out-Null
$cmd=@'
@echo off
set PYTHONUTF8=1
C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -u C:\Strata-Lab\Strata\experiments\svd-fast\build_engine.py > C:\Strata-Lab\svd-fast-results\engine-build.log 2>&1
echo %ERRORLEVEL% > C:\Strata-Lab\svd-fast-results\engine-build.exit
'@
Set-Content -Encoding ASCII C:/Strata-Lab/svd-fast-engine.cmd $cmd
$action=New-ScheduledTaskAction -Execute cmd.exe -Argument '/c C:\Strata-Lab\svd-fast-engine.cmd'
$principal=New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName Strata-svd-fast-engine -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName Strata-svd-fast-engine
