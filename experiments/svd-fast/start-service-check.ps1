$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$cmd=@'
@echo off
set PYTHONUTF8=1
C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -u C:\Strata-Lab\Strata\experiments\svd-fast\service_check.py > C:\Strata-Lab\svd-fast-results\service-check.log 2>&1
echo %ERRORLEVEL% > C:\Strata-Lab\svd-fast-results\service-check.exit
'@
Set-Content -Encoding ASCII C:/Strata-Lab/svd-service-check.cmd $cmd
$action=New-ScheduledTaskAction -Execute cmd.exe -Argument '/c C:\Strata-Lab\svd-service-check.cmd'
$principal=New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName Strata-svd-service-check -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName Strata-svd-service-check
