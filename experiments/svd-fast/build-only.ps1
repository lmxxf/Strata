$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$cmd=@'
@echo off
set PYTHONUTF8=1
C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -u C:\Strata-Lab\Strata\experiments\svd-fast\kernel_build.py --build-only > C:\Strata-Lab\svd-fast-results\kernel-build-only.log 2>&1
echo %ERRORLEVEL% > C:\Strata-Lab\svd-fast-results\kernel-build-only.exit
'@
Set-Content -Encoding ASCII C:/Strata-Lab/svd-fast-build-only.cmd $cmd
$action=New-ScheduledTaskAction -Execute cmd.exe -Argument '/c C:\Strata-Lab\svd-fast-build-only.cmd'
$principal=New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName Strata-svd-fast-build-only -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName Strata-svd-fast-build-only
