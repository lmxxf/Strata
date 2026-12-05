$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$cmd=@'
@echo off
set PYTHONUTF8=1
C:\Strata-Lab\Strata\.venv\Scripts\python.exe -u C:\Strata-Lab\Strata-svd\experiments\svd-fast\hip_final_driver.py > C:\Strata-Lab\svd-fast-results\hip-final-driver.log 2>&1
echo %ERRORLEVEL% > C:\Strata-Lab\svd-fast-results\hip-final-driver.exit
'@
Set-Content -Encoding ASCII C:/Strata-Lab/start-svd-hip-final.cmd $cmd
$action=New-ScheduledTaskAction -Execute cmd.exe -Argument '/c C:\Strata-Lab\start-svd-hip-final.cmd'
$principal=New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName Strata-svd-hip-final -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName Strata-svd-hip-final
