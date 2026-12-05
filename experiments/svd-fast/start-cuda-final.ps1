$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
if(Get-Process strata,strata-fast,svd-test -ErrorAction SilentlyContinue){throw 'GPU experiment still running'}
$cmd=@'
@echo off
set PYTHONUTF8=1
C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -u C:\Strata-Lab\Strata\experiments\svd-fast\cuda_final_driver.py > C:\Strata-Lab\svd-fast-results\cuda-final-driver.log 2>&1
echo %ERRORLEVEL% > C:\Strata-Lab\svd-fast-results\cuda-final-driver.exit
'@
Set-Content -Encoding ASCII C:/Strata-Lab/start-svd-cuda-final.cmd $cmd
$action=New-ScheduledTaskAction -Execute cmd.exe -Argument '/c C:\Strata-Lab\start-svd-cuda-final.cmd'
$principal=New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName Strata-svd-cuda-final -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName Strata-svd-cuda-final
