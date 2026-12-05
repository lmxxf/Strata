$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
if((Get-ScheduledTask -TaskName Strata-svd-fast-engine).State -eq 'Running'){throw 'Engine build still running'}
if((Get-ScheduledTask -TaskName Strata-svd-fast-build-only).State -eq 'Running'){throw 'Kernel build still running'}
if(Get-Process strata-fast,svd-test -ErrorAction SilentlyContinue){throw 'GPU experiment already active'}
$cmd=@'
@echo off
set PYTHONUTF8=1
C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -u C:\Strata-Lab\Strata\experiments\svd-fast\gate_runner.py --quick > C:\Strata-Lab\svd-fast-results\quick-gates.log 2>&1
echo %ERRORLEVEL% > C:\Strata-Lab\svd-fast-results\quick-gates.exit
'@
Set-Content -Encoding ASCII C:/Strata-Lab/svd-fast-matrix-gates.cmd $cmd
$action=New-ScheduledTaskAction -Execute cmd.exe -Argument '/c C:\Strata-Lab\svd-fast-matrix-gates.cmd'
$principal=New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName Strata-svd-fast-matrix-gates -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName Strata-svd-fast-matrix-gates
