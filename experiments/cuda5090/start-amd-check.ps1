$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$cmd=@'
@echo off
call C:\Strata-Lab\Strata-svd\experiments\svd-int8\build-kernel-test.cmd > C:\Strata-Lab\cuda-port-hip-build.log 2>&1
if errorlevel 1 exit /b 1
call C:\Strata-Lab\Strata-svd\experiments\svd-int8\build-windows.cmd >> C:\Strata-Lab\cuda-port-hip-build.log 2>&1
echo %ERRORLEVEL% > C:\Strata-Lab\cuda-port-hip-build.exit
'@
Set-Content -Encoding ASCII C:\Strata-Lab\cuda-port-hip-build.cmd $cmd
$action=New-ScheduledTaskAction -Execute 'cmd.exe' -Argument '/c C:\Strata-Lab\cuda-port-hip-build.cmd'
$principal=New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName 'Strata5090-HIP-parity-build' -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName 'Strata5090-HIP-parity-build'
