$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
New-Item -ItemType Directory -Force C:/Strata-Lab/svd-fast-results | Out-Null
if(-not(Test-Path C:/Strata-Lab/svd-fast-results/initial-svd.exe)){Copy-Item C:/Strata-Lab/build-svd/strata.exe C:/Strata-Lab/svd-fast-results/initial-svd.exe}
$cmd=@'
@echo off
call C:\Strata-Lab\Strata-svd\experiments\svd-int8\build-windows.cmd > C:\Strata-Lab\svd-fast-results\engine-build.log 2>&1
if errorlevel 1 exit /b 1
copy /y C:\Strata-Lab\build-svd\strata.exe C:\Strata-Lab\svd-fast-results\strata-fast.exe
exit /b %ERRORLEVEL%
'@
Set-Content -Encoding ASCII C:/Strata-Lab/svd-fast-engine.cmd $cmd
$action=New-ScheduledTaskAction -Execute cmd.exe -Argument '/c C:\Strata-Lab\svd-fast-engine.cmd'
$principal=New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName Strata-svd-fast-engine -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName Strata-svd-fast-engine
