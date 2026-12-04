$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$cmd=@'
@echo off
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -u C:\Strata-Lab\Strata\experiments\cuda5090\campaign_driver.py >> C:\Strata-Lab\cuda-driver.log 2>&1
echo %ERRORLEVEL% > C:\Strata-Lab\cuda-driver.exit
'@
Set-Content -Encoding ASCII C:\Strata-Lab\cuda-driver.cmd $cmd
$action=New-ScheduledTaskAction -Execute 'cmd.exe' -Argument '/c C:\Strata-Lab\cuda-driver.cmd'
$principal=New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName 'Strata5090-campaign' -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName 'Strata5090-campaign'
