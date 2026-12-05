$Names='svd-256k-yarn svd-512k-yarn svd-1m-yarn';$Tag='fast-v1'
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
if(Test-Path "C:/Strata-Lab/svd-fast-results/$Tag.stdout.txt"){
 $stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
 Copy-Item "C:/Strata-Lab/svd-fast-results/$Tag.stdout.txt" "C:/Strata-Lab/svd-fast-results/$Tag-$stamp.stdout.txt"
}
$cmd=@"
@echo off
set PYTHONUTF8=1
set PATH=C:\Strata-Lab\build-svd\rocm\bin;C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin;%PATH%
C:\Strata-Lab\Strata\.venv\Scripts\python.exe -u C:\Strata-Lab\Strata-svd\experiments\svd-fast\run_trial.py --tag $Tag --names $Names
exit /b %ERRORLEVEL%
"@
Set-Content -Encoding ASCII C:/Strata-Lab/svd-fast-trial.cmd $cmd
$guard="& C:/Strata-Lab/Strata-svd/experiments/svd-int8/guarded-job.ps1 -CommandFile C:/Strata-Lab/svd-fast-trial.cmd -OutputPrefix C:/Strata-Lab/svd-fast-results/$Tag"
$encoded=[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($guard))
$action=New-ScheduledTaskAction -Execute powershell.exe -Argument "-NoProfile -ExecutionPolicy Bypass -EncodedCommand $encoded"
$principal=New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName Strata-svd-fast-trial -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName Strata-svd-fast-trial
