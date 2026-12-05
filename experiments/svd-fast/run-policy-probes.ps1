$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
if(Get-Process strata-fast,strata,svd-test -ErrorAction SilentlyContinue){throw 'GPU job already running'}
$cmd=@'
@echo off
set PYTHONUTF8=1
set PATH=C:\Strata-Lab\cuda\bin\x64;C:\Strata-Lab\cuda\bin;%PATH%
C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -u C:\Strata-Lab\Strata\experiments\svd-fast\policy_probes.py
exit /b %ERRORLEVEL%
'@
Set-Content -Encoding ASCII C:/Strata-Lab/svd-fast-policy.cmd $cmd
$guard='& C:/Strata-Lab/Strata/experiments/svd-int8/guarded-job.ps1 -CommandFile C:/Strata-Lab/svd-fast-policy.cmd -OutputPrefix C:/Strata-Lab/svd-fast-results/policy-probes'
$encoded=[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($guard))
$action=New-ScheduledTaskAction -Execute powershell.exe -Argument "-NoProfile -ExecutionPolicy Bypass -EncodedCommand $encoded"
$principal=New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName Strata-svd-fast-policy -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName Strata-svd-fast-policy
