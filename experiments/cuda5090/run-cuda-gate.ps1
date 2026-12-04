$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
New-Item -ItemType Directory -Force C:\Strata-Lab\cuda-results | Out-Null
$cmd=@'
@echo off
set PATH=C:\Strata-Lab\cuda\bin\x64;C:\Strata-Lab\cuda\bin;%PATH%
C:\Strata-Lab\build-cuda-kernel\svd-test.exe balance
exit /b %ERRORLEVEL%
'@
Set-Content -Encoding ASCII C:\Strata-Lab\cuda-kernel-gate.cmd $cmd
& C:\Strata-Lab\Strata\experiments\svd-int8\guarded-job.ps1 -CommandFile C:\Strata-Lab\cuda-kernel-gate.cmd -OutputPrefix C:\Strata-Lab\cuda-results\kernel-gate
Get-Content C:\Strata-Lab\cuda-results\kernel-gate.stdout.txt,C:\Strata-Lab\cuda-results\kernel-gate.stderr.txt,C:\Strata-Lab\cuda-results\kernel-gate.exit.txt
