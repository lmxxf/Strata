$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$cmd=@'
@echo off
set PATH=C:\Strata-Lab\Strata-svd\.strata-1m\engine\rocm\bin;C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin;C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\lib;C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin;%PATH%
C:\Strata-Lab\build-svd-kernel\svd-test.exe balance
exit /b %ERRORLEVEL%
'@
Set-Content -Encoding ASCII C:\Strata-Lab\cuda-port-hip-gate.cmd $cmd
& C:\Strata-Lab\Strata-svd\experiments\svd-int8\guarded-job.ps1 -CommandFile C:\Strata-Lab\cuda-port-hip-gate.cmd -OutputPrefix C:\Strata-Lab\cuda-port-hip-gate
Get-Content C:\Strata-Lab\cuda-port-hip-gate.stdout.txt,C:\Strata-Lab\cuda-port-hip-gate.stderr.txt,C:\Strata-Lab\cuda-port-hip-gate.exit.txt
