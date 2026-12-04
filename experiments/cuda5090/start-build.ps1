$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$cmd=@'
@echo off
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
C:\Strata-Lab\Python\python.exe -m venv C:\Strata-Lab\Strata\.venv-1m
if errorlevel 1 exit /b 1
C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -m pip install -r C:\Strata-Lab\Strata\terminal\requirements.txt cmake ninja > C:\Strata-Lab\install-cuda-python.log 2>&1
if errorlevel 1 exit /b 1
C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -u C:\Strata-Lab\Strata\experiments\cuda5090\build_target.py > C:\Strata-Lab\build-cuda.log 2>&1
echo %ERRORLEVEL% > C:\Strata-Lab\build-cuda.exit
'@
Copy-Item C:\Strata-Lab\build_target.tmp.py C:\Strata-Lab\Strata\experiments\cuda5090\build_target.py -Force
Set-Content -Encoding ASCII C:\Strata-Lab\build-cuda.cmd $cmd
$action=New-ScheduledTaskAction -Execute 'cmd.exe' -Argument '/c C:\Strata-Lab\build-cuda.cmd'
$principal=New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName 'Strata5090-build' -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName 'Strata5090-build'
