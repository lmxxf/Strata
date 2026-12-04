$ProgressPreference='SilentlyContinue'
Get-CimInstance Win32_Process | Where-Object {$_.Name -eq 'mspdbsrv.exe' -and $_.ExecutablePath -like 'C:\Strata-Lab\msvc\*'} | ForEach-Object {Stop-Process -Id $_.ProcessId -Force}
if(Test-Path C:\Strata-Lab\msvc\14.44.35207){robocopy C:\Strata-Lab\msvc\14.44.35207 C:\Strata-Lab\msvc\VC\Tools\MSVC\14.44.35207 /E /R:0 /W:0 /NFL /NDL /NJH /NJS}
Get-Item C:\Strata-Lab\msvc\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\cl.exe,C:\Strata-Lab\msvc\VC\Auxiliary\Build\vcvarsall.bat | Select-Object FullName,Length
Get-Content C:\Strata-Lab\build-cuda.log -Tail 10
Get-Content C:\Strata-Lab\transfer-lan.log -Tail 4
