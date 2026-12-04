$ProgressPreference='SilentlyContinue'
Get-Process cl,nvcc,cicc,link,cmake,ninja -ErrorAction SilentlyContinue | Select-Object Id,ProcessName,CPU,WorkingSet64 | ConvertTo-Json
Get-ScheduledTask -TaskName Strata5090-build | Select-Object State | ConvertTo-Json
Get-Item C:\Strata-Lab\build-cuda-svd\strata.exe,C:\Strata-Lab\build-cuda-baseline\strata.exe -ErrorAction SilentlyContinue | Select-Object FullName,Length | ConvertTo-Json
Get-Content C:\Strata-Lab\build-cuda.exit
