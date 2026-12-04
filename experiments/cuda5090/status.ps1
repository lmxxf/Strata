$ProgressPreference='SilentlyContinue'
Get-CimInstance Win32_Process | Where-Object {$_.Name -in @('python.exe','cl.exe','nvcc.exe','cmake.exe','ninja.exe')} | Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Depth 2
foreach($file in @('transfer-lan.log','transfer-cuda.log','install-cuda-python.log','build-cuda.log')){Write-Output $file;Get-Content "C:\Strata-Lab\$file" -Tail 5 -ErrorAction SilentlyContinue}
Get-ChildItem C:\Strata-Lab\Strata-data\models\Q2_0 -ErrorAction SilentlyContinue | Select-Object Name,Length | ConvertTo-Json
Get-ChildItem C:\Strata-Lab\Strata\.venv-1m\Lib\site-packages -ErrorAction SilentlyContinue | Select-Object -First 10 -ExpandProperty Name
