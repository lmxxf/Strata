$ErrorActionPreference='Continue'
nvidia-smi
Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -ErrorAction SilentlyContinue | Select-Object FullName
& 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe' -all -products '*' -property installationPath
Get-ChildItem C:\AI,D:\work -Directory -ErrorAction SilentlyContinue | Select-Object FullName
where.exe python
where.exe cmake
where.exe ninja
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
Get-CimInstance Win32_Process | Where-Object {$_.Name -match 'strata|python|llama'} | Select-Object ProcessId,Name,CommandLine
