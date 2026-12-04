$ErrorActionPreference='Continue'
Get-PSDrive -PSProvider FileSystem | Select-Object Name,Root,Used,Free | Format-Table
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
nvidia-smi
Get-Command nvcc,cmake,ninja,python,git -ErrorAction SilentlyContinue | Select-Object Name,Source
Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -ErrorAction SilentlyContinue | Select-Object FullName
& 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe' -all -products '*' -property installationPath
Get-ChildItem C:\,D:\ -Directory -ErrorAction SilentlyContinue | Select-Object FullName
foreach($root in @('C:\Strata-Lab','D:\Strata-Lab','C:\AI')) { if(Test-Path $root) { Get-ChildItem $root -Depth 4 -File -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'Flash-Next|native_experts|strata.exe' } | Select-Object FullName,Length } }
Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'strata|python|llama' } | Select-Object ProcessId,Name,CommandLine
