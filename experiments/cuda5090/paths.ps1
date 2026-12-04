$ErrorActionPreference='Continue'; $ProgressPreference='SilentlyContinue'
foreach($p in @('D:\DLSSNR-Lab','D:\TOOLS','C:\AI\qkv-compression','C:\Program Files','D:\Program Files')){Write-Output "DIRECTORY $p";Get-ChildItem $p -Directory -ErrorAction SilentlyContinue | ForEach-Object {$_.FullName}}
foreach($p in @('D:\DLSSNR-Lab\build-tools','D:\DLSSNR-Lab\cuda','D:\TOOLS\cuda','C:\AI\qkv-compression\.venv\Scripts')){Write-Output "FILES $p";Get-ChildItem $p -ErrorAction SilentlyContinue | Select-Object -First 15 -ExpandProperty Name}
Get-CimInstance Win32_Processor | ConvertTo-Json -Compress -Depth 1
