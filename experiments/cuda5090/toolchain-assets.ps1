$ProgressPreference='SilentlyContinue'
foreach($p in @('D:\DLSSNR-Lab\build-tools','C:\Program Files (x86)\Windows Kits','C:\Strata-Lab\Strata\.venv\Scripts','C:\Strata-Lab\Python')){Write-Output "ASSET $p";Get-ChildItem $p -ErrorAction SilentlyContinue | Select-Object -First 12 -ExpandProperty Name}
