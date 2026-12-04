$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$principal=New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
foreach($name in @('lan','cuda')){
 $cmd="@echo off`r`nC:\Strata-Lab\Python\python.exe -u C:\Strata-Lab\fetch_$name.py > C:\Strata-Lab\transfer-$name.log 2>&1`r`necho %ERRORLEVEL% > C:\Strata-Lab\transfer-$name.exit`r`n"
 Set-Content -Encoding ASCII -Path "C:\Strata-Lab\transfer-$name.cmd" -Value $cmd
 $action=New-ScheduledTaskAction -Execute 'cmd.exe' -Argument "/c C:\Strata-Lab\transfer-$name.cmd"
 Register-ScheduledTask -TaskName "Strata5090-transfer-$name" -Action $action -Principal $principal -Force | Out-Null
 Start-ScheduledTask -TaskName "Strata5090-transfer-$name"
}
