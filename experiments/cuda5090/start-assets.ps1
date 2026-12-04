$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
New-NetFirewallRule -DisplayName 'Strata5090-LAN-assets' -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8893 -RemoteAddress 192.168.31.50,192.168.31.198 -ErrorAction SilentlyContinue | Out-Null
$action=New-ScheduledTaskAction -Execute 'C:\Strata-Lab\Python\python.exe' -Argument '-u C:\Strata-Lab\cuda5090-asset-server.py'
$principal=New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName 'Strata5090-LAN-assets' -Action $action -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName 'Strata5090-LAN-assets'
