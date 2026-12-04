$ProgressPreference='SilentlyContinue'
Stop-ScheduledTask -TaskName 'Strata5090-LAN-assets' -ErrorAction SilentlyContinue
Unregister-ScheduledTask -TaskName 'Strata5090-LAN-assets' -Confirm:$false -ErrorAction SilentlyContinue
Remove-NetFirewallRule -DisplayName 'Strata5090-LAN-assets' -ErrorAction SilentlyContinue
Remove-Item C:\Strata-Lab\Strata-data\python-bootstrap.tar -ErrorAction SilentlyContinue
