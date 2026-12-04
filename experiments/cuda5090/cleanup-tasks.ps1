$ErrorActionPreference='Stop'
$names=@('Strata5090-campaign','Strata5090-build','Strata5090-transfer-lan','Strata5090-transfer-cuda','Strata5090-HIP-parity-build')
foreach($name in $names){
 $t=Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
 if($t){
  if($t.State -eq 'Running'){throw "Refusing cleanup of running task $name"}
  Unregister-ScheduledTask -TaskName $name -Confirm:$false
  Write-Output "Removed completed task $name"
 }
}
$active=@(Get-Process strata,strata-device,svd-test -ErrorAction SilentlyContinue)
$active | Select-Object Id,ProcessName
Write-Output ('Remaining engine/gate processes: '+$active.Count)
exit 0
