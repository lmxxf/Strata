$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$names=@('Strata-svd-fast-kernel','Strata-svd-fast-hip-kernel','Strata-svd-fast-engine','Strata-svd-fast-build-only','Strata-svd-fast-trial','Strata-svd-fast-matrix-gates','Strata-svd-fast-policy','Strata-svd-variants','Strata-svd-hip-final','Strata-svd-cuda-final','Strata-svd-service-check')
foreach($name in $names){
 $task=Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction SilentlyContinue
 if($task){
  if($task.State -eq 'Running'){throw "Task still running: $name"}
  Unregister-ScheduledTask -InputObject $task -Confirm:$false
  Write-Output "Removed completed task $name"
 }
}
$active=@(Get-Process strata,strata-fast,strata-final-cuda,strata-final-hip,svd-test,svd-capture,svd-batched-solver -ErrorAction SilentlyContinue)
$active | Select-Object Id,ProcessName
Write-Output ('Remaining model/gate processes: '+$active.Count)
if($active.Count){exit 1}
exit 0
