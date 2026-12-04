$ErrorActionPreference='Stop'
$task=Get-ScheduledTask -TaskName 'Strata5090-campaign'
if($task.State -eq 'Running'){throw 'Main campaign still running'}
$root='C:/Strata-Lab/cuda-results'
if(-not(Test-Path "$root/complete.json")){throw 'Main campaign did not complete'}
foreach($name in @('campaign.stdout.txt','campaign.stderr.txt','campaign.exit.txt','complete.json')){
 Copy-Item "$root/$name" "$root/main-$name" -Force
}
Remove-Item "$root/complete.json"
Start-ScheduledTask -TaskName 'Strata5090-campaign'
