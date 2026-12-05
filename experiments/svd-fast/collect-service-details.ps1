$ErrorActionPreference='Stop'
$dest='C:/Strata-Lab/svd-fast-results/service-details'
New-Item -ItemType Directory -Force $dest | Out-Null
foreach($name in @('engine.log','build.json','server.json','service.samples.jsonl','service.stdout.txt','service.stderr.txt','service-launch.log')){
 $source="C:/Strata-Lab/Strata/.strata-1m/$name"
 if(Test-Path $source){Copy-Item $source "$dest/$name" -Force}
}
