$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
if(Get-Process strata,strata-fast,strata-final-hip,svd-test -ErrorAction SilentlyContinue){throw 'A model/gate is still active'}
$env:PATH='C:/Strata-Lab/build-svd/rocm/bin;C:/Strata-Lab/Strata/.rocm-win/Lib/site-packages/_rocm_sdk_devel/bin;'+$env:PATH
foreach($fixture in @('tiny','small')){
 & C:/Strata-Lab/build-svd-fast-kernel/svd-test.exe balance $fixture 2>&1 | Set-Content -Encoding UTF8 "C:/Strata-Lab/svd-fast-results/hip-final-gate-$fixture.txt"
 if($LASTEXITCODE -ne 0){throw "HIP $fixture gate failed"}
 Get-Content "C:/Strata-Lab/svd-fast-results/hip-final-gate-$fixture.txt"
}
