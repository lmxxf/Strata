$path=if(Test-Path C:/Strata-Lab/Strata-svd/terminal/data/expert-profile.bin){'C:/Strata-Lab/Strata-svd/terminal/data/expert-profile.bin'}else{'C:/Strata-Lab/Strata/terminal/data/expert-profile.bin'}
Get-FileHash -Algorithm SHA256 $path | Select-Object Path,Hash | ConvertTo-Json
