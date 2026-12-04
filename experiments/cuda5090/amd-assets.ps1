$ProgressPreference='SilentlyContinue'
Get-ChildItem C:\Strata-Lab\Strata-data -Directory | Select-Object FullName | ConvertTo-Json
Get-ChildItem C:\Strata-Lab\svd-inputs -Directory | Select-Object Name | ConvertTo-Json
Get-ChildItem C:\Strata-Lab\Strata-data\models\Q2_0 -File | Select-Object Name,Length | ConvertTo-Json
Get-ChildItem C:\Strata-Lab\Strata-data\packs\q2_0 | Select-Object Name,Length | ConvertTo-Json
Get-ChildItem C:\Strata-Lab\Python -Filter '*python*' | Select-Object FullName | ConvertTo-Json
