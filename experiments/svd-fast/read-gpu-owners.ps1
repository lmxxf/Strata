$ErrorActionPreference='Stop'
Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object {$_.DedicatedUsage -gt 100MB} | ForEach-Object {
 if($_.Name -match 'pid_(\d+)_'){
  $pidValue=[int]$Matches[1];$p=Get-Process -Id $pidValue -ErrorAction SilentlyContinue
  [pscustomobject]@{pid=$pidValue;name=$p.ProcessName;instance=$_.Name;dedicated_mib=[math]::Round($_.DedicatedUsage/1MB);shared_mib=[math]::Round($_.SharedUsage/1MB)}
 }
} | ConvertTo-Json
