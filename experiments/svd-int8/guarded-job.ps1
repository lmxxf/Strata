param(
    [Parameter(Mandatory=$true)][string]$CommandFile,
    [Parameter(Mandatory=$true)][string]$OutputPrefix,
    [switch]$AllowDesktopApps
)
$ErrorActionPreference='Stop'
# Observe GPU processes before and during our job. Never terminate other programs.
$known='^(dwm|csrss|explorer|Code|msedge|msedgewebview2|chrome|firefox|Steam|steamwebhelper|RadeonSoftware|AMDRSSrcExt|WeChat|WeChatAppEx|Weixin|WindowsTerminal|ApplicationFrameHost|ShellExperienceHost|SearchHost|StartMenuExperienceHost|TextInputHost|LockApp|ShellHost|CrossDeviceResume|NVIDIA Overlay|SystemSettings|PhoneExperienceHost|System)$'
function GpuOwners {
    @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
      Where-Object {$_.DedicatedUsage -gt 100MB} | ForEach-Object {
        if($_.Name -match 'pid_(\d+)_') {
            $pidValue=[int]$Matches[1]
            $p=Get-Process -Id $pidValue -ErrorAction SilentlyContinue
            if($p){[pscustomobject]@{pid=$pidValue;name=$p.ProcessName;dedicated=[uint64]$_.DedicatedUsage;shared=[uint64]$_.SharedUsage;instance=$_.Name}}
        }
      })
}
$lockDir=Join-Path $env:LOCALAPPDATA 'Strata'
New-Item -ItemType Directory -Force $lockDir | Out-Null
try {$gpuLock=[IO.File]::Open((Join-Path $lockDir 'svd-gpu.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)}
catch {throw 'Another SVD experiment/service is already running for this user.'}
$stopRequested=$false
Remove-Item "$OutputPrefix.stop" -ErrorAction SilentlyContinue
$owners=GpuOwners
$unknown=@($owners|Where-Object {$_.name -notmatch $known})
if(-not $AllowDesktopApps -and $unknown){$unknown|ConvertTo-Json|Out-File "$OutputPrefix.blocked.json";throw 'Unknown GPU application; job not started'}
$job=Start-Process cmd.exe -ArgumentList @('/c',('"'+$CommandFile+'"')) -PassThru -NoNewWindow -RedirectStandardOutput "$OutputPrefix.stdout.txt" -RedirectStandardError "$OutputPrefix.stderr.txt"
$jobHandle=$job.Handle # keep the handle alive so ExitCode remains available after polling
$owned=[Collections.Generic.HashSet[int]]::new();[void]$owned.Add($job.Id)
$birth=@{};$birth[$job.Id]=$job.StartTime.ToUniversalTime().Ticks
function Resolve-Owned([int]$candidate) {
    $chain=@()
    try {
    for($depth=0;$depth -lt 12;$depth++){
        $live=Get-Process -Id $candidate -ErrorAction SilentlyContinue
        if(-not $live){return ($depth -eq 0)} # A GPU counter may describe a process that just exited.
        if($owned.Contains($candidate) -and $live.StartTime.ToUniversalTime().Ticks -eq $birth[$candidate]){
            foreach($item in $chain){[void]$owned.Add($item.id);$birth[$item.id]=$item.ticks}
            return $true
        }
        $chain+=@{id=$candidate;ticks=$live.StartTime.ToUniversalTime().Ticks}
        $record=Get-CimInstance Win32_Process -Filter "ProcessId=$candidate"
        if(-not $record -or $record.ParentProcessId -eq 0){return $false}
        $candidate=[int]$record.ParentProcessId
    }
    return $false
    } catch {return $false}
}
try {
    while(-not $job.HasExited){
        if(Test-Path "$OutputPrefix.stop"){$stopRequested=$true;break}
        $processes=@(Get-CimInstance Win32_Process)
        # Remember descendants even after their launcher exits.
        for($pass=0;$pass -lt 4;$pass++){
            foreach($p in $processes){
                if($owned.Contains([int]$p.ParentProcessId)){
                    $parent=Get-Process -Id $p.ParentProcessId -ErrorAction SilentlyContinue
                    try {
                    if($parent -and $parent.StartTime.ToUniversalTime().Ticks -eq $birth[[int]$p.ParentProcessId]){
                        $child=Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
                        if($child){[void]$owned.Add([int]$p.ProcessId);$birth[[int]$p.ProcessId]=$child.StartTime.ToUniversalTime().Ticks}
                    }
                    } catch { } # A child may exit between enumeration and StartTime.
                }
            }
        }
        $owners=GpuOwners
        $unknown=@($owners|Where-Object {$_.name -notmatch $known -and -not (Resolve-Owned $_.pid)})
        $os=Get-CimInstance Win32_OperatingSystem
        $ours=@(Get-Process -Id @($owned) -ErrorAction SilentlyContinue | Select-Object Id,ProcessName,WorkingSet64,PrivateMemorySize64,PeakWorkingSet64)
        [pscustomobject]@{time=(Get-Date -Format o);free_ram_kib=$os.FreePhysicalMemory;total_ram_kib=$os.TotalVisibleMemorySize;gpu_owners=@($owners);processes=@($ours);unknown=@($unknown)}|ConvertTo-Json -Depth 5 -Compress|Add-Content -Encoding UTF8 "$OutputPrefix.samples.jsonl"
        if(-not $AllowDesktopApps -and $unknown){throw 'New unknown GPU application; stopping only this experiment'}
        Start-Sleep -Seconds 2
        $job.Refresh()
    }
    if(-not $stopRequested){
    $job.WaitForExit()
    if($null -eq $job.ExitCode){throw 'Child exit code unavailable'}
    $job.ExitCode|Set-Content "$OutputPrefix.exit.txt"
    } else {"stopped"|Set-Content "$OutputPrefix.exit.txt"}
} catch {
    $_ | Out-String | Set-Content -Encoding UTF8 "$OutputPrefix.guard-error.txt"
    throw
} finally {
    # Kill the still-live owned tree before its parents disappear. Enumerating
    # parents first can orphan a late native child that WMI has not discovered.
    $rootProcess=Get-Process -Id $job.Id -ErrorAction SilentlyContinue
    if($rootProcess -and $rootProcess.StartTime.ToUniversalTime().Ticks -eq $birth[$job.Id]){
        & taskkill.exe /PID $job.Id /T /F 2>&1 | Out-File -Encoding UTF8 "$OutputPrefix.tree-stop.txt"
    }
    # Stop only processes whose parent chain belongs to our launcher.
    foreach($idValue in $owned){
        $p=Get-Process -Id $idValue -ErrorAction SilentlyContinue
        if($p -and $idValue -ne $PID -and $p.StartTime.ToUniversalTime().Ticks -eq $birth[$idValue]){Stop-Process -Id $idValue -Force -ErrorAction SilentlyContinue}
    }
    if($gpuLock){$gpuLock.Dispose()}
}
