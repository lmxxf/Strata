param(
    [Parameter(Mandatory=$true)][string]$CommandFile,
    [Parameter(Mandatory=$true)][string]$OutputPrefix
)
$ErrorActionPreference='Stop'
# Observe GPU processes before and during our job. Never terminate other programs.
$known='^(dwm|csrss|explorer|Code|msedge|msedgewebview2|Steam|steamwebhelper|RadeonSoftware|AMDRSSrcExt|WeChatAppEx|WindowsTerminal|ApplicationFrameHost|ShellExperienceHost|SearchHost|StartMenuExperienceHost|TextInputHost|LockApp|System)$'
function GpuOwners {
    @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
      Where-Object {$_.DedicatedUsage -gt 100MB} | ForEach-Object {
        if($_.Name -match 'pid_(\d+)_') {
            $pidValue=[int]$Matches[1]
            $p=Get-Process -Id $pidValue -ErrorAction SilentlyContinue
            if($p){[pscustomobject]@{pid=$pidValue;name=$p.ProcessName;dedicated=[uint64]$_.DedicatedUsage}}
        }
      })
}
$owners=GpuOwners
$unknown=@($owners|Where-Object {$_.name -notmatch $known})
if($unknown){$unknown|ConvertTo-Json|Out-File "$OutputPrefix.blocked.json";throw 'Unknown GPU application; job not started'}
$job=Start-Process cmd.exe -ArgumentList @('/c',('"'+$CommandFile+'"')) -PassThru -NoNewWindow -RedirectStandardOutput "$OutputPrefix.stdout.txt" -RedirectStandardError "$OutputPrefix.stderr.txt"
$jobHandle=$job.Handle # keep the handle alive so ExitCode remains available after polling
$owned=[Collections.Generic.HashSet[int]]::new();[void]$owned.Add($job.Id)
$birth=@{};$birth[$job.Id]=$job.StartTime.ToUniversalTime().Ticks
try {
    while(-not $job.HasExited){
        $processes=@(Get-CimInstance Win32_Process)
        # Remember descendants even after their launcher exits.
        for($pass=0;$pass -lt 4;$pass++){
            foreach($p in $processes){
                if($owned.Contains([int]$p.ParentProcessId)){
                    $parent=Get-Process -Id $p.ParentProcessId -ErrorAction SilentlyContinue
                    if($parent -and $parent.StartTime.ToUniversalTime().Ticks -eq $birth[[int]$p.ParentProcessId]){
                        $child=Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
                        if($child){[void]$owned.Add([int]$p.ProcessId);$birth[[int]$p.ProcessId]=$child.StartTime.ToUniversalTime().Ticks}
                    }
                }
            }
        }
        $owners=GpuOwners
        $unknown=@($owners|Where-Object {$_.name -notmatch $known -and -not $owned.Contains($_.pid)})
        $os=Get-CimInstance Win32_OperatingSystem
        $ours=@(Get-Process -Id @($owned) -ErrorAction SilentlyContinue | Select-Object Id,ProcessName,WorkingSet64,PrivateMemorySize64,PeakWorkingSet64)
        [pscustomobject]@{time=(Get-Date -Format o);free_ram_kib=$os.FreePhysicalMemory;total_ram_kib=$os.TotalVisibleMemorySize;gpu_owners=$owners;processes=$ours;unknown=$unknown}|ConvertTo-Json -Depth 5 -Compress|Add-Content -Encoding UTF8 "$OutputPrefix.samples.jsonl"
        if($unknown){throw 'New unknown GPU application; stopping only this experiment'}
        Start-Sleep -Seconds 2
        $job.Refresh()
    }
    $job.WaitForExit()
    if($null -eq $job.ExitCode){throw 'Child exit code unavailable'}
    $job.ExitCode|Set-Content "$OutputPrefix.exit.txt"
} finally {
    # Stop only processes whose parent chain belongs to our launcher.
    foreach($idValue in $owned){
        $p=Get-Process -Id $idValue -ErrorAction SilentlyContinue
        if($p -and $idValue -ne $PID -and $p.StartTime.ToUniversalTime().Ticks -eq $birth[$idValue]){Stop-Process -Id $idValue -Force -ErrorAction SilentlyContinue}
    }
}
