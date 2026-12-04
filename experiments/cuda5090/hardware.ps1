$ProgressPreference='SilentlyContinue'
$cpu=Get-CimInstance Win32_Processor
$system=Get-CimInstance Win32_ComputerSystem
$os=Get-CimInstance Win32_OperatingSystem
[pscustomobject]@{cpu=$cpu.Name;cores=$cpu.NumberOfCores;logical_processors=$cpu.NumberOfLogicalProcessors;ram_bytes=$system.TotalPhysicalMemory;os=$os.Caption;os_build=$os.BuildNumber;gpu=(nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv,noheader)} | ConvertTo-Json
