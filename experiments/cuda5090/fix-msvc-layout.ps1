$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
New-Item -ItemType Directory -Force C:\Strata-Lab\msvc\VC\Tools\MSVC,C:\Strata-Lab\msvc\VC\Auxiliary\Build | Out-Null
if(Test-Path C:\Strata-Lab\msvc\14.44.35207){Move-Item C:\Strata-Lab\msvc\14.44.35207 C:\Strata-Lab\msvc\VC\Tools\MSVC\14.44.35207}
