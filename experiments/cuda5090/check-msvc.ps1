$ProgressPreference='SilentlyContinue'
Get-ChildItem C:\Strata-Lab\msvc\VC\Tools\MSVC -Directory | Select-Object FullName
Get-ChildItem C:\Strata-Lab\msvc\VC\Tools\MSVC\14.44.35207 | Select-Object Name
Get-Item C:\Strata-Lab\msvc\VC\Tools\MSVC\14.44.35207\include\crtdefs.h -ErrorAction SilentlyContinue | Select-Object FullName,Length
Get-ChildItem C:\Strata-Lab\winsdk\Include -Directory | Select-Object FullName
& C:\Strata-Lab\Strata\.venv-1m\Scripts\python.exe -c "import sys;sys.path.insert(0,'C:/Strata-Lab/Strata/tools/oneclick');from cuda_windows import environment;print(environment()['INCLUDE'])"
