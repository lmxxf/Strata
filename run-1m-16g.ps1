param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Options)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$python=$null
foreach($candidate in @("$PSScriptRoot\.venv-1m\Scripts\python.exe",'C:\Strata-Lab\Strata\.venv\Scripts\python.exe','C:\Strata-Lab\Python\python.exe',"$env:LOCALAPPDATA\Programs\Python\Python312\python.exe")){
    if(Test-Path $candidate){$python=$candidate;break}
}
if(-not $python){
    $cmd=Get-Command python.exe -ErrorAction SilentlyContinue
    if($cmd -and $cmd.Source -notmatch 'WindowsApps'){$python=$cmd.Source}
}
if($python){
    & $python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
    if($LASTEXITCODE -ne 0){$python=$null}
}
if(-not $python){
    Write-Host 'Installing Python 3.12 for the current user...'
    winget install --exact --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
    if($LASTEXITCODE -ne 0){throw 'Python installation failed; rerun this command after installation completes'}
    $python="$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
}
& $python "$PSScriptRoot\tools\oneclick\launch_1m.py" @Options
exit $LASTEXITCODE
