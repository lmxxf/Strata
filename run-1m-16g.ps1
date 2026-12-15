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
    $wingetOk=$false
    if(Get-Command winget.exe -ErrorAction SilentlyContinue){
        winget install --exact --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
        if($LASTEXITCODE -eq 0 -and (Test-Path "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe")){$wingetOk=$true}
    }
    if(-not $wingetOk){
        Write-Host 'winget unavailable or failed; falling back to official python.org 3.12.10 installer...'
        $inst=Join-Path $env:TEMP 'python-3.12.10-amd64.exe'
        Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile $inst
        $sig=Get-AuthenticodeSignature -FilePath $inst
        if($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation'){
            Remove-Item -Force $inst -ErrorAction SilentlyContinue
            throw 'Downloaded Python installer failed Authenticode signature verification.'
        }
        $proc=Start-Process -FilePath $inst -ArgumentList '/quiet','InstallAllUsers=0','PrependPath=1','Include_test=0','Include_launcher=0' -Wait -PassThru
        Remove-Item -Force $inst -ErrorAction SilentlyContinue
        if($proc.ExitCode -ne 0){throw "Python installer exited with code $($proc.ExitCode)"}
    }
    $python="$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    if(-not (Test-Path $python)){throw 'Python 3.12 installation did not produce expected python.exe; please install Python 3.10+ manually.'}
}
& $python "$PSScriptRoot\tools\oneclick\launch_1m.py" @Options
exit $LASTEXITCODE
