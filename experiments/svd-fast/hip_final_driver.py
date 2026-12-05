"""Build and retest the final shared 4K HIP implementation; preserve the prior binary."""
import json,os,shutil,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];lab=root.parent;out=lab/'svd-fast-results';env=os.environ.copy();env['PYTHONUTF8']='1'
old=out/'fast-v1/strata-measured.exe'
if not old.exists():shutil.copy2(out/'strata-fast.exe',old)
for script,logname in [('build-hip-final.cmd','hip-final-build.log'),('build-hip-kernel.cmd','hip-final-gate.log')]:
 with (out/logname).open('w',encoding='utf-8') as log:subprocess.run(['cmd','/c',str(root/'experiments/svd-fast'/script)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
exe=out/'strata-final-hip.exe';shutil.copy2(lab/'build-svd/strata.exe',exe)
subprocess.run([sys.executable,str(root/'experiments/svd-fast/snapshot.py'),'fast-final',str(exe)],check=True)
command=lab/'svd-hip-final.cmd'
command.write_text('@echo off\nset PYTHONUTF8=1\nset "PATH=C:\\Strata-Lab\\build-svd\\rocm\\bin;C:\\Strata-Lab\\Strata\\.rocm-win\\Lib\\site-packages\\_rocm_sdk_devel\\bin;%PATH%"\n'+subprocess.list2cmdline([sys.executable,'-u',str(root/'experiments/svd-fast/run_trial.py'),'--tag','fast-final','--engine',str(exe),'--names','svd-256k-yarn','svd-512k-yarn','svd-1m-yarn'])+'\nexit /b %ERRORLEVEL%\n',encoding='ascii')
subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(root/'experiments/svd-int8/guarded-job.ps1'),'-CommandFile',str(command),'-OutputPrefix',str(out/'fast-final')],check=True,env=env)
assert (out/'fast-final.exit.txt').read_text(encoding='utf-8-sig').strip()=='0'
(out/'hip-final-complete.json').write_text(json.dumps(dict(status='complete')))
