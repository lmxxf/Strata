"""Durable serial acceptance: verified assets -> root launcher -> API -> original exams."""
import json,os,subprocess,sys,time,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parents[2];lab=root.parent;out=lab/'cuda-results';out.mkdir(exist_ok=True)
for f in [lab/'transfer/complete.json',lab/'build-cuda-svd/strata.exe']:
 while not f.exists():print('WAIT',f,flush=True);time.sleep(20)
checks=[json.loads(x) for x in (out/'kernel-gate.stdout.txt').read_text(encoding='utf-8-sig').splitlines() if x.startswith('{')]
assert len([x for x in checks if 'max_abs_error' in x])==2
assert all(x['max_abs_error']<1e-6 for x in checks if 'max_abs_error' in x)
subprocess.run([sys.executable,str(root/'experiments/cuda5090/verify_exam.py')],check=True)
subprocess.run([sys.executable,str(root/'experiments/cuda5090/make_plan.py')],check=True)
env=os.environ.copy();env['PATH']=str(Path(sys.executable).parent)+';C:/Strata-Lab/cuda/bin/x64;C:/Strata-Lab/cuda/bin;'+env.get('PATH','')
if not (out/'service-smoke.json').exists():
 with (out/'oneclick.stdout.txt').open('a',encoding='utf-8') as log:
  service=subprocess.Popen(['cmd','/c',str(root/'run-1m-16g.bat'),'--data-dir',str(lab/'Strata-data'),'--port','8087'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
  try:
   deadline=time.monotonic()+1800
   while True:
    if service.poll() is not None:raise RuntimeError('root launcher exited '+str(service.returncode))
    try:
     with urllib.request.urlopen('http://127.0.0.1:8087/v1/models',timeout=3) as response:m=json.load(response)
     if any(x.get('status',{}).get('value')=='loaded' for x in m.get('data',[])):break
    except (OSError,ValueError):pass
    if time.monotonic()>deadline:raise TimeoutError('one-click startup')
    time.sleep(3)
   subprocess.run([sys.executable,str(root/'experiments/svd-int8/test_service.py'),'--url','http://127.0.0.1:8087','--output',str(out/'service-smoke.json')],env=env,check=True)
  finally:
   (root/'.strata-1m/service.stop').write_text('stop')
   try:service.wait(timeout=90)
   except subprocess.TimeoutExpired:service.terminate();service.wait(timeout=30)
 time.sleep(5)
else:assert json.loads((out/'service-smoke.json').read_text(encoding='utf-8-sig'))['passed']
while not (lab/'build-complete.json').exists():
 print('WAIT for baseline build before performance campaign',flush=True);time.sleep(20)
command=lab/'cuda-campaign.cmd'
command.write_text('@echo off\nset PYTHONUTF8=1\nset PYTHONIOENCODING=utf-8\nset "PATH=C:\\Strata-Lab\\cuda\\bin\\x64;C:\\Strata-Lab\\cuda\\bin;%PATH%"\n'+subprocess.list2cmdline([sys.executable,'-u',str(root/'experiments/svd-int8/run_campaign.py'),'--plan',str(lab/'cuda-plan.json')])+'\nexit /b %ERRORLEVEL%\n',encoding='ascii')
subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(root/'experiments/svd-int8/guarded-job.ps1'),'-CommandFile',str(command),'-OutputPrefix',str(out/'campaign')],env=env,check=True)
exit_code=(out/'campaign.exit.txt').read_text(encoding='utf-8-sig').strip();assert exit_code=='0',exit_code
(out/'complete.json').write_text(json.dumps(dict(status='complete',finished=time.time()),indent=2));print('CAMPAIGN_COMPLETE',flush=True)
