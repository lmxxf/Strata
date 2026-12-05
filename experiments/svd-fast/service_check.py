"""Root launcher acceptance after the measured campaign, without an engine override."""
import hashlib,json,os,subprocess,sys,time,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parents[2];lab=root.parent;out=lab/'svd-fast-results';marker=out/'cuda-final-complete.json'
while not marker.exists():time.sleep(10)
expected=json.loads(marker.read_text())['sha256'];env=os.environ.copy();env['PATH']=str(Path(sys.executable).parent)+';'+env.get('PATH','')
with (out/'service-root.stdout.txt').open('w',encoding='utf-8') as log:
 service=subprocess.Popen(['cmd','/c',str(root/'run-1m-16g.bat'),'--data-dir',str(lab/'Strata-data'),'--port','8087','--svd-segment','4096'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
 try:
  deadline=time.monotonic()+1800
  while True:
   if service.poll() is not None:raise RuntimeError('root launcher exited '+str(service.returncode))
   try:
    with urllib.request.urlopen('http://127.0.0.1:8087/v1/models',timeout=3) as r:models=json.load(r)
    if any(x.get('status',{}).get('value')=='loaded' for x in models.get('data',[])):break
   except (OSError,ValueError):pass
   if time.monotonic()>deadline:raise TimeoutError('root service startup')
   time.sleep(3)
  config=json.loads((root/'.strata-1m/server.json').read_text())
  actual=hashlib.sha256(Path(config['exe']).read_bytes()).hexdigest();assert actual==expected,(actual,expected)
  subprocess.run([sys.executable,str(root/'experiments/svd-int8/test_service.py'),'--url','http://127.0.0.1:8087','--output',str(out/'service-smoke.json')],check=True,env=env)
  (out/'service-build-proof.json').write_text(json.dumps(dict(engine_sha256=actual,backend=config['backend'],segment=4096,engine_override=False,root_entry='run-1m-16g.bat'),indent=2))
 finally:
  (root/'.strata-1m/service.stop').write_text('stop')
  try:service.wait(timeout=90)
  except subprocess.TimeoutExpired:subprocess.run(['taskkill','/PID',str(service.pid),'/T','/F'],check=False);service.wait(timeout=30)
print('SERVICE_ACCEPTANCE_COMPLETE',flush=True)
