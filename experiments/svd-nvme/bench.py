"""Windows lab runner. Reuse the frozen token protocol and independent per-run outputs."""
from pathlib import Path
import json, os, sys, subprocess
root=Path(__file__).resolve().parents[2]
lab=root.parent
sys.path.insert(0,str(root/'tools/oneclick'))
from cuda_windows import environment
plan=json.loads((lab/'cuda-plan.json').read_text())
env=environment()
env.update(PYTHONUTF8='1',STRATA_SVD_AUTO='1')
for mode in sys.argv[1:]:
    tag,_,mode=mode.rpartition(':')
    short=mode.startswith('test')
    large=mode.startswith('1m')
    name=mode.removeprefix('test').removeprefix('1m')
    assert name in ('capture','eager','ssd','predict','pieces','swap','lens')
    args=next(r['args'] for r in plan if r['name']==('svd-1m-yarn' if large else 'svd-256k-yarn')).copy()
    folder=root/(tag+mode)
    folder.mkdir()
    def setarg(k,v):args[args.index('--'+k)+1]=str(v)
    setarg('engine',os.environ.get('FLASH_EXE',root/'build/strata.exe'))
    setarg('output',folder)
    setarg('reserve-mib',16896)
    if short:
        setarg('context',20480 if tag.startswith('tm3') else 8704)
        setarg('input',lab/'svd-inputs/input-8k')
        setarg('new-tokens',192)
    extra=[] if name in ('capture','pieces','swap','lens') else ['--no-capture']
    if name in ('ssd','predict','pieces','swap','lens'):
        extra+=['--kv-svd-ssd',str(lab/'nvme-kv-cache'),'--kv-svd-ssd-prefetch',str(int(name=='predict'))]
        if large:extra+=['--kv-svd-ssd-mib','512']
        if short:extra+=['--kv-svd-ssd-mib','8' if tag.startswith('tm3') else '6']
    if name in ('swap','lens'):extra+=['--kv-svd-swap']
    if name=='lens':extra+=['--kv-svd-lens',str(root/'projection.bf16')]
    if (short and not tag.startswith('jl')) or (not large and tag.startswith('tm')):extra+=['--followup']
    if short and tag.startswith('tm3'):extra+=['--threshold-check']
    cmd=[sys.executable,'-u',str(root/'experiments/svd-int8/run_protocol.py'),*args,*extra]
    script=folder/'run.cmd'
    script.write_text('@echo off\n'+subprocess.list2cmdline(cmd)+'\nexit /b %ERRORLEVEL%\n')
    print('start',mode,flush=True)
    subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(root/'experiments/svd-int8/guarded-job.ps1'),'-CommandFile',str(script),'-OutputPrefix',str(folder/'guard')],env=env,check=True)
    r=json.loads((folder/'result.json').read_text())
    print(mode,[(k,r.get(k)) for k in ('status','correct','prefill_seconds','prefill_tps','decode_tps')],flush=True)
    assert r['status']=='completed' and r['returncode']==0
