"""Windows HIP single-card comparison. No simulated VRAM pressure. Optional frozen lens and eager controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
lab = root.parent
parser = argparse.ArgumentParser()
parser.add_argument('sizes', nargs='+', choices=['8k', 'threshold', '256k', '1m'])
parser.add_argument('--engine', type=Path, default=root/'build/strata.exe')
parser.add_argument('--output', type=Path, default=root/'hip-results')
parser.add_argument('--lens', type=Path, help='Run near-layer prediction against the archived resident IDs')
parser.add_argument('--idx-int8',action='store_true',help='Test INT8 index keys in both resident and SSD modes')
a = parser.parse_args()
if a.idx_int8 and a.lens:
    parser.error('INT8 index keys cannot be combined with lens prediction')
if a.lens:
    import hashlib
    a.lens = a.lens.resolve()
    if hashlib.sha256(a.lens.read_bytes()).hexdigest() != '9f3ee32606aa04c558bfa66c386105fdf9dfb68a996c2fdc1f7459d424575fee':
        parser.error('Expected the frozen Phase 4 BF16 projection')
    archive=json.loads(Path(__file__).with_name('hip-results.json').read_text(encoding='utf8'))['runs']
engine = a.engine.resolve()
out = a.output.resolve()
models = lab/'Strata-data/models/Q2_0'
tools = root/'experiments/svd-int8'
env = dict(os.environ, PYTHONUTF8='1')
env['PATH'] = str(engine.parent/'rocm/bin') + os.pathsep + env['PATH']
for k in ('STRATA_SVD_AUTO','STRATA_SVD_PROFILE','STRATA_SVD_SPARSE','STRATA_SVD_TWO_PASS'):
    env.pop(k, None)
cache = out/'cache'
cache.mkdir(parents=True, exist_ok=True)
for size in a.sizes:
    length, capacity, mib = {
        '8k': ('8k',8704,6), 'threshold': ('8k',20480,8),
        '256k': ('256k',262656,256), '1m': ('1m',1049088,512)
    }[size]
    modes=('resident','ssd')
    if a.lens:
        modes={'8k':('resident','lens','eager'),'threshold':('resident','lens'),
               '256k':('eager','lens'),'1m':('lens',)}[size]
        baseline=archive[size+'-resident']['receipt']
    for mode in modes:
        folder = out/f'{size}-{mode}'
        folder.mkdir()
        args = [sys.executable, '-u', tools/'run_protocol.py', '--engine', engine,
                '--pack', lab/'Strata-data/packs/q2_0', '--profile', root/'terminal/data/expert-profile.bin',
                '--model', models/'Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf',
                '--ple', models/'Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf',
                '--input', lab/'svd-inputs'/('input-'+length), '--context', str(capacity),
                '--output', folder, '--kv','svd-int8','--budget','0.16','--balance',
                '--rope','yarn','--reserve-mib','512','--resident-budget-gib','20',
                '--new-tokens','192','--memory-telemetry']
        if a.idx_int8:args+=['--idx-int8']
        if mode=='eager':args+=['--no-capture']
        if mode=='lens':args+=['--kv-svd-lens',a.lens]
        if mode in ('ssd','lens'):
            args += ['--kv-svd-ssd', cache, '--kv-svd-ssd-mib', str(mib)]
        if length=='8k':
            args += ['--followup']
        if size=='threshold':
            args += ['--threshold-check']
        cmd = folder/'run.cmd'
        cmd.write_text('@echo off\n'+subprocess.list2cmdline(args)+'\nexit /b %ERRORLEVEL%\n',encoding='utf-8')
        print('start',folder,flush=True)
        subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',
                        tools/'guarded-job.ps1','-CommandFile',cmd,'-OutputPrefix',folder/'guard'],
                       env=env,check=True)
        r=json.loads((folder/'result.json').read_text(encoding='utf8'))
        print(size,mode,r.get('status'),r.get('correct'),r.get('prefill_seconds'),r.get('decode_tps'),flush=True)
        if r['status']!='completed' or r['returncode'] or r['correct']!=8 or len(r['output_ids'])!=120:
            raise RuntimeError(f'failed gate: {folder}')
        log=(folder/'stderr.txt').read_text(errors='replace')
        if ('IDX8 rows=' in log)!=a.idx_int8:raise RuntimeError('wrong index storage')
        if mode in ('ssd','lens') and 'FlashKV direct mask=1 install=1' not in log:
            raise RuntimeError('missing direct transport')
        if mode=='resident':
            baseline=r
        else:
            if 'resident' in modes and baseline['engine_sha256']!=r['engine_sha256']:
                raise RuntimeError('binary changed within pair')
            for key in ('input','output_ids','followup_ids','restore_ids'):
                if baseline.get(key)!=r.get(key):raise RuntimeError('different '+key)
            if mode=='eager':
                if 'graph=off, SSD=0' not in log or 'FlashKV global slots' in log:raise RuntimeError('wrong eager path')
            elif 'FlashKV captured 13 pieces' not in log:raise RuntimeError('missing graph')
            if mode=='lens' and 'FlashKV lens published=' not in log:raise RuntimeError('missing predictions')
            if size=='threshold':
                for marker in ('added=4095','added=4096','FlashKV restore segments='):
                    if marker not in log:raise RuntimeError('missing '+marker)
        if length=='8k' and len(r['followup_ids'])!=120:raise RuntimeError('short followup')
    print(size,'PASS',flush=True)
