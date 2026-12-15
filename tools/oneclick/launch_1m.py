"""One-command CUDA/HIP model preparation and local OpenAI-compatible service."""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,os,platform,re,subprocess,sys,time,urllib.request,venv
from pathlib import Path
from hip_target import ARCHS, configure_sdk, detect, device_match, load_setup
ROOT=Path(__file__).resolve().parents[2]
WIN=os.name=='nt'
STATE=ROOT/'.strata-1m'
STATE.mkdir(exist_ok=True)

def run(args,**kwargs):
    print('+ '+subprocess.list2cmdline(list(map(str,args))),flush=True)
    if 'env' not in kwargs:
        env=os.environ.copy();env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env.get('PATH','');kwargs['env']=env
    return subprocess.run(list(map(str,args)),check=True,**kwargs)

def bootstrap():
    required=('numpy','regex','jinja2','requests','psutil','yaml')
    if sys.prefix != sys.base_prefix and all(importlib.util.find_spec(m) for m in required):return
    envdir=ROOT/'.venv-1m';python=envdir/('Scripts/python.exe' if WIN else 'bin/python')
    if not python.exists():venv.EnvBuilder(with_pip=True).create(envdir)
    run([python,'-m','pip','install','-r',ROOT/'terminal/requirements.txt'])
    cmd=[str(python),str(Path(__file__).resolve()),*sys.argv[1:]]
    # Windows execv can return control to the batch caller before setup finishes.
    if WIN:raise SystemExit(subprocess.call(cmd))
    os.execv(str(python),cmd)

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--backend',choices=['auto','cuda','hip'],default='auto')
p.add_argument('--svd-segment',type=int,choices=[4096,8192,16384],default=4096,help='Experimental compression segment; prefill stays 4096 and 16%% rank stays 143')
p.add_argument('--hip-arch',choices=ARCHS,help='Override automatic HIP target detection (e.g. gfx1100 for RX 7900)')
p.add_argument('--data-dir',type=Path);p.add_argument('--engine',type=Path)
p.add_argument('--port',type=int,default=8080);p.add_argument('--prepare-only',action='store_true')
p.add_argument('--idx-int8',action='store_true',help='Quantize completed QSA index keys to INT8 (default FP32, may change selection)')
p.add_argument('--kv-ssd','--kv-svd-ssd',nargs='?',const='',metavar='DIR',
               help='Opt in to Windows CUDA/HIP FlashKV (default directory: DATA/kv-cache; otherwise all KV stays on GPU)')
p.add_argument('--kv-svd-ssd-mib',type=int,metavar='MIB',help='FlashKV sector pool (default 512 MiB)')
p.add_argument('--kv-svd-lens',nargs='?',const='',metavar='FILE',
               help='Experimental: cross-layer BF16 QSA query prefetch for --kv-ssd (auto-downloads from Hugging Face if FILE is omitted; requires default FP32 index)')
a=p.parse_args()
if a.kv_svd_lens is not None:
    if a.kv_ssd is None:p.error('--kv-svd-lens requires --kv-ssd')
    if a.idx_int8:p.error('--kv-svd-lens requires the default FP32 QSA index (omit --idx-int8)')
if a.kv_ssd is not None:
    if not WIN:
        p.error('--kv-ssd requires Windows CUDA or HIP. Use the default GPU-only KV preset on Linux.')
    if a.svd_segment!=4096:p.error('--kv-ssd requires --svd-segment 4096')
    if a.kv_svd_ssd_mib is not None and not 344<=a.kv_svd_ssd_mib<=4096:
        p.error('The 1M preset requires a 344–4096 MiB SSD sector pool.')
elif a.kv_svd_ssd_mib is not None:
    p.error('--kv-svd-ssd-mib requires --kv-ssd')
if WIN:
    lock_dir=Path(os.environ.get('LOCALAPPDATA') or str(Path.home()/'AppData/Local'))/'Strata'
    lock_dir.mkdir(parents=True,exist_ok=True)
    try:
        with (lock_dir/'svd-gpu.lock').open('a+b'):pass
    except PermissionError:
        if a.kv_ssd is not None or a.idx_int8 or a.kv_svd_lens is not None:raise SystemExit('Stop the running GPU service before changing KV or index settings.')
        if (STATE/'service-ready.json').exists():
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/v1/models',timeout=2) as response:existing=json.load(response)
                if any(m.get('id')=='qwen3.8-flash-next-svd-1m' for m in existing.get('data',[])):
                    print(f'An instance is already running: http://127.0.0.1:{a.port}');raise SystemExit(0)
            except (OSError,ValueError):pass
        raise SystemExit('Another SVD experiment/service is using the GPU. Stop it before starting this instance.')
if not WIN and platform.machine().lower() not in ('x86_64','amd64'):raise SystemExit('This HIP preset currently requires x86_64 Linux.')
bootstrap()
import psutil
lab=Path('C:/Strata-Lab')
data=a.data_dir or Path(os.environ.get('STRATA_1M_DATA_DIR') or (str(lab/'Strata-data') if WIN and (lab/'Strata-data/models/Q2_0').exists() else str(STATE/'data')))
data=data.resolve();data.mkdir(parents=True,exist_ok=True)
if psutil.virtual_memory().total < 46*(1<<30):raise SystemExit('This preset requires at least 48 GB installed system memory.')
backend=a.backend
if backend=='auto':
    import shutil
    backend='cuda' if WIN and shutil.which('nvidia-smi') else 'hip'
if backend=='cuda' and not WIN:raise SystemExit('The CUDA one-click builder currently targets Windows; use the normal CUDA build on Linux.')
if a.hip_arch and backend!='hip':raise SystemExit('--hip-arch requires the HIP backend; pass --backend hip.')
arch=a.hip_arch
if backend=='hip' and not a.engine:
    setup=load_setup(ROOT)
    arch=arch or detect(setup)
    print(f'HIP build target: {arch}',flush=True)

def fingerprint():
    h=hashlib.sha256()
    for folder in ('engine','terminal/tools/hip','tools/oneclick'):
        for f in sorted((ROOT/folder).rglob('*')):
            if f.is_file() and (f.suffix in ('.cpp','.c','.cu','.cuh','.hip','.hpp','.h','.inc','.cmake','.py','.json') or f.name=='CMakeLists.txt'):
                h.update(str(f.relative_to(ROOT)).encode());h.update(f.read_bytes())
    return h.hexdigest()

def build_engine():
    if a.engine:return a.engine.resolve()
    receipt=STATE/'build.json';digest=fingerprint()
    if receipt.exists():
        old=json.loads(receipt.read_text(encoding='utf-8'))
        if old.get('backend','hip')==backend and old.get('hip_arch')==arch and old.get('segment',4096)==a.svd_segment and old.get('source')==digest and Path(old['engine']).exists() and old.get('engine_sha256')==hashlib.sha256(Path(old['engine']).read_bytes()).hexdigest():return Path(old['engine'])
    run([sys.executable,'-m','pip','install','cmake','ninja'])
    env=os.environ.copy()
    env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env.get('PATH','')
    env.update(STRATA_NO_VISION='1',STRATA_NO_SPLIT='1',CMAKE_BUILD_PARALLEL_LEVEL='4',STRATA_CMAKE_EXTRA=f'-DSTRATA_ENABLE_SVD_INT8=ON -DSTRATA_SVD_SEGMENT={a.svd_segment}')
    if WIN and backend=='cuda':
        from cuda_windows import build
        build_dir=STATE/('build-cuda' if a.svd_segment==4096 else f'build-cuda-seg{a.svd_segment}')
        prior=lab/('build-cuda-svd' if a.svd_segment==4096 else f'build-svd-seg{a.svd_segment}')/'CMakeCache.txt'
        if prior.exists():
            cache=prior.read_text(encoding='utf-8',errors='replace')
            if 'STRATA_ENABLE_SVD_INT8:BOOL=ON' in cache and ('CMAKE_HOME_DIRECTORY:INTERNAL='+(ROOT/'engine').as_posix()) in cache:
                build_dir=prior.parent
        built=build(ROOT,build_dir,segment=a.svd_segment)
    elif WIN:
        vswhere=Path(os.environ.get('ProgramFiles(x86)','C:/Program Files (x86)'))/'Microsoft Visual Studio/Installer/vswhere.exe'
        vs=subprocess.check_output([str(vswhere),'-latest','-products','*','-requires','Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath'],text=True).strip() if vswhere.exists() else ''
        if not vs:
            run(['winget','install','--exact','--id','Microsoft.VisualStudio.2022.BuildTools','--silent','--accept-package-agreements','--accept-source-agreements','--override','--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --norestart'])
        env['STRATA_HIP_ARCHS']=arch
        configure_sdk(env,ROOT,lab,arch)
        # build_windows.bat skips configure when build.ninja already exists.
        build=STATE/f'build-{arch}-{a.svd_segment}'
        env['BUILD_DIR']=str(build);env['DIST_DIR']=str(STATE/'dist')
        run(['cmd','/c',ROOT/'terminal/tools/hip/build_windows.bat'],env=env)
        import zipfile
        with zipfile.ZipFile(STATE/'dist/strata-windows-x64-hip.zip') as z:z.extractall(STATE/'engine')
        built=STATE/'engine/strata.exe'
    else:
        build=STATE/f'build-{arch}-{a.svd_segment}'
        rocm,lib_dirs=setup.rocm_root([arch])
        (STATE/'linux-libraries.json').write_text(json.dumps(lib_dirs),encoding='utf-8')
        compiler=setup.rocm_clang(rocm)
        if compiler is None:raise SystemExit('ROCm development compiler was not found.')
        run(['cmake','-S',ROOT/'engine','-B',build,'-DCMAKE_BUILD_TYPE=Release','-DSTRATA_ENABLE_CUDA=OFF','-DSTRATA_ENABLE_HIP=ON','-DSTRATA_ENABLE_SVD_INT8=ON',f'-DSTRATA_SVD_SEGMENT={a.svd_segment}','-DSTRATA_BUILD_TESTS=OFF','-DSTRATA_BUILD_SPLIT=OFF',f'-DCMAKE_HIP_ARCHITECTURES={arch}',f'-DCMAKE_HIP_COMPILER={compiler}',f'-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm}',f'-DCMAKE_PREFIX_PATH={rocm};'+ ';'.join(str(Path(x).parent) for x in lib_dirs)])
        run(['cmake','--build',build,'--target','strata','strata-device','-j','4'])
        built=build/'strata'
    if backend=='cuda':
        from cuda_windows import environment
        env=environment()
    else:env=os.environ.copy()
    env['PATH']=str(built.parent/'rocm/bin')+os.pathsep+env.get('PATH','')
    if not WIN and (STATE/'linux-libraries.json').exists():env['LD_LIBRARY_PATH']=os.pathsep.join(json.loads((STATE/'linux-libraries.json').read_text()))+os.pathsep+env.get('LD_LIBRARY_PATH','')
    help_result=subprocess.run([str(built),'--help'],capture_output=True,text=True,errors='replace',env=env)
    if help_result.returncode or '--kv svd-int8' not in help_result.stdout+help_result.stderr:raise SystemExit('The selected engine does not pass the SVD-enabled startup check.')
    receipt.write_text(json.dumps(dict(backend=backend,hip_arch=arch,segment=a.svd_segment,source=digest,engine=str(built),engine_sha256=hashlib.sha256(built.read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    return built

engine=build_engine()
if backend=='cuda':
    from cuda_windows import environment
    probe_env=environment()
else:probe_env=os.environ.copy()
probe_env['PATH']=str(engine.parent/'rocm/bin')+os.pathsep+probe_env.get('PATH','')
if not WIN and (STATE/'linux-libraries.json').exists():probe_env['LD_LIBRARY_PATH']=os.pathsep.join(json.loads((STATE/'linux-libraries.json').read_text()))+os.pathsep+probe_env.get('LD_LIBRARY_PATH','')
device_tool=engine.parent/('strata-device.exe' if WIN else 'strata-device')
probe=subprocess.run([str(device_tool),'--list-devices'],capture_output=True,text=True,errors='replace',env=probe_env)
if probe.returncode:raise SystemExit('Could not enumerate GPUs. Check the selected backend driver.\n'+probe.stderr)
blocks=re.split(r'(?=^device \d+:)',probe.stdout,flags=re.M)
choices=[]
for block in blocks:
    if 'cannot run:' in block:continue
    if backend=='hip':
        device=device_match(block,arch)
    else:
        match=re.search(r'^device (\d+):([^\n]+)\n\s*compute capability [0-9.]+, ([0-9.]+) GiB',block)
        device=(int(match[1]),match[2].strip(),float(match[3])) if match else None
    if device and device[2]>=15:choices.append(device)
if not choices:raise SystemExit('No supported selected-backend GPU with at least 16 GB was found.\n'+probe.stdout)
selected=max(choices,key=lambda x:x[2]);gpu_args=[]
if os.environ.get('HIP_VISIBLE_DEVICES') or os.environ.get('ROCR_VISIBLE_DEVICES') or os.environ.get('CUDA_VISIBLE_DEVICES'):
    if selected[0]!=0:raise SystemExit('The explicit GPU visibility override does not put the supported GPU first. Clear it or select that GPU explicitly.')
else:gpu_args=['--gpu',str(selected[0])]
print(f'SVD compression segment: {a.svd_segment}; rank 143 at the 16% budget; prefill remains 4096.',flush=True)
print(f'GPU: {selected[1]} ({selected[2]:.1f} GiB), {backend} device {selected[0]}',flush=True)
models=data/'models/Q2_0';pack=data/'packs/q2_0';campaign=ROOT/'experiments/svd-int8'
run([sys.executable,campaign/'download_model.py','--output',models,'--human-progress'])
if not all((pack/x).exists() for x in ('native_experts.txt','tokenizer/vocab.json','campaign-source.json')):
    run([sys.executable,campaign/'prepare_assets.py','--models',models,'--pack',pack])
mtp=data/'mtp';mtp.mkdir(exist_ok=True)
if not (mtp/'mtp-q2_0.gguf').exists():
    mtp_env=os.environ.copy()
    source=models/'download-source.json'
    if source.exists() and 'modelscope.cn' in source.read_text(encoding='utf-8'):mtp_env['STRATA_SOURCE']='modelscope'
    run([sys.executable,ROOT/'terminal/tools/mtp_fetch.py','fetch','--out',mtp],env=mtp_env)
    run([sys.executable,ROOT/'terminal/tools/mtp_pack.py','--src',mtp,'--experts','q2_0','--out',mtp/'mtp-q2_0.gguf'])
if not (mtp/'rt').exists():run([sys.executable,ROOT/'terminal/tools/mtp_rt.py','--gguf',mtp/'mtp-q2_0.gguf','--out',mtp/'rt'])
print('MTP assets are cached. This SVD preset currently uses exact one-token decoding (no draft proposals).',flush=True)
ram_budget=max(4,min(32,int(psutil.virtual_memory().available/(1<<30))-6))
pool_workers=max(1,min(15,(psutil.cpu_count(logical=False) or psutil.cpu_count() or 2)-1))
args=gpu_args+['--pack',str(pack),'--native',str(models/'Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf'),'--ple-gguf',str(models/'Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf'),'--expert-profile',str(ROOT/'terminal/data/expert-profile.bin'),'--expert-cache','auto','--resident-budget-gib',str(ram_budget),'--prefill','4096','--spec','2','--lookup-max-t','0','--suffix-draft','0','--short-read','0','--max-context','1049088','--kv','svd-int8','--kv-svd-budget','0.16','--kv-svd-balance','--rope-scaling','yarn','--rope-scale','4','--yarn-orig-ctx','262144','--pool-workers',str(pool_workers),'--vram-reserve-mib','512','--adapt-every','0']
if a.idx_int8:
    args.append('--idx-int8')
    print('QSA index: INT8 per completed block.',flush=True)
if a.kv_ssd is not None:
    cache_dir=Path(a.kv_ssd).expanduser().resolve() if a.kv_ssd else data/'kv-cache'
    pool=a.kv_svd_ssd_mib or 512
    cache_dir.mkdir(parents=True,exist_ok=True)
    args+=['--kv-svd-ssd',str(cache_dir),'--kv-svd-ssd-mib',str(pool)]
    if a.kv_svd_lens is not None:
        lens_sha='9f3ee32606aa04c558bfa66c386105fdf9dfb68a996c2fdc1f7459d424575fee'
        if a.kv_svd_lens:
            lens_file=Path(a.kv_svd_lens).expanduser().resolve()
            if not lens_file.is_file():raise SystemExit(f'--kv-svd-lens file not found: {lens_file}')
        else:
            lens_file=data/'lens/projection.bf16'
            if not lens_file.is_file() or hashlib.sha256(lens_file.read_bytes()).hexdigest()!=lens_sha:
                lens_file.parent.mkdir(parents=True,exist_ok=True)
                urls=('https://huggingface.co/lmxxf/Qwen3.8-Flash-Next-QSA-CrossLayer-Lens/resolve/main/projection.bf16',
                      'https://hf-mirror.com/lmxxf/Qwen3.8-Flash-Next-QSA-CrossLayer-Lens/resolve/main/projection.bf16')
                last_err=None
                for u in urls:
                    try:
                        print(f'Downloading QSA cross-layer lens from {u} ...',flush=True)
                        tmp=lens_file.with_suffix('.part')
                        with urllib.request.urlopen(u,timeout=60) as r:blob=r.read()
                        if hashlib.sha256(blob).hexdigest()!=lens_sha:raise ValueError('SHA-256 mismatch on downloaded projection.bf16')
                        tmp.write_bytes(blob);tmp.replace(lens_file);last_err=None;break
                    except Exception as e:last_err=e
                if last_err is not None:raise SystemExit(f'Failed to download projection.bf16: {last_err}')
        args+=['--kv-svd-lens',str(lens_file)]
        print(f'FlashKV enabled: {cache_dir}, {pool} MiB, 13 graphs, 4096-token swap, J-lens prefetch ({lens_file}).',flush=True)
    else:
        print(f'FlashKV enabled: {cache_dir}, {pool} MiB, 13 graphs, 4096-token swap, prediction off.',flush=True)
config=dict(exe=str(engine),args=args,cwd=str(ROOT),tokenizer=str(pack/'tokenizer'),model_name='qwen3.8-flash-next-svd-1m',log=str(STATE/'engine.log'),lib_dirs=([str(Path(probe_env['CUDA_PATH'])/'bin'),str(Path(probe_env['CUDA_PATH'])/'bin/x64')] if backend=='cuda' else [str(engine.parent/'rocm/bin')]) if WIN else (json.loads((STATE/'linux-libraries.json').read_text()) if (STATE/'linux-libraries.json').exists() else []),port=a.port,backend=backend,env={'STRATA_ROUTE_TAIL_SKIP':'0','STRATA_KVA':'0','STRATA_ROUTE_PRIOR':'0'})
if backend=='cuda':config['env']['STRATA_SVD_AUTO']='1'
config_file=STATE/'server.json';config_file.write_text(json.dumps(config,indent=2),encoding='utf-8')
print(f'Configuration ready. RAM expert budget: {ram_budget} GiB; input 1,048,576 + 512 response capacity.',flush=True)
if a.prepare_only:raise SystemExit(0)
ready_file=STATE/'service-ready.json'
ready_file.unlink(missing_ok=True)
server=[sys.executable,'-u',str(ROOT/'terminal/serve/server.py'),'--engine','strata','--config',str(config_file),'--port',str(a.port),'--ready-file',str(ready_file)]
if WIN:
    command=STATE/'serve.cmd';command.write_text('@echo off\nchcp 65001 >nul\nset "PYTHONUTF8=1"\nset "PYTHONIOENCODING=utf-8"\n'+subprocess.list2cmdline(server)+'\nexit /b %ERRORLEVEL%\n',encoding='utf-8')
    service_command=['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(campaign/'guarded-job.ps1'),'-CommandFile',str(command),'-OutputPrefix',str(STATE/'service'),'-AllowDesktopApps']
else:service_command=server
print('Starting model service; please wait for the ready message...',flush=True)
with (STATE/'service-launch.log').open('a',encoding='utf-8') as launch_log:
    options=dict(stdout=launch_log,stderr=subprocess.STDOUT)
    if WIN:options['creationflags']=subprocess.CREATE_NEW_PROCESS_GROUP
    service=subprocess.Popen(service_command,**options)
    try:
        deadline=time.monotonic()+600
        while True:
            if service.poll() is not None:raise RuntimeError(f'Service exited ({service.returncode}); see {STATE}/service*.txt and engine.log')
            try:
                if not ready_file.exists():raise OSError('API is not bound yet')
                with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/v1/models',timeout=2) as response:models_ready=json.load(response)
                if any(m.get('id')=='qwen3.8-flash-next-svd-1m' and m.get('status',{}).get('value')=='loaded' for m in models_ready.get('data',[])):break
            except (OSError,ValueError):pass
            if time.monotonic()>deadline:raise TimeoutError(f'Model startup timed out; see {STATE}/engine.log')
            time.sleep(1)
        print(f'READY / 服务已就绪\n浏览器: http://127.0.0.1:{a.port}\nOpenAI API: http://127.0.0.1:{a.port}/v1\nModel: qwen3.8-flash-next-svd-1m\nPress Ctrl+C to stop.',flush=True)
        code=service.wait()
        if code:raise RuntimeError(f'Service stopped ({code}); see {STATE}/service.guard-error.txt and engine.log')
    except KeyboardInterrupt:
        print('Stopping this service...',flush=True)
    finally:
        if service.poll() is None:
            if WIN:(STATE/'service.stop').write_text('stop',encoding='ascii')
            else:service.terminate()
            try:service.wait(timeout=30)
            except subprocess.TimeoutExpired:service.kill();service.wait()
