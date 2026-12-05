"""Find a Windows CUDA/MSVC toolchain without changing drivers or global PATH."""
from pathlib import Path
import os,shutil,subprocess,sys

def environment():
    env=os.environ.copy();lab=Path('C:/Strata-Lab')
    nvcc=shutil.which('nvcc')
    cuda=Path(env.get('CUDA_PATH') or (str(Path(nvcc).parent.parent) if nvcc else str(lab/'cuda')))
    if not (cuda/'bin/nvcc.exe').exists():
        kits=sorted(Path('C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA').glob('v*'),reverse=True)
        if kits:cuda=kits[0]
    if not (cuda/'bin/nvcc.exe').exists():raise RuntimeError('CUDA Toolkit nvcc.exe not found. Install CUDA or set CUDA_PATH.')
    env['CUDA_PATH']=str(cuda);env['CUDACXX']=str(cuda/'bin/nvcc.exe')
    if not shutil.which('cl'):
        vswhere=Path(os.environ.get('ProgramFiles(x86)','C:/Program Files (x86)'))/'Microsoft Visual Studio/Installer/vswhere.exe'
        vs=subprocess.check_output([str(vswhere),'-latest','-products','*','-requires','Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath'],text=True).strip() if vswhere.exists() else ''
        if vs:
            command=f'"{vs}/VC/Auxiliary/Build/vcvars64.bat" >nul && set'
            output=subprocess.check_output(['cmd','/d','/s','/c',command],text=True,errors='replace')
            for line in output.splitlines():
                if '=' in line:
                    k,v=line.split('=',1);env[k.upper()]=v
        else:
            versions=sorted((lab/'msvc/VC/Tools/MSVC').glob('*'),reverse=True)
            sdks=sorted((lab/'winsdk/Include').glob('*'),reverse=True)
            if not versions or not sdks:raise RuntimeError('MSVC x64 and Windows SDK not found. Run from a VS x64 developer terminal.')
            vc=versions[0];sdk=sdks[0].name
            env['PATH']=str(vc/'bin/Hostx64/x64')+';'+str(lab/f'winsdk/bin/{sdk}/x64')+';'+env.get('PATH','')
            env['INCLUDE']=';'.join(map(str,[vc/'include',*[lab/f'winsdk/Include/{sdk}/{x}' for x in ['ucrt','shared','um','winrt','cppwinrt']]]))
            env['LIB']=';'.join(map(str,[vc/'lib/x64',lab/f'winsdk/Lib/{sdk}/ucrt/x64',lab/f'winsdk/Lib/{sdk}/um/x64']))
            env['VCToolsInstallDir']=str(vc)+'\\';env['WindowsSdkDir']=str(lab/'winsdk')+'\\'
    env['PATH']=str(Path(sys.executable).parent)+';'+str(Path(sys.executable).parent/'Scripts')+';'+str(cuda/'bin')+';'+str(cuda/'bin/x64')+';'+env.get('PATH','')
    return env

def build(root,build_dir,jobs=4,svd=True,segment=4096):
    env=environment()
    capability=subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'],text=True).splitlines()[0].strip().replace('.','')
    cmake=shutil.which('cmake',path=env['PATH'])
    if not cmake:raise RuntimeError('CMake not found in the build environment')
    args=[cmake,'-G','Ninja','-S',str(root/'engine'),'-B',str(build_dir),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_FLAGS=--use-local-env','-DSTRATA_ENABLE_CUDA=ON','-DSTRATA_ENABLE_HIP=OFF',f'-DCMAKE_CUDA_ARCHITECTURES={capability}',f'-DSTRATA_ENABLE_SVD_INT8={"ON" if svd else "OFF"}',f'-DSTRATA_SVD_SEGMENT={segment}','-DSTRATA_BUILD_TESTS=OFF','-DSTRATA_BUILD_SPLIT=OFF']
    subprocess.run(args,env=env,check=True)
    subprocess.run([cmake,'--build',str(build_dir),'--target','strata','strata-device','-j',str(jobs)],env=env,check=True)
    return build_dir/'strata.exe'
