@echo off
setlocal
set "PATH=C:\Strata-Lab\Python;C:\Strata-Lab\Strata\.venv\Scripts;%PATH%"
call D:\DLSSNR-Lab\build-tools\VC\Auxiliary\Build\vcvars64.bat >nul
set "R=C:/Strata-Lab/Strata/.rocm-win/Lib/site-packages/_rocm_sdk_devel"
set "PATH=%R%/bin;%R%/lib/llvm/bin;%PATH%"
cmake -G Ninja -S C:/Strata-Lab/Strata-svd/experiments/svd-fast/hip-test -B C:/Strata-Lab/build-svd-fast-kernel -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1201 "-DCMAKE_CXX_COMPILER=%R%/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER=%R%/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%R%" "-DCMAKE_PREFIX_PATH=%R%" "-DCMAKE_HIP_FLAGS=--rocm-path=%R% --rocm-device-lib-path=%R%/lib/llvm/amdgcn/bitcode" || exit /b 1
cmake --build C:/Strata-Lab/build-svd-fast-kernel -j 2
if errorlevel 1 exit /b 1
set "PATH=C:\Strata-Lab\build-svd\rocm\bin;%PATH%"
C:\Strata-Lab\build-svd-fast-kernel\svd-test.exe balance
exit /b %ERRORLEVEL%
