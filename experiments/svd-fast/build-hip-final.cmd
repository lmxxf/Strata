@echo off
set "PATH=C:\Strata-Lab\Python;C:\Strata-Lab\Strata\.venv\Scripts;%PATH%"
set "STRATA_HIP_ARCHS=gfx1201"
set "ROCM_VENV=C:\Strata-Lab\Strata\.rocm-win"
set "STRATA_ROCM_KEEP=1"
set "STRATA_NO_VISION=1"
set "STRATA_NO_SPLIT=1"
set "CMAKE_BUILD_PARALLEL_LEVEL=6"
set "STRATA_CMAKE_EXTRA=-DSTRATA_ENABLE_SVD_INT8=ON -DSTRATA_SVD_SEGMENT=4096"
set "BUILD_DIR=C:\Strata-Lab\build-svd"
set "DIST_DIR=C:\Strata-Lab\dist-svd"
cd /d C:\Strata-Lab\Strata-svd
call terminal\tools\hip\build_windows.bat
set "RC=%ERRORLEVEL%"
echo %RC% > C:\Strata-Lab\svd-build-exit.txt
exit /b %RC%
