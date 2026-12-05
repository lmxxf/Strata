$ErrorActionPreference='Stop'
$llvm='C:/Strata-Lab/Strata/.rocm-win/Lib/site-packages/_rocm_sdk_devel/lib/llvm/bin'
$obj='C:/Strata-Lab/build-svd/CMakeFiles/strata_kernels.dir/src/kernels/cuda/kv_svd.hip.obj'
& "$llvm/llvm-objcopy.exe" '--dump-section=.hip_fatbin=C:/Strata-Lab/svd-fast-results/hip-fatbin.bin' $obj
& "$llvm/clang-offload-bundler.exe" --type=o --list --input=C:/Strata-Lab/svd-fast-results/hip-fatbin.bin
