$ErrorActionPreference='Stop'
$llvm='C:/Strata-Lab/Strata/.rocm-win/Lib/site-packages/_rocm_sdk_devel/lib/llvm/bin'
& "$llvm/clang-offload-bundler.exe" --type=o --unbundle --targets=hip-amdgcn-amd-amdhsa--gfx1201 --input=C:/Strata-Lab/svd-fast-results/hip-fatbin.bin --output=C:/Strata-Lab/svd-fast-results/hip-kernels.hsaco
& "$llvm/llvm-readelf.exe" --notes C:/Strata-Lab/svd-fast-results/hip-kernels.hsaco | Set-Content -Encoding UTF8 C:/Strata-Lab/svd-fast-results/hip-kernel-metadata.txt
