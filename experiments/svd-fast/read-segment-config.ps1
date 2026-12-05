Select-String -Path C:/Strata-Lab/svd-fast-results/segment16384/svd-1m-yarn/stderr.txt -Pattern 'SVD|expert cache .*slots|CPU share rule' | Select-Object -First 18
Select-String -Path C:/Strata-Lab/build-svd-seg16384/build.ninja -Pattern 'STRATA_SVD_SEGMENT' | Select-Object -First 3
