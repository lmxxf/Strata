#ifndef __HIPCC__
namespace {
struct BatchSealWorkspace {
    float *gram=nullptr,*eval=nullptr;
    int* info=nullptr;
    void* work=nullptr;
    cusolverDnParams_t params=nullptr;
    size_t device_bytes=0,host_bytes=0;
    std::vector<unsigned char> host;
} batch_seal;
void free_batch_seal_workspace(){auto& w=batch_seal;for(void* p:{(void*)w.gram,(void*)w.eval,(void*)w.info,w.work})if(p)cudaFree(p);if(w.params)cusolverDnDestroyParams(w.params);w=BatchSealWorkspace{};}
bool init_batch_seal_workspace(std::string& err){
    auto& w=batch_seal;if(w.gram)return true;
    bool ok=alloc(w.gram,24*D*D,err)&&alloc(w.eval,24*D,err)&&alloc(w.info,24,err);
    if(ok&&cusolverDnCreateParams(&w.params)!=CUSOLVER_STATUS_SUCCESS){err="SVD: batch params failed";ok=false;}
    if(ok&&cusolverDnXsyevBatched_bufferSize(seal_work.solver,w.params,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,D,CUDA_R_32F,w.gram,D,CUDA_R_32F,w.eval,CUDA_R_32F,&w.device_bytes,&w.host_bytes,24)!=CUSOLVER_STATUS_SUCCESS){err="SVD: batch eig workspace failed";ok=false;}
    if(ok)ok=checked(cudaMalloc(&w.work,w.device_bytes),err);
    if(ok)w.host.resize(w.host_bytes);
    if(!ok)free_batch_seal_workspace();
    return ok;
}
}
#endif
bool svd_seal_many(SvdCache* const* caches,int count,void* stream,std::string& err){
    if(count<0){err="SVD: negative seal batch";return false;}
    if(!count)return true;
#ifdef __HIPCC__
    for(int i=0;i<count;++i)if(!svd_seal(*caches[i],stream,err))return false;
    return true;
#else
    if(count<2||count>12){for(int i=0;i<count;++i)if(!svd_seal(*caches[i],stream,err))return false;return true;}
    auto cs=(cudaStream_t)stream;auto& w=batch_seal;auto& s=seal_work;
    cublasSetStream(s.blas,cs);cusolverDnSetStream(s.solver,cs);
    for(int i=0;i<count;++i){auto& c=*caches[i];int rows=c.tail_rows;
        if(rows<=0||rows>S||c.sealed>=c.segments){err="SVD: invalid batched seal";return false;}
        if(rows<S){if(!checked(cudaMemsetAsync(c.tail_k+size_t(rows)*D,0,size_t(S-rows)*D*2,cs),err)||!checked(cudaMemsetAsync(c.tail_v+size_t(rows)*D,0,size_t(S-rows)*D*2,cs),err))return false;}
        for(int side=0;side<2;++side){const __half* x=(__half*)(side?c.tail_v:c.tail_k);float one=1,zero=0;
            if(cublasGemmEx(s.blas,CUBLAS_OP_N,CUBLAS_OP_T,D,D,S,&one,x,CUDA_R_16F,D,x,CUDA_R_16F,D,&zero,w.gram+size_t(i*2+side)*D*D,CUDA_R_32F,D,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP)!=CUBLAS_STATUS_SUCCESS){err="SVD: batch Gram failed";return false;}
        }
    }
    if(cusolverDnXsyevBatched(s.solver,w.params,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,D,CUDA_R_32F,w.gram,D,CUDA_R_32F,w.eval,CUDA_R_32F,w.work,w.device_bytes,w.host.empty()?nullptr:w.host.data(),w.host_bytes,w.info,count*2)!=CUSOLVER_STATUS_SUCCESS){err="SVD: batched eigensolver failed";return false;}
    for(int i=0;i<count;++i){auto& c=*caches[i];
        for(int side=0;side<2;++side){const __half* x=(__half*)(side?c.tail_v:c.tail_k);float* eval=w.eval+(i*2+side)*D;
            basis_kernel<<<(c.rank*D+255)/256,256,0,cs>>>(w.gram+size_t(i*2+side)*D*D,s.b,c.rank,D);
            float_to_half<<<(c.rank*D+255)/256,256,0,cs>>>(s.b,s.bh,c.rank*D);
            if(!half_gemm(s.blas,true,c.rank,S,D,s.bh,D,x,D,s.a,c.rank)){err="SVD: batch coordinate projection failed";return false;}
            if(balance_coordinates)balance_factors<<<(S*c.rank+255)/256,256,0,cs>>>(s.a,s.b,eval,c.rank,D);
            size_t ar=c.disk_layer>=0?0:coordinate_base(c.sealed,c.tail_start),br=size_t(c.sealed)*c.rank;
            int stored_rows=int(std::min<int64_t>(S,c.coordinate_rows-int64_t(ar)));
            quant_rows<<<stored_rows,256,0,cs>>>(s.a,(side?c.av:c.ak)+ar*c.rank,(__half*)(side?c.sav:c.sak)+ar,stored_rows,c.rank);
            quant_rows<<<c.rank,256,0,cs>>>(s.b,(side?c.bv:c.bk)+br*D,(__half*)(side?c.sbv:c.sbk)+br,c.rank,D);
        }
#ifdef STRATA_FLASH_WIN
        if(c.disk_layer>=0)flash::cache->seal(c,cs);
#endif
        c.tail_start+=c.tail_rows;++c.sealed;c.tail_rows=0;
        publish_seal<<<1,1,0,cs>>>(c.starts,c.sealed_device,c.sealed,c.tail_start,w.info+i*2);
    }
    return checked(cudaGetLastError(),err);
#endif
}
