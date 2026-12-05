"""One-time source migration; kept as provenance for the shared workspace change."""
from pathlib import Path
p=Path('engine/src/kernels/cuda/kv_svd_impl.inc');s=p.read_text()
s=s.replace('int cache_users=0;', '''int cache_users=0;
// Layers execute serially on the engine stream. Allocate once before expert-cache
// sizing; no allocator or handle lifetime operations occur at a seal boundary.
struct SealWorkspace {
    hipblasHandle_t blas=nullptr;
    hipsolverHandle_t solver=nullptr;
    float *gram=nullptr,*eval=nullptr,*b=nullptr,*a=nullptr,*work=nullptr;
    __half* bh=nullptr;
    int* info=nullptr;
    int lwork=0;
} seal_work;
void free_seal_workspace(){
    auto& w=seal_work;
    for(void* p:{(void*)w.gram,(void*)w.eval,(void*)w.b,(void*)w.a,(void*)w.work,(void*)w.bh,(void*)w.info})if(p)hipFree(p);
    if(w.blas)hipblasDestroy(w.blas);
    if(w.solver)hipsolverDestroy(w.solver);
    w=SealWorkspace{};
}''')
mark='__global__ void append_kernel'
pos=s.index(mark)
s=s[:pos]+'''bool init_seal_workspace(std::string& err){
    auto& w=seal_work;
    if(w.blas)return true;
    if(hipblasCreate(&w.blas)!=HIPBLAS_STATUS_SUCCESS||hipsolverCreate(&w.solver)!=HIPSOLVER_STATUS_SUCCESS){err="SVD: handle creation failed";free_seal_workspace();return false;}
    bool ok=alloc(w.gram,D*D,err)&&alloc(w.eval,D,err)&&alloc(w.b,256*D,err)&&alloc(w.bh,256*D,err)&&alloc(w.a,S*256,err)&&alloc(w.info,2,err);
    if(ok&&hipsolverSsyevd_bufferSize(w.solver,HIPSOLVER_EIG_MODE_VECTOR,HIPSOLVER_FILL_MODE_UPPER,D,w.gram,D,w.eval,&w.lwork)!=HIPSOLVER_STATUS_SUCCESS){err="SVD: workspace query failed";ok=false;}
    if(ok)ok=alloc(w.work,w.lwork,err);
    if(!ok)free_seal_workspace();
    return ok;
}
bool half_gemm(hipblasHandle_t blas,bool transpose_a,int m,int n,int k,const __half* a,int lda,const __half* b,int ldb,float* c,int ldc){
    float one=1,zero=0;
#ifdef __HIPCC__
    return hipblasGemmEx(blas,transpose_a?HIPBLAS_OP_T:HIPBLAS_OP_N,HIPBLAS_OP_N,m,n,k,&one,a,HIPBLAS_R_16F,lda,b,HIPBLAS_R_16F,ldb,&zero,c,HIPBLAS_R_32F,ldc,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT)==HIPBLAS_STATUS_SUCCESS;
#else
    return cublasGemmEx(blas,transpose_a?CUBLAS_OP_T:CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&one,a,CUDA_R_16F,lda,b,CUDA_R_16F,ldb,&zero,c,CUDA_R_32F,ldc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP)==CUBLAS_STATUS_SUCCESS;
#endif
}
__global__ void float_to_half(const float* x,__half* y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=__float2half(x[i]);}
__global__ void publish_seal(int* starts,int* sealed,int index,int next){if(threadIdx.x==0){starts[index]=next;*sealed=index;}}
''' +s[pos:]
s=s.replace('c.rank=svd_rank(fraction);', 'if(!init_seal_workspace(err))return false;\n    c.rank=svd_rank(fraction);')
s=s.replace('shared_attention_size=0;}','shared_attention_size=0;free_seal_workspace();}')
start=s.index('    // Workspace lifetime')
end=s.index('    return ok;\n}',start)
s=s[:start]+'''    auto& w=seal_work;
    hipblasSetStream(w.blas,cs);hipsolverSetStream(w.solver,cs);
    for(int side=0;side<2;++side){
        const __half* x=(__half*)(side?c.tail_v:c.tail_k);
        float one=1,zero=0;
        // X row-major [S,D] is X^T column-major [D,S]. Half inputs,
        // FP32 accumulation: no conversion of the 4096x512 input to float.
#ifdef __HIPCC__
        auto status=hipblasGemmEx(w.blas,HIPBLAS_OP_N,HIPBLAS_OP_T,D,D,S,&one,x,HIPBLAS_R_16F,D,x,HIPBLAS_R_16F,D,&zero,w.gram,HIPBLAS_R_32F,D,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT);
#else
        auto status=cublasGemmEx(w.blas,CUBLAS_OP_N,CUBLAS_OP_T,D,D,S,&one,x,CUDA_R_16F,D,x,CUDA_R_16F,D,&zero,w.gram,CUDA_R_32F,D,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#endif
        if(status!=HIPBLAS_STATUS_SUCCESS){err="SVD: half Gram failed";return false;}
        if(hipsolverSsyevd(w.solver,HIPSOLVER_EIG_MODE_VECTOR,HIPSOLVER_FILL_MODE_UPPER,D,w.gram,D,w.eval,w.work,w.lwork,w.info+side)!=HIPSOLVER_STATUS_SUCCESS){err="SVD: eigensolver failed";return false;}
        basis_kernel<<<(c.rank*D+255)/256,256,0,cs>>>(w.gram,w.b,c.rank);
        float_to_half<<<(c.rank*D+255)/256,256,0,cs>>>(w.b,w.bh,c.rank*D);
        if(!half_gemm(w.blas,true,c.rank,S,D,w.bh,D,x,D,w.a,c.rank)){err="SVD: half projection failed";return false;}
        if(balance_coordinates)balance_factors<<<(S*c.rank+255)/256,256,0,cs>>>(w.a,w.b,w.eval,c.rank);
        size_t ar=size_t(c.sealed)*S,br=size_t(c.sealed)*c.rank;
        quant_rows<<<S,256,0,cs>>>(w.a,(side?c.av:c.ak)+ar*c.rank,(__half*)(side?c.sav:c.sak)+ar,S,c.rank);
        quant_rows<<<c.rank,256,0,cs>>>(w.b,(side?c.bv:c.bk)+br*D,(__half*)(side?c.sbv:c.sbk)+br,c.rank,D);
    }
    // One convergence check for both sides; publish only after success. The two
    // immutable boundary integers are written by a stream-ordered kernel.
    int info[2]={-1,-1};
    bool ok=checked(hipMemcpyAsync(info,w.info,sizeof(info),hipMemcpyDeviceToHost,cs),err)&&checked(hipStreamSynchronize(cs),err);
    if(ok&&(info[0]||info[1])){err="SVD: eigensolver did not converge";ok=false;}
    if(ok){c.tail_start+=rows;++c.sealed;c.tail_rows=0;publish_seal<<<1,1,0,cs>>>(c.starts,c.sealed_device,c.sealed,c.tail_start);ok=checked(hipGetLastError(),err);}
''' +s[end:]
p.write_text(s)
