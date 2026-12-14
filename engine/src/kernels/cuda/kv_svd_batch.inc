#ifdef __HIPCC__
constexpr int PB=32;
#else
constexpr int PB=128;
#endif
constexpr int PR=144;
struct PromptWorkspace {
    __half *bk=nullptr,*bv=nullptr,*q=nullptr,*latent=nullptr,*work=nullptr;
    float *values=nullptr,*meta=nullptr,*scores=nullptr;
    int segments=0;
    int* host_count=nullptr;
} prompt_work;
void free_prompt_workspace(){auto& w=prompt_work;for(void* p:{(void*)w.bk,(void*)w.bv,(void*)w.q,(void*)w.latent,(void*)w.values,(void*)w.meta,(void*)w.scores})if(p)(void)hipFree(p);if(w.host_count)(void)hipHostFree(w.host_count);w=PromptWorkspace{};}
bool init_prompt_workspace(int segments,std::string& err){
    auto& w=prompt_work;if(w.q){if(w.segments<segments){err="SVD: prompt workspace cannot grow with live caches";return false;}return true;}
    w.segments=segments;size_t n=size_t(segments)*2*PB*12;
    bool ok=alloc(w.bk,size_t(segments)*2*PR*HD,err)&&alloc(w.bv,size_t(segments)*2*PR*HD,err)&&alloc(w.q,2*PB*12*HD,err)&&alloc(w.latent,2*n*PR,err)&&alloc(w.values,8*2*PB*12*HD,err)&&alloc(w.meta,(n+2*PB*12)*2,err)&&alloc(w.scores,PB*H*4096,err);
    if(ok)w.work=w.latent+n*PR;
    if(ok)ok=checked(hipHostMalloc((void**)&w.host_count,sizeof(int),hipHostMallocDefault),err);
    if(!ok)free_prompt_workspace();return ok;
}
__global__ void unpack_prompt_basis(SvdCache c,__half* bk,__half* bv,int segments){
    size_t i=size_t(blockIdx.x)*256+threadIdx.x,total=size_t(segments)*2*PR*HD;
    if(i>=total)return;int d=i%HD,r=i/HD%PR,group=i/(HD*PR)%2,seg=i/(HD*PR*2);float k=0,v=0;
    if(seg<*c.sealed_device&&r<c.rank){size_t bi=(size_t(seg)*c.rank+r)*D+group*HD+d;k=float(c.bk[bi])*__half2float(((__half*)c.sbk)[seg*c.rank+r]);v=float(c.bv[bi])*__half2float(((__half*)c.sbv)[seg*c.rank+r]);}
    bk[i]=__float2half(k);bv[((size_t(group)*segments+seg)*PR+r)*HD+d]=__float2half(v);
}
__global__ void pack_prompt_q(const float* q,__half* packed,int n){int i=blockIdx.x*256+threadIdx.x;if(i>=n*H*HD)return;int d=i%HD,h=i/HD%12,row=i/(HD*12)%n,group=i/(HD*12*n);packed[i]=__float2half(q[(size_t(row)*H+group*12+h)*HD+d]);}
__global__ void packed_float_half(const float* x,__half* y,size_t n){size_t i=size_t(blockIdx.x)*256+threadIdx.x;if(i<n)y[i]=__float2half(x[i]);}
bool prompt_gemm(hipblasHandle_t handle,bool transpose_a,int m,int n,int k,const __half* a,int lda,long long sa,const __half* b,int ldb,long long sb,void* out,int ldc,long long so,int batches,bool half_out=false){
    float one=1,zero=0;
#ifdef __HIPCC__
    return hipblasGemmStridedBatchedEx(handle,transpose_a?HIPBLAS_OP_T:HIPBLAS_OP_N,HIPBLAS_OP_N,m,n,k,&one,a,HIPBLAS_R_16F,lda,sa,b,HIPBLAS_R_16F,ldb,sb,&zero,out,half_out?HIPBLAS_R_16F:HIPBLAS_R_32F,ldc,so,batches,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT)==HIPBLAS_STATUS_SUCCESS;
#else
    return cublasGemmStridedBatchedEx(handle,transpose_a?CUBLAS_OP_T:CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&one,a,CUDA_R_16F,lda,sa,b,CUDA_R_16F,ldb,sb,&zero,out,half_out?CUDA_R_16F:CUDA_R_32F,ldc,so,batches,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP)==CUBLAS_STATUS_SUCCESS;
#endif
}
