#if defined(_WIN32)
#define STRATA_FLASH_WIN
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <intrin.h>
#include "flash_io.hpp"
#endif
// Shared opt-in implementation. The indexer is deliberately outside this module.
#include "strata/kernels/kv_svd.hpp"
#include "strata/kernels/qsa.hpp"
#include "kv_svd_backend.cuh"
#include "kv_svd_mma.cuh"
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdlib>
#include <cstdio>

namespace strata::kernels {
#include "flash_kv.inc"
#include "idx_int8.inc"
static double configured_budget=0;
static bool balance_coordinates=false;
void svd_set_balance(bool enabled){balance_coordinates=enabled;}
void svd_set_budget(double f){configured_budget=f;}
double svd_budget(){return configured_budget;}
namespace {
constexpr int D=512, S=kSvdChunk, H=24, HD=256;
__host__ __device__ inline size_t coordinate_base(int segment,int start){return S>4096?size_t(start):size_t(segment)*S;}
float* shared_attention_scratch=nullptr;
size_t shared_attention_size=0;
int cache_users=0;
#ifndef __HIPCC__
bool init_batch_seal_workspace(std::string& err);
void free_batch_seal_workspace();
#endif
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
    for(void* p:{(void*)w.gram,(void*)w.eval,(void*)w.b,(void*)w.a,(void*)w.work,(void*)w.bh,(void*)w.info})if(p)(void)hipFree(p);
    if(w.blas)hipblasDestroy(w.blas);
    if(w.solver)hipsolverDestroy(w.solver);
    w=SealWorkspace{};
}
bool checked(hipError_t e, std::string& err) {
    if(e==hipSuccess) return true;
    err=std::string("SVD GPU: ")+hipGetErrorString(e); return false;
}
template<class T> bool alloc(T*& p, size_t n, std::string& err) {
    return checked(hipMalloc(reinterpret_cast<void**>(&p), n*sizeof(T)),err);
}
bool init_seal_workspace(int /*rank*/,std::string& err){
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
__global__ void publish_seal(int* starts,int* sealed,int index,int next,const int* info){if(threadIdx.x==0){
    // Solver errors are fatal device errors, observed by the engine's existing
    // stream barrier and the explicit SEAL completion barrier. Never publish a
    // failed factorization or silently continue with invalid factors.
    if(info[0]||info[1]){
#ifdef __HIPCC__
        __builtin_trap();
#else
        asm("trap;");
#endif
        return;
    }starts[index]=next;*sealed=index;
}}
#include "kv_svd_batch.inc"
__global__ void append_kernel(const float* x, __half* y, int n, int offset) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*D) y[offset*D+i]=__float2half(x[i]);
}
__global__ void to_float(const __half* x,float* y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=__half2float(x[i]);
}
// eigensolver columns are ascending eigenvectors. B is row-major, descending.
__global__ void basis_kernel(const float* eigen,float* b,int rank,int eigen_count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rank*D) b[i]=eigen[(eigen_count-1-i/D)*D+i%D];
}
// Move singular values from coordinate columns to basis rows before row-wise
// quantization: (U Sigma) V^T == U (Sigma V^T). No change to the retained subspace.
__global__ void balance_factors(float* a,float* b,const float* eigenvalues,int rank,int eigen_count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float floor=fmaxf(1e-8f,fmaxf(eigenvalues[eigen_count-1],0.f)*1e-6f);
    if(i<S*rank){int r=i%rank;float gain=sqrtf(fmaxf(eigenvalues[eigen_count-1-r],floor));a[i]/=gain;}
    if(i<rank*D){int r=i/D;float gain=sqrtf(fmaxf(eigenvalues[eigen_count-1-r],floor));b[i]*=gain;}
}
__global__ void quant_rows(const float* x,int8_t* q,__half* scales,int /*rows*/,int cols) {
    int row=blockIdx.x, t=threadIdx.x;
    __shared__ float reduce[256];
    float m=0;
    for(int c=t;c<cols;c+=256) m=fmaxf(m,fabsf(x[row*cols+c]));
    reduce[t]=m; __syncthreads();
    for(int stride=128;stride;stride/=2) {if(t<stride) reduce[t]=fmaxf(reduce[t],reduce[t+stride]);__syncthreads();}
    float scale=__half2float(__float2half(fmaxf(reduce[0]/127.f,0x1p-14f)));
    if(t==0) scales[row]=__float2half(scale);
    for(int c=t;c<cols;c+=256) q[row*cols+c]=(int8_t)fmaxf(-127.f,fminf(127.f,nearbyintf(x[row*cols+c]/scale)));
}
}

bool svd_cache_init(SvdCache& c,int64_t cells,double fraction,std::string& err) {
    if(!std::isfinite(fraction)||fraction<.0625||fraction>.25||cells<=0) {err="SVD: invalid budget/capacity";return false;}
    if(!init_seal_workspace(svd_rank(fraction),err))return false;
    #ifndef __HIPCC__
    if(!init_batch_seal_workspace(err))return false;
    #endif
    c.rank=svd_rank(fraction); c.segments=int((cells+S-1)/S);
    c.coordinate_rows=int64_t(c.segments)*S;
    if(S>4096){
        c.coordinate_rows=cells;
        const int max_bases=int(std::floor(double(cells)*(2*fraction*D-c.rank-2)/(c.rank*(D+2))));
        if(max_bases<c.segments){err="SVD: context too short for the fixed-rank budget";return false;}
        c.segments=std::min(c.segments+1,max_bases); // room for a strict partial document boundary
        if(double(svd_capacity_bytes(c))>fraction*4*double(cells)*D){err="SVD: packed cache exceeds budget";return false;}
    }
    if(c.rank==143&&!init_prompt_workspace(c.segments,err))return false;
    size_t ar=size_t(c.coordinate_rows), br=size_t(c.segments)*c.rank;
#ifdef STRATA_FLASH_WIN
    if(!svd_disk.empty()){
        if(S!=4096 || c.rank!=143 || svd_pool_mib*256<c.segments*342){
            err="FlashKV: require S=4096 r=143 and enough pool for one layer";return false;
        }
        if(!flash::cache)flash::cache=new flash::Cache(c.segments);
        auto& f=*flash::cache;
        if(f.users>=12 || c.segments*342!=f.stride){err="FlashKV needs equal single-session caches";return false;}
        c.disk_layer=f.users++; ar=S;
    }
#endif
    bool ok=alloc(c.ak,ar*c.rank,err)&&alloc(c.av,ar*c.rank,err)&&
        alloc(c.bk,br*D,err)&&alloc(c.bv,br*D,err)&&
        alloc(c.sak,ar,err)&&alloc(c.sav,ar,err)&&
        alloc(c.sbk,br,err)&&alloc(c.sbv,br,err)&&
        alloc(c.tail_k,S*D,err)&&alloc(c.tail_v,S*D,err);
    if(ok) {
        ok=alloc(c.sealed_device,1,err)&&alloc(c.starts,c.segments+2,err);
        size_t need=std::max(size_t(8)*H*(c.segments+1)*(HD+2),size_t(PB)*H*(HD+2));
        if(idx_int8){
            size_t prev=need;
            need=std::max(need,size_t(cells/4+2)*128);
            if(!cache_users)fprintf(stderr,"IDX8 rows=%lld layers=12 packed_bytes=%llu scratch_extra=%llu\n",
                (long long)(cells/4+2),(unsigned long long)(cells/4+2)*132*12,(unsigned long long)(need-prev)*4);
        }
        if(shared_attention_scratch && need>shared_attention_size) {err="SVD: scratch capacity cannot grow with live caches";ok=false;}
        if(ok&&!shared_attention_scratch){ok=alloc(shared_attention_scratch,need,err);shared_attention_size=need;}
        if(ok){c.attention_scratch=shared_attention_scratch;++cache_users;svd_cache_reset(c);}
    }
    if(!ok) svd_cache_free(c);
    return ok;
}
void svd_cache_free(SvdCache& c) {
#ifdef STRATA_FLASH_WIN
    if(c.disk_layer>=0 && !--flash::cache->users){delete flash::cache;flash::cache=nullptr;}
#endif
    for(void* p:{(void*)c.ak,(void*)c.av,(void*)c.bk,(void*)c.bv,(void*)c.sak,(void*)c.sav,(void*)c.sbk,(void*)c.sbv,(void*)c.tail_k,(void*)c.tail_v,(void*)c.sealed_device,(void*)c.starts})
        if(p) (void)hipFree(p);
    if(c.attention_scratch && --cache_users==0){(void)hipFree(shared_attention_scratch);shared_attention_scratch=nullptr;shared_attention_size=0;free_seal_workspace();free_prompt_workspace();
#ifndef __HIPCC__
free_batch_seal_workspace();
#endif
}
    c=SvdCache{};
}
void svd_cache_reset(SvdCache& c) {
#ifdef STRATA_FLASH_WIN
    if(c.disk_layer>=0){auto& f=*flash::cache; f.wait();f.pred.clear();}
#endif
    c.sealed=0;c.tail_rows=0;c.tail_start=0;if(c.starts)(void)hipMemset(c.starts,0,(c.segments+2)*sizeof(int));if(c.sealed_device)(void)hipMemset(c.sealed_device,0,sizeof(int));}
__global__ void append_step_kernel(const float* k,const float* v,__half* tk,__half* tv,const int32_t* steps,const int* starts,const int* sealed){
    int d=blockIdx.x*blockDim.x+threadIdx.x;
    int offset=(steps[kStepPos]-starts[*sealed])*D;
    if(d<D){tk[offset+d]=__float2half(k[d]);tv[offset+d]=__float2half(v[d]);}
}
void svd_append_step(const SvdCache& c,const float* k,const float* v,const int32_t* steps,void* stream){
    append_step_kernel<<<2,256,0,(hipStream_t)stream>>>(k,v,(__half*)c.tail_k,(__half*)c.tail_v,steps,c.starts,c.sealed_device);
}
bool svd_append(SvdCache& c,const float* k,const float* v,int rows,void* stream,std::string& err) {
    if(rows<0||rows+c.tail_rows>S||c.sealed>c.segments||(S>4096&&c.tail_start+c.tail_rows+rows>c.coordinate_rows)) {err="SVD: append crosses unsealed boundary/capacity";return false;}
    if(!rows) return true;
    auto cs=(hipStream_t)stream;
    append_kernel<<<(rows*D+255)/256,256,0,cs>>>(k,(__half*)c.tail_k,rows,c.tail_rows);
    append_kernel<<<(rows*D+255)/256,256,0,cs>>>(v,(__half*)c.tail_v,rows,c.tail_rows);
    if(!checked(hipGetLastError(),err))return false;
    c.tail_rows+=rows;return true;
}

bool svd_seal(SvdCache& c,void* stream,std::string& err) {
    if(c.tail_rows<=0||c.tail_rows>S||c.sealed>=c.segments) {err="SVD: invalid seal length/capacity";return false;}
    const int rows=c.tail_rows;
    if(rows<S){
        if(!checked(hipMemsetAsync(c.tail_k+size_t(rows)*D,0,size_t(S-rows)*D*2,(hipStream_t)stream),err)||
           !checked(hipMemsetAsync(c.tail_v+size_t(rows)*D,0,size_t(S-rows)*D*2,(hipStream_t)stream),err))return false;
    }
    auto cs=(hipStream_t)stream;
    auto& w=seal_work;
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
        basis_kernel<<<(c.rank*D+255)/256,256,0,cs>>>(w.gram,w.b,c.rank,D);
        float_to_half<<<(c.rank*D+255)/256,256,0,cs>>>(w.b,w.bh,c.rank*D);
        if(!half_gemm(w.blas,true,c.rank,S,D,w.bh,D,x,D,w.a,c.rank)){err="SVD: half projection failed";return false;}
        if(balance_coordinates)balance_factors<<<(S*c.rank+255)/256,256,0,cs>>>(w.a,w.b,w.eval,c.rank,D);
        size_t ar=c.disk_layer>=0?0:coordinate_base(c.sealed,c.tail_start),br=size_t(c.sealed)*c.rank;
        int stored_rows=int(std::min<int64_t>(S,c.coordinate_rows-int64_t(ar)));
        quant_rows<<<stored_rows,256,0,cs>>>(w.a,(side?c.av:c.ak)+ar*c.rank,(__half*)(side?c.sav:c.sak)+ar,stored_rows,c.rank);
        quant_rows<<<c.rank,256,0,cs>>>(w.b,(side?c.bv:c.bk)+br*D,(__half*)(side?c.sbv:c.sbk)+br,c.rank,D);
    }
    // Stream-ordered convergence validation avoids a per-layer host round trip.
    // Workspace reuse on this same serial stream cannot race this publication.
#ifdef STRATA_FLASH_WIN
    if(c.disk_layer>=0)flash::cache->seal(c,cs);
#endif
    c.tail_start+=rows;++c.sealed;c.tail_rows=0;
    publish_seal<<<1,1,0,cs>>>(c.starts,c.sealed_device,c.sealed,c.tail_start,w.info);
    bool ok=checked(hipGetLastError(),err);
    return ok;
}
#include "kv_svd_seal_batch.inc"
} // namespace strata::kernels

namespace strata::kernels {
namespace {
__device__ int lower_bound_id(const int32_t* ids,int n,int value) {
    int l=0,r=n;
    while(l<r){int m=(l+r)/2;if(ids[m]<value)l=m+1;else r=m;}return l;
}
#include "kv_svd_prompt.inc"
// One CTA per (query head, immutable segment). Only latent coordinates are read
// for sealed tokens; the 256-wide result is reconstructed ONCE per segment/head.
template<bool TailOnly=false>
__global__ void segment_attention(SvdCache c,const float* q,const int32_t* ids,
                                 const int32_t* steps,int cap,float* partial) {
    int head=blockIdx.x,seg=TailOnly?*c.sealed_device:int(blockIdx.y),row=blockIdx.z,t=threadIdx.x;
    int sealed=*c.sealed_device;
    if(seg>sealed)return;
    int start=c.starts[seg],end=seg<sealed?c.starts[seg+1]:start+S;
    int count=steps[row*kStepCount+kStepWidth];
    const int32_t* selected=ids+size_t(row)*cap;
    int lo=lower_bound_id(selected,count,start);
    int hi=lower_bound_id(selected,count,end);
    float* result=partial+(TailOnly?(size_t(row)*H+head):((size_t(row)*H+head)*(c.segments+1)+seg))*(HD+2);
    if(lo==hi){if(t==0){result[HD]=-INFINITY;result[HD+1]=0;}result[t]=0;return;}
    __shared__ float query[HD],latent_q[256],latent_v[256],red[256];
    // QSA's maximum selected width is the top-k budget plus exact microblock tail.
    __shared__ float prob[4096];
    query[t]=q[(size_t(row)*H+head)*HD+t];__syncthreads();
    int group=head/12;
    bool tail=seg==sealed;
    if(!tail&&t<c.rank){
        float dot=0;
        size_t basis=(size_t(seg)*c.rank+t)*D+group*HD;
        for(int d=0;d<HD;++d)dot+=query[d]*float(c.bk[basis+d]);
        latent_q[t]=dot*__half2float(((__half*)c.sbk)[seg*c.rank+t]);
    }
    __syncthreads();
    float maximum=-INFINITY;
    for(int j=lo+t;j<hi;j+=256){
        int token=selected[j],local=token-start;
        size_t coord=coordinate_base(seg,start)+local;
        float score=0;
        if(tail){for(int d=0;d<HD;++d)score+=query[d]*__half2float(((__half*)c.tail_k)[local*D+group*HD+d]);}
        else {for(int r=0;r<c.rank;++r)score+=latent_q[r]*float(c.ak[resident_row(c,coord)*c.rank+r]);score*=__half2float(((__half*)c.sak)[resident_row(c,coord)]);}
        score*=.0625f; // 1/sqrt(256), never 1/sqrt(rank).
        prob[j-lo]=score;maximum=fmaxf(maximum,score);
    }
    red[t]=maximum;__syncthreads();
    for(int d=128;d;d/=2){if(t<d)red[t]=fmaxf(red[t],red[t+d]);__syncthreads();}
    maximum=red[0];float mass=0;
    for(int j=lo+t;j<hi;j+=256){float p=expf(prob[j-lo]-maximum);prob[j-lo]=p;mass+=p;}
    red[t]=mass;__syncthreads();
    for(int d=128;d;d/=2){if(t<d)red[t]+=red[t+d];__syncthreads();}
    if(t==0){result[HD]=maximum;result[HD+1]=red[0];}
    if(!tail){
        if(t<c.rank){float value=0;for(int j=lo;j<hi;++j){size_t coord=coordinate_base(seg,start)+selected[j]-start;value+=prob[j-lo]*float(c.av[resident_row(c,coord)*c.rank+t])*__half2float(((__half*)c.sav)[resident_row(c,coord)]);}latent_v[t]=value;}
        __syncthreads();
        float value=0;
        for(int r=0;r<c.rank;++r)value+=latent_v[r]*float(c.bv[(size_t(seg)*c.rank+r)*D+group*HD+t])*__half2float(((__half*)c.sbv)[seg*c.rank+r]);
        result[t]=value;
    }else{
        float value=0;for(int j=lo;j<hi;++j)value+=prob[j-lo]*__half2float(((__half*)c.tail_v)[(selected[j]-start)*D+group*HD+t]);
        result[t]=value;
    }
}
#include "kv_svd_latent.inc"
#include "kv_svd_prob.inc"
#include "kv_svd_pairs.inc"
__global__ void merge_segments(const float* partial,float* out,int segments,const int* sealed) {
    int head=blockIdx.x,row=blockIdx.y,t=threadIdx.x;
    const float* base=partial+(size_t(row)*H+head)*segments*(HD+2);
    float maximum=-INFINITY;
    for(int s=0;s<=*sealed;++s) maximum=fmaxf(maximum,base[s*(HD+2)+HD]);
    float value=0,mass=0;
    for(int s=0;s<=*sealed;++s){const float* p=base+s*(HD+2);float weight=p[HD+1]>0?expf(p[HD]-maximum):0;value+=weight*p[t];mass+=weight*p[HD+1];}
    out[(size_t(row)*H+head)*HD+t]=mass>0?value/mass:0;
}
}
bool svd_attend(const SvdCache& source,const float* q,const int32_t* ids,const int32_t* steps,
                int cap,int queries,float* out,void* stream,std::string& err) {
    auto c=source;

    if(cap>4096||c.rank>256||queries<1){err="SVD: unsupported attention shape";return false;}
    hipStreamCaptureStatus capture_status;
    if(!checked(hipStreamIsCapturing((hipStream_t)stream,&capture_status),err))return false;
#ifdef STRATA_FLASH_WIN
    if(c.disk_layer>=0){
        if(capture_status!=hipStreamCaptureStatusNone){
            if(!svd_piecewise||queries!=1){err="FlashKV: invalid capture";return false;}
            flash::cache->upload(c);
        }else if(flash::cache->loan){
            flash::cache->full_prompt(c,ids,steps,cap,queries,(hipStream_t)stream);
        }else flash::cache->resolve(c,ids,steps,cap,queries,(hipStream_t)stream);
    }
#endif
    bool auto_plan=std::getenv("STRATA_SVD_AUTO")!=nullptr;
    bool plan_stats=std::getenv("STRATA_SVD_PLAN_STATS")!=nullptr;
    bool sample_request=auto_plan||(plan_stats&&(c.sealed%64==63||c.sealed==16));
    bool use_sparse=std::getenv("STRATA_SVD_SPARSE")!=nullptr,sampled=false;
    if(queries>16&&c.rank==143&&sample_request&&c.sealed>=16&&capture_status==hipStreamCaptureStatusNone){
        auto& w=prompt_work;auto cs=(hipStream_t)stream;int n=std::min(PB/2,queries);auto* meta=(int*)w.meta;
        if(!checked(hipMemsetAsync(meta,0,sizeof(int),cs),err))return false;
        make_sparse_pairs<<<1,PB/2,0,cs>>>(c,ids,steps,cap,n,(int4*)w.scores,(int4*)w.values,meta);
        if(!checked(hipMemcpyAsync(w.host_count,meta,sizeof(int),hipMemcpyDeviceToHost,cs),err)||!checked(hipStreamSynchronize(cs),err))return false;
        float mean=float(*w.host_count)/n;if(auto_plan)use_sparse=mean<=8.f&&mean*4.f<=c.sealed+1;sampled=true;
        if(std::getenv("STRATA_SVD_PLAN_STATS")&&(c.sealed%64==63||c.sealed==16))std::fprintf(stderr,"SVD_PLAN sealed=%d sample=%d mean_pairs=%.3f plan=%s\n",c.sealed,n,mean,use_sparse?"sparse":"two_pass");
    }
    if(queries>16&&c.rank==143&&use_sparse){
        auto cs=(hipStream_t)stream;auto& w=prompt_work;
        const int chunk=std::min(PB/2,int(size_t(PB)*c.segments*PR/((c.segments+1)*(HD+2))));
        for(int first=0;first<queries;first+=chunk){int n=std::min(chunk,queries-first);
            auto* meta=(int*)w.meta;auto* temp=(int4*)w.scores;auto* pairs=(int4*)w.values;auto* partial=(float*)w.latent;
            if(first!=0||!sampled||n!=std::min(PB/2,queries)){if(!checked(hipMemsetAsync(meta,0,sizeof(int),cs),err))return false;
                make_sparse_pairs<<<1,chunk,0,cs>>>(c,ids+size_t(first)*cap,steps+first*kStepCount,cap,n,temp,pairs,meta);}

            sparse_pair_attention<<<dim3(512,2),128,0,cs>>>(c,q+size_t(first)*H*HD,ids+size_t(first)*cap,steps+first*kStepCount,cap,pairs,meta,partial);
            sparse_tail_attention<<<dim3(n,2),128,0,cs>>>(c,q+size_t(first)*H*HD,ids+size_t(first)*cap,steps+first*kStepCount,cap,pairs,meta,partial);
            merge_sparse_pairs<<<dim3(n,H),256,0,cs>>>(partial,meta,out+size_t(first)*H*HD);
        }
        return checked(hipGetLastError(),err);
    }
    if(queries>16 && c.rank==143 && c.sealed>0 && capture_status==hipStreamCaptureStatusNone){
        auto cs=(hipStream_t)stream;auto& w=prompt_work;int active=c.sealed;
        bool two_pass=(auto_plan&&c.sealed>=16)||std::getenv("STRATA_SVD_TWO_PASS")!=nullptr;
        bool profile=queries==4096&&std::getenv("STRATA_SVD_PROFILE");hipEvent_t marks[8];
        if(profile){for(auto& e:marks)(void)hipEventCreate(&e);(void)hipEventRecord(marks[0],cs);}
        unpack_prompt_basis<<<(size_t(active)*2*PR*HD+255)/256,256,0,cs>>>(c,w.bk,w.bv,active);
        if(profile)(void)hipEventRecord(marks[1],cs);
        hipblasSetStream(seal_work.blas,cs);
        for(int first=0;first<queries;first+=PB){int n=std::min(PB,queries-first),columns=n*12;
            pack_prompt_q<<<(n*H*HD+255)/256,256,0,cs>>>(q+size_t(first)*H*HD,w.q,n);
            for(int group=0;group<2;++group)if(!prompt_gemm(seal_work.blas,true,PR,columns,HD,w.bk+group*PR*HD,HD,2*PR*HD,w.q+group*columns*HD,HD,0,w.latent+group*columns*PR,PR,2*columns*PR,active,true)){err="SVD: batch Q projection failed";return false;}
            if(profile&&first==0)(void)hipEventRecord(marks[2],cs);
            if(two_pass){
                sparse_scores<false><<<dim3(n,2,active),128,0,cs>>>(c,q+size_t(first)*H*HD,w.latent,ids+size_t(first)*cap,steps+first*kStepCount,cap,n,w.scores);
                sparse_scores<true><<<dim3(n,2),128,0,cs>>>(c,q+size_t(first)*H*HD,w.latent,ids+size_t(first)*cap,steps+first*kStepCount,cap,n,w.scores);
                if(profile&&first==0)(void)hipEventRecord(marks[3],cs);
                sparse_probabilities<<<dim3(n,H),256,0,cs>>>(w.scores,steps+first*kStepCount,cap,w.meta);
                if(profile&&first==0)(void)hipEventRecord(marks[4],cs);
                sparse_values<false><<<dim3(n,2,active),128,0,cs>>>(c,w.scores,ids+size_t(first)*cap,steps+first*kStepCount,cap,n,active,w.work,c.attention_scratch);
                sparse_values<true><<<dim3(n,2),128,0,cs>>>(c,w.scores,ids+size_t(first)*cap,steps+first*kStepCount,cap,n,active,w.work,c.attention_scratch);
                if(profile&&first==0)(void)hipEventRecord(marks[5],cs);
            }else{
            small_latent_attention<<<dim3(n,2,active),128,0,cs>>>(c,w.latent,ids+size_t(first)*cap,steps+first*kStepCount,cap,n,w.work,w.meta);
            batch_latent_attention<<<dim3(n,2,active),128,0,cs>>>(c,w.latent,ids+size_t(first)*cap,steps+first*kStepCount,cap,n,w.work,w.meta);
            if(profile&&first==0)(void)hipEventRecord(marks[3],cs);
            svd_prompt_attention<true><<<dim3(n,2),128,0,cs>>>(c,q+size_t(first)*H*HD,ids+size_t(first)*cap,steps+first*kStepCount,cap,c.attention_scratch);
            if(profile&&first==0)(void)hipEventRecord(marks[4],cs);
            weight_latent<<<dim3(n,H),128,0,cs>>>(w.work,w.meta,c.attention_scratch,active,n,w.latent);
            if(profile&&first==0)(void)hipEventRecord(marks[5],cs);
            }
            int parts=std::min(active,8),piece=active/parts;
            for(int group=0;group<2;++group){
                auto* basis=w.bv+size_t(group)*active*PR*HD;auto* latent=(two_pass?w.work:w.latent)+size_t(group)*columns*active*PR;auto* values=w.values+size_t(group)*parts*columns*HD;
                if(parts>1&&!prompt_gemm(seal_work.blas,false,HD,columns,piece*PR,basis,HD,piece*PR*HD,latent,active*PR,piece*PR,values,HD,columns*HD,parts-1)){err="SVD: split V projection failed";return false;}
                int offset=(parts-1)*piece*PR,k=(active-(parts-1)*piece)*PR;
                if(!prompt_gemm(seal_work.blas,false,HD,columns,k,basis+size_t(offset)*HD,HD,0,latent+offset,active*PR,0,values+size_t(parts-1)*columns*HD,HD,0,1)){err="SVD: final V split failed";return false;}
            }
            if(profile&&first==0)(void)hipEventRecord(marks[6],cs);
            if(two_pass)finish_probabilities<<<dim3(n,H),256,0,cs>>>(w.values,w.meta,c.attention_scratch,n,parts,out+size_t(first)*H*HD);
            else finish_weighted<<<dim3(n,H),256,0,cs>>>(w.values,w.meta,c.attention_scratch,active,n,parts,out+size_t(first)*H*HD);
            if(profile&&first==0)(void)hipEventRecord(marks[7],cs);
        }
        if(profile){(void)hipEventSynchronize(marks[7]);for(int i=0;i<7;++i){float ms=0;(void)hipEventElapsedTime(&ms,marks[i],marks[i+1]);std::fprintf(stderr,"SVD_PROFILE stage=%d first_batch_ms=%.6f batch=%d\n",i,ms,PB);}for(auto e:marks)(void)hipEventDestroy(e);}
        return checked(hipGetLastError(),err);
    }
    if(queries>16 && c.rank==143){
        svd_prompt_attention<><<<dim3(queries,2),128,0,(hipStream_t)stream>>>(c,q,ids,steps,cap,out);
        return checked(hipGetLastError(),err);
    }
    // Bounded scratch; the launch batch is independent of document length.
    constexpr int batch=8;
    float* partial=c.attention_scratch;
    auto cs=(hipStream_t)stream;
    for(int first=0;first<queries;first+=batch){
        int n=std::min(batch,queries-first);
        segment_attention<><<<dim3(H,c.segments+1,n),256,0,cs>>>(c,q+size_t(first)*H*HD,ids+size_t(first)*cap,steps+first*kStepCount,cap,partial);
        merge_segments<<<dim3(H,n),256,0,cs>>>(partial,out+size_t(first)*H*HD,c.segments+1,c.sealed_device);
    }
    return checked(hipGetLastError(),err);
}
}
