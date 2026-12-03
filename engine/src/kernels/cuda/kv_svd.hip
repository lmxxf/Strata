// HIP-only opt-in implementation. The indexer is deliberately outside this module.
#include "strata/kernels/kv_svd.hpp"
#include "strata/kernels/qsa.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace strata::kernels {
static double configured_budget=0;
static bool balance_coordinates=false;
void svd_set_balance(bool enabled){balance_coordinates=enabled;}
void svd_set_budget(double f){configured_budget=f;}
double svd_budget(){return configured_budget;}
namespace {
constexpr int D=512, S=4096, H=24, HD=256;
float* shared_attention_scratch=nullptr;
size_t shared_attention_size=0;
int cache_users=0;
bool checked(hipError_t e, std::string& err) {
    if(e==hipSuccess) return true;
    err=std::string("SVD HIP: ")+hipGetErrorString(e); return false;
}
template<class T> bool alloc(T*& p, size_t n, std::string& err) {
    return checked(hipMalloc(reinterpret_cast<void**>(&p), n*sizeof(T)),err);
}
__global__ void append_kernel(const float* x, __half* y, int n, int offset) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*D) y[offset*D+i]=__float2half(x[i]);
}
__global__ void to_float(const __half* x,float* y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=__half2float(x[i]);
}
// eigensolver columns are ascending eigenvectors. B is row-major, descending.
__global__ void basis_kernel(const float* eigen,float* b,int rank) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rank*D) b[i]=eigen[(D-1-i/D)*D+i%D];
}
// Move singular values from coordinate columns to basis rows before row-wise
// quantization: (U Sigma) V^T == U (Sigma V^T). No change to the retained subspace.
__global__ void balance_factors(float* a,float* b,const float* eigenvalues,int rank){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<S*rank){int r=i%rank;float gain=sqrtf(fmaxf(eigenvalues[D-1-r],1e-8f));a[i]/=gain;}
    if(i<rank*D){int r=i/D;float gain=sqrtf(fmaxf(eigenvalues[D-1-r],1e-8f));b[i]*=gain;}
}
__global__ void quant_rows(const float* x,int8_t* q,__half* scales,int rows,int cols) {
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
    c.rank=svd_rank(fraction); c.segments=int((cells+S-1)/S);
    size_t ar=size_t(c.segments)*S, br=size_t(c.segments)*c.rank;
    bool ok=alloc(c.ak,ar*c.rank,err)&&alloc(c.av,ar*c.rank,err)&&
        alloc(c.bk,br*D,err)&&alloc(c.bv,br*D,err)&&
        alloc(c.sak,ar,err)&&alloc(c.sav,ar,err)&&
        alloc(c.sbk,br,err)&&alloc(c.sbv,br,err)&&
        alloc(c.tail_k,S*D,err)&&alloc(c.tail_v,S*D,err);
    if(ok) {
        ok=alloc(c.sealed_device,1,err)&&alloc(c.starts,c.segments+2,err);
        size_t need=size_t(8)*H*(c.segments+1)*(HD+2);
        if(shared_attention_scratch && need>shared_attention_size) {err="SVD: scratch capacity cannot grow with live caches";ok=false;}
        if(ok&&!shared_attention_scratch){ok=alloc(shared_attention_scratch,need,err);shared_attention_size=need;}
        if(ok){c.attention_scratch=shared_attention_scratch;++cache_users;svd_cache_reset(c);}
    }
    if(!ok) svd_cache_free(c);
    return ok;
}
void svd_cache_free(SvdCache& c) {
    for(void* p:{(void*)c.ak,(void*)c.av,(void*)c.bk,(void*)c.bv,(void*)c.sak,(void*)c.sav,(void*)c.sbk,(void*)c.sbv,(void*)c.tail_k,(void*)c.tail_v,(void*)c.sealed_device,(void*)c.starts})
        if(p) hipFree(p);
    if(c.attention_scratch && --cache_users==0){(void)hipFree(shared_attention_scratch);shared_attention_scratch=nullptr;shared_attention_size=0;}
    c=SvdCache{};
}
void svd_cache_reset(SvdCache& c) {c.sealed=0;c.tail_rows=0;c.tail_start=0;if(c.starts)(void)hipMemset(c.starts,0,(c.segments+2)*sizeof(int));if(c.sealed_device)(void)hipMemset(c.sealed_device,0,sizeof(int));}
__global__ void append_step_kernel(const float* k,const float* v,__half* tk,__half* tv,const int32_t* steps,const int* starts,const int* sealed){
    int d=blockIdx.x*blockDim.x+threadIdx.x;
    int offset=(steps[kStepPos]-starts[*sealed])*D;
    if(d<D){tk[offset+d]=__float2half(k[d]);tv[offset+d]=__float2half(v[d]);}
}
void svd_append_step(const SvdCache& c,const float* k,const float* v,const int32_t* steps,void* stream){
    append_step_kernel<<<2,256,0,(hipStream_t)stream>>>(k,v,(__half*)c.tail_k,(__half*)c.tail_v,steps,c.starts,c.sealed_device);
}
bool svd_append(SvdCache& c,const float* k,const float* v,int rows,void* stream,std::string& err) {
    if(rows<0||rows+c.tail_rows>S||c.sealed>=c.segments) {err="SVD: append crosses unsealed boundary/capacity";return false;}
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
    // Workspace lifetime is bounded to one layer. All BLAS/eigensolver work stays
    // on the GPU. Synchronization checks convergence before publishing the basis.
    hipblasHandle_t blas=nullptr; hipsolverHandle_t solver=nullptr;
    float *x=nullptr,*gram=nullptr,*eval=nullptr,*b=nullptr,*a=nullptr,*work=nullptr;
    int *info=nullptr,lwork=0;
    bool ok=false;
    auto cleanup=[&]{for(void* p:{(void*)x,(void*)gram,(void*)eval,(void*)b,(void*)a,(void*)work,(void*)info})if(p)hipFree(p);
        if(blas)hipblasDestroy(blas);if(solver)hipsolverDestroy(solver);};
    do {
        if(hipblasCreate(&blas)!=HIPBLAS_STATUS_SUCCESS||hipsolverCreate(&solver)!=HIPSOLVER_STATUS_SUCCESS) {err="SVD: handle creation failed";break;}
        hipblasSetStream(blas,cs);hipsolverSetStream(solver,cs);
        if(!alloc(x,S*D,err)||!alloc(gram,D*D,err)||!alloc(eval,D,err)||!alloc(b,c.rank*D,err)||!alloc(a,S*c.rank,err)||!alloc(info,1,err))break;
        if(hipsolverSsyevd_bufferSize(solver,HIPSOLVER_EIG_MODE_VECTOR,HIPSOLVER_FILL_MODE_UPPER,D,gram,D,eval,&lwork)!=HIPSOLVER_STATUS_SUCCESS) {err="SVD: solver workspace query failed";break;}
        if(!alloc(work,lwork,err))break;
        ok=true;
        for(int side=0;side<2;++side) {
            to_float<<<S*D/256,256,0,cs>>>((__half*)(side?c.tail_v:c.tail_k),x,S*D);
            if(!checked(hipGetLastError(),err)){err="SVD convert: "+err;ok=false;break;}
            float one=1,zero=0;
            // Row-major X[S,D] is column-major X^T[D,S].
            if(hipblasSgemm(blas,HIPBLAS_OP_N,HIPBLAS_OP_T,D,D,S,&one,x,D,x,D,&zero,gram,D)!=HIPBLAS_STATUS_SUCCESS) {err="SVD: Gram GEMM failed";ok=false;break;}
            if(hipsolverSsyevd(solver,HIPSOLVER_EIG_MODE_VECTOR,HIPSOLVER_FILL_MODE_UPPER,D,gram,D,eval,work,lwork,info)!=HIPSOLVER_STATUS_SUCCESS) {err="SVD: eigensolver failed";ok=false;break;}
            int host_info=-1;
            if(!checked(hipMemcpyAsync(&host_info,info,sizeof(int),hipMemcpyDeviceToHost,cs),err)||!checked(hipStreamSynchronize(cs),err)) {ok=false;break;}
            if(host_info!=0) {err="SVD: eigensolver did not converge: "+std::to_string(host_info);ok=false;break;}
            basis_kernel<<<(c.rank*D+255)/256,256,0,cs>>>(gram,b,c.rank);
            if(!checked(hipGetLastError(),err)){err="SVD basis: "+err;ok=false;break;}
            // A^T[r,S] = B[r,D] X^T[D,S]. B's buffer is column-major B^T.
            if(hipblasSgemm(blas,HIPBLAS_OP_T,HIPBLAS_OP_N,c.rank,S,D,&one,b,D,x,D,&zero,a,c.rank)!=HIPBLAS_STATUS_SUCCESS) {err="SVD: coordinate GEMM failed";ok=false;break;}
            if(balance_coordinates)balance_factors<<<(S*c.rank+255)/256,256,0,cs>>>(a,b,eval,c.rank);
            size_t ar=size_t(c.sealed)*S,br=size_t(c.sealed)*c.rank;
            quant_rows<<<S,256,0,cs>>>(a,(side?c.av:c.ak)+ar*c.rank,(__half*)(side?c.sav:c.sak)+ar,S,c.rank);
            quant_rows<<<c.rank,256,0,cs>>>(b,(side?c.bv:c.bk)+br*D,(__half*)(side?c.sbv:c.sbk)+br,c.rank,D);
        }
        if(ok)ok=checked(hipGetLastError(),err);
        if(ok)ok=checked(hipStreamSynchronize(cs),err);
    }while(false);
    cleanup();
    if(ok){
        c.tail_start+=rows;++c.sealed;c.tail_rows=0;
        ok=checked(hipMemcpy(c.starts+c.sealed,&c.tail_start,sizeof(int),hipMemcpyHostToDevice),err)&&
           checked(hipMemcpy(c.sealed_device,&c.sealed,sizeof(int),hipMemcpyHostToDevice),err);
    }
    return ok;
}
} // namespace strata::kernels

namespace strata::kernels {
namespace {
__device__ int lower_bound_id(const int32_t* ids,int n,int value) {
    int l=0,r=n;
    while(l<r){int m=(l+r)/2;if(ids[m]<value)l=m+1;else r=m;}return l;
}
// One CTA per (query head, immutable segment). Only latent coordinates are read
// for sealed tokens; the 256-wide result is reconstructed ONCE per segment/head.
__global__ void segment_attention(SvdCache c,const float* q,const int32_t* ids,
                                 const int32_t* steps,int cap,float* partial) {
    int head=blockIdx.x,seg=blockIdx.y,row=blockIdx.z,t=threadIdx.x;
    int sealed=*c.sealed_device;
    if(seg>sealed)return;
    int start=c.starts[seg],end=seg<sealed?c.starts[seg+1]:start+S;
    int count=steps[row*kStepCount+kStepWidth];
    const int32_t* selected=ids+size_t(row)*cap;
    int lo=lower_bound_id(selected,count,start);
    int hi=lower_bound_id(selected,count,end);
    float* result=partial+((size_t(row)*H+head)*(c.segments+1)+seg)*(HD+2);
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
        size_t coord=size_t(seg)*S+local;
        float score=0;
        if(tail){for(int d=0;d<HD;++d)score+=query[d]*__half2float(((__half*)c.tail_k)[local*D+group*HD+d]);}
        else {for(int r=0;r<c.rank;++r)score+=latent_q[r]*float(c.ak[coord*c.rank+r]);score*=__half2float(((__half*)c.sak)[coord]);}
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
        if(t<c.rank){float value=0;for(int j=lo;j<hi;++j){size_t coord=size_t(seg)*S+selected[j]-start;value+=prob[j-lo]*float(c.av[coord*c.rank+t])*__half2float(((__half*)c.sav)[coord]);}latent_v[t]=value;}
        __syncthreads();
        float value=0;
        for(int r=0;r<c.rank;++r)value+=latent_v[r]*float(c.bv[(size_t(seg)*c.rank+r)*D+group*HD+t])*__half2float(((__half*)c.sbv)[seg*c.rank+r]);
        result[t]=value;
    }else{
        float value=0;for(int j=lo;j<hi;++j)value+=prob[j-lo]*__half2float(((__half*)c.tail_v)[(selected[j]-start)*D+group*HD+t]);
        result[t]=value;
    }
}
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
bool svd_attend(const SvdCache& c,const float* q,const int32_t* ids,const int32_t* steps,
                int cap,int queries,float* out,void* stream,std::string& err) {
    if(cap>4096||c.rank>256||queries<1){err="SVD: unsupported attention shape";return false;}
    // Bounded scratch; the launch batch is independent of document length.
    constexpr int batch=8;
    float* partial=c.attention_scratch;
    auto cs=(hipStream_t)stream;
    for(int first=0;first<queries;first+=batch){
        int n=std::min(batch,queries-first);
        segment_attention<<<dim3(H,c.segments+1,n),256,0,cs>>>(c,q+size_t(first)*H*HD,ids+size_t(first)*cap,steps+first*kStepCount,cap,partial);
        merge_segments<<<dim3(H,n),256,0,cs>>>(partial,out+size_t(first)*H*HD,c.segments+1,c.sealed_device);
    }
    return checked(hipGetLastError(),err);
}
}
