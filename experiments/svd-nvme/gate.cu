#include "strata/kernels/kv_svd.hpp"
#include "strata/kernels/qsa.hpp"
#include "../../engine/src/kernels/cuda/kv_svd_backend.cuh"
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <chrono>
#include <cstring>
using namespace strata::kernels;
void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class T>T* upload(const std::vector<T>& x){T* p=nullptr;check(hipMalloc((void**)&p,x.size()*sizeof(T)));check(hipMemcpy(p,x.data(),x.size()*sizeof(T),hipMemcpyHostToDevice));return p;}
template<class T>std::vector<T> download(T* p,size_t n){std::vector<T>x(n);check(hipMemcpy(x.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));return x;}
int main(int argc,char** argv){
    if(argc<2||argc>3)return 2;
    if(argc==3)svd_lens=argv[2];
    std::string err;
    svd_set_balance(true);
    SvdCache a[12],b[12];SvdCache* x[12];SvdCache* y[12];
    auto require=[&](bool ok){if(!ok)throw std::runtime_error(err);};
    for(int i=0;i<12;++i){x[i]=a+i;y[i]=b+i;require(svd_cache_init(a[i],4*4096,.16,err));}
    svd_disk=argv[1];svd_pool_mib=6;
    for(auto& c:b)require(svd_cache_init(c,4*4096,.16,err));
    std::mt19937 rng(391);
    auto data=[&](int n){std::vector<float> v(n);for(auto& f:v)f=float(int(rng()%4096)-2048)/2048;return upload(v);};
    void* loan=nullptr;
    check(cudaMalloc(&loan,size_t(12)*4*4096*290));
    svd_borrow_coordinates(loan,b[0]);
    for(int n:{4096,4096,4030,7}){
        for(int i=0;i<12;++i){
            auto k=data(n*512),v=data(n*512);
            for(auto c:{x[i],y[i]})require(svd_append(*c,k,v,n,nullptr,err));
            check(cudaFree(k));check(cudaFree(v));
        }
        if(n==7)break;
        if(n==4030){for(auto c:{x,y})for(int i=0;i<12;++i)require(svd_seal(*c[i],nullptr,err));}
        else for(auto c:{x,y})require(svd_seal_many(c,12,nullptr,err));
    }
    svd_return_coordinates();
    check(cudaMemset(loan,0xff,size_t(12)*4*4096*290));
    svd_borrow_coordinates(loan,b[0]);
    size_t compared=0;
    for(int n:{64,1}){
        if(n==1){svd_return_coordinates();check(cudaFree(loan));}
        constexpr int cap=2048;
        std::vector<int> ids(n*cap),steps(n*kStepCount);
        for(int j=0;j<n;++j){
            for(int i=0;i<cap-4;++i)ids[j*cap+i]=i*5;
            for(int i=0;i<4;++i)ids[j*cap+cap-4+i]=12222+i;
            steps[j*kStepCount+kStepWidth]=cap;
        }
        int* di=upload(ids);int* ds=upload(steps);
        for(int& v:ids)v=v/2+5800;
        int* guess=upload(ids);
        int size=n*24*256;auto q=data(size),o=data(size);
        for(int i=0;i<12;++i){
            auto run=[&](SvdCache& c){require(svd_attend(c,q,di,ds,cap,n,o,nullptr,err));return download(o,size);};
            auto ref=run(a[i]);
            std::vector<float> got,hot;
            if(n==1){
                svd_piecewise=true;
                cudaStream_t cs;check(cudaStreamCreateWithFlags(&cs,cudaStreamNonBlocking));
                auto record=[&](auto fn){
                    cudaGraph_t graph;cudaGraphExec_t exec;
                    check(cudaStreamBeginCapture(cs,cudaStreamCaptureModeThreadLocal));
                    fn();check(cudaStreamEndCapture(cs,&graph));
                    check(cudaGraphInstantiate(&exec,graph,0));check(cudaGraphDestroy(graph));
                    return exec;
                };
                auto mark=record([&]{
                    if(argc==3)svd_lens_publish(b[i],guess,ds,cs);
                    svd_mark_mask(b[i],di,ds,cs);
                });
                auto attend=record([&]{require(svd_attend(b[i],q,di,ds,cap,1,o,cs,err));});
                for(auto* result:{&got,&hot}){
                    if(argc==3)svd_lens_arm(b[i]);
                    check(cudaGraphLaunch(mark,cs));check(cudaStreamSynchronize(cs));
                    svd_resolve_mask(b[i],cs);
                    check(cudaGraphLaunch(attend,cs));check(cudaStreamSynchronize(cs));
                    *result=download(o,size);
                }
                check(cudaGraphExecDestroy(mark));check(cudaGraphExecDestroy(attend));check(cudaStreamDestroy(cs));
            }else {got=run(b[i]);hot=run(b[i]);}
            if(memcmp(ref.data(),hot.data(),size*4))return 2;
            for(int j=0;j<size;++j)if(!std::isfinite(ref[j])||memcmp(&ref[j],&got[j],4)){
                printf("FAIL n=%d layer=%d i=%d %g %g\n",n,i,j,ref[j],got[j]);return 1;
            }
            compared+=2*size;
        }
        for(void* p:{(void*)guess,(void*)di,(void*)ds,(void*)q,(void*)o})check(cudaFree(p));
    }
    for(auto c:{x,y})for(int i=0;i<12;++i)svd_cache_free(*c[i]);
    printf("PASS %zu finite floats, 0-bit diff\n",compared);
}
