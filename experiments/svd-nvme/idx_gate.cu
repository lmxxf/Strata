// Standalone CUDA/HIP test. No model or evaluation inputs.
#include "strata/kernels/kv_svd.hpp"
#include "strata/kernels/qsa.hpp"
#include "../../engine/src/kernels/cuda/kv_svd_backend.cuh"
#include <cmath>
#include <vector>
#include <cstdio>
#include <random>
#include <algorithm>
#include <stdexcept>
namespace strata::kernels {
#include "../../engine/src/kernels/cuda/idx_int8.inc"
}
using namespace strata::kernels;
void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class T>T* upload(const std::vector<T>& x){
    T* p=nullptr;check(hipMalloc((void**)&p,x.size()*sizeof(T)));
    check(hipMemcpy(p,x.data(),x.size()*sizeof(T),hipMemcpyHostToDevice));return p;
}
int main(){
    constexpr int n=4099,cols=128,cap=n+2;
    std::mt19937 gen(144);
    auto random=[&](int size){
        std::vector<float> x(size);
        for(auto& f:x)f=(int(gen()%2049)-1024)/1024.f;
        return x;
    };
    auto x=random(cap*cols),q=random(2*512),dead=random(cols);
    std::fill(x.begin(),x.begin()+128,0.f);
    auto pooled=upload(x),queries=upload(q),spare=upload(dead);
    SvdCache c{};
    c.idx_codes=upload(std::vector<int8_t>(cap*128));
    c.idx_scales=upload(std::vector<float>(cap));
    std::vector<int> steps(kStepCount*2);
    for(int i=0;i<2;++i){
        steps[i*kStepCount+kStepNBid]=n;
        steps[i*kStepCount+kStepNKv]=n*4+i;
        steps[i*kStepCount+kStepPos]=n*4+i-1;
    }
    auto st=upload(steps);
    idx8_pack(c,pooled,0,n-1,nullptr,nullptr);
    idx8_pack(c,pooled,0,2,st,nullptr);
    check(hipMemset(pooled,0,cap*128*4));
    idx8_expand(c,pooled,spare,n,nullptr);
    std::vector<float> scores(cap*2,-1.f),view(cap*128);
    auto out=upload(scores);
    idx8_scores(c,spare,queries,st,2,cap,out,nullptr);
    check(hipMemcpy(scores.data(),out,scores.size()*4,hipMemcpyDeviceToHost));
    check(hipMemcpy(view.data(),pooled,view.size()*4,hipMemcpyDeviceToHost));
    float worst=0;
    for(int b=0;b<=n;++b){
        float peak=0;
        for(int d=0;d<128;++d)peak=std::max(peak,std::abs(x[b*128+d]));
        for(int d=0;d<128;++d){
            float value=view[b*128+d];
            if(!std::isfinite(value)|| (b==n?value!=dead[d]:std::abs(value-x[b*128+d])>peak/254.f+1.e-6f))return 2;
        }
        for(int i=0;i<2;++i){
            float ref=b==n && i?1.e9f:0.f;
            for(int h=0;h<4;++h){
                float dot=0;
                for(int d=0;d<128;++d)dot+=view[b*128+d]*q[i*512+h*128+d];
                ref+=std::max(0.f,dot);
            }
            float got=scores[i*cap+b];
            if(!std::isfinite(got)||std::abs(got-ref)>1.e-4f)return 3;
            worst=std::max(worst,std::abs(got-ref));
        }
    }
    if(scores[cap-1]!=-1 || scores[2*cap-1]!=-1)return 4;
    printf("PASS %d packed rows, zero row, decode append, spare, partial tail, capacity guard, max score delta %.8g\n",n,worst);
}
