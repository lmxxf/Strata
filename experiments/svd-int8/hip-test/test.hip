#include "strata/kernels/kv_svd.hpp"
#include "strata/kernels/qsa.hpp"
#include "../../../engine/src/kernels/cuda/kv_svd_backend.cuh"
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <stdexcept>
using namespace strata::kernels;
void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class T>T* upload(const std::vector<T>& x){T* p=nullptr;check(hipMalloc((void**)&p,x.size()*sizeof(T)));check(hipMemcpy(p,x.data(),x.size()*sizeof(T),hipMemcpyHostToDevice));return p;}
template<class T>std::vector<T> download(T* p,size_t n){std::vector<T>x(n);check(hipMemcpy(x.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));return x;}
int main(int argc,char**){try{
    svd_set_balance(argc>1);
    std::string err; SvdCache c;
    if(!svd_cache_init(c,1048576,.16,err))throw std::runtime_error(err);
    std::mt19937 rng(42);std::normal_distribution<float> normal;
    auto random=[&](int n){std::vector<float>x(n);for(auto&v:x)v=normal(rng);return x;};
    for(int segment=0;segment<2;++segment){auto k=random(4096*512),v=random(4096*512);float*dk=upload(k),*dv=upload(v);
        if(!svd_append(c,dk,dv,4096,nullptr,err)||!svd_seal(c,nullptr,err))throw std::runtime_error(err);
        hipFree(dk);hipFree(dv);
    }
    auto tk=random(17*512),tv=random(17*512);float*dk=upload(tk),*dv=upload(tv);
    if(!svd_append(c,dk,dv,17,nullptr,err))throw std::runtime_error(err);
    constexpr int NQ=9;
    auto q=random(NQ*24*256);float*dq=upload(q);
    std::vector<int32_t>ids={0,5,22,500,4095,4096,4100,7000,8191,8192,8197,8208};
    int cap=int(ids.size());std::vector<int32_t>all_ids;
    for(int row=0;row<NQ;++row)all_ids.insert(all_ids.end(),ids.begin(),ids.end());
    auto*di=upload(all_ids);std::vector<int32_t>steps(NQ*kStepCount,0);
    for(int row=0;row<NQ;++row)steps[row*kStepCount+kStepWidth]=cap;
    auto*ds=upload(steps);
    float*out=nullptr;check(hipMalloc((void**)&out,NQ*24*256*sizeof(float)));
    if(!svd_attend(c,dq,di,ds,cap,NQ,out,nullptr,err))throw std::runtime_error(err);
    auto actual=download(out,NQ*24*256);
    hipStream_t stream;check(hipStreamCreate(&stream));
    hipGraph_t graph;hipGraphExec_t executable;
    SvdCache capture_view=c;capture_view.sealed=0;capture_view.tail_rows=0;
    check(hipStreamBeginCapture(stream,hipStreamCaptureModeGlobal));
    if(!svd_attend(capture_view,dq,di,ds,cap,NQ,out,stream,err))throw std::runtime_error(err);
    check(hipStreamEndCapture(stream,&graph));
    check(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));
    for(int replay=0;replay<3;++replay)check(hipGraphLaunch(executable,stream));
    check(hipStreamSynchronize(stream));
    auto captured=download(out,NQ*24*256);
    if(actual!=captured)throw std::runtime_error("graph replay differs");
    auto oracle=[&](){
    auto ak=download(c.ak,size_t(c.sealed)*4096*c.rank),av=download(c.av,size_t(c.sealed)*4096*c.rank);
    auto bk=download(c.bk,size_t(c.sealed)*c.rank*512),bv=download(c.bv,size_t(c.sealed)*c.rank*512);
    auto sak=download((__half*)c.sak,size_t(c.sealed)*4096),sav=download((__half*)c.sav,size_t(c.sealed)*4096);
    auto sbk=download((__half*)c.sbk,size_t(c.sealed)*c.rank),sbv=download((__half*)c.sbv,size_t(c.sealed)*c.rank);
    auto boundaries=download(c.starts,c.sealed+1);
    double coordinate_energy=0;for(size_t i=0;i<ak.size();++i){double x=ak[i]*__half2float(sak[i/c.rank]);coordinate_energy+=x*x;}
    if(!std::isfinite(coordinate_energy)||coordinate_energy<100)throw std::runtime_error("invalid/zero SVD coordinates");
    double max_error=0;
    for(int row=0;row<NQ;++row)for(int h=0;h<24;++h){int group=h/12;std::vector<double>logits(ids.size()),values(ids.size()*256);
        for(size_t j=0;j<ids.size();++j){int tok=ids[j],seg=int(std::upper_bound(boundaries.begin(),boundaries.end(),tok)-boundaries.begin())-1;
            size_t coord=size_t(seg)*4096+tok-boundaries[seg];double dot=0;
            for(int d=0;d<256;++d){double k=0,v=0;
                if(seg<c.sealed){for(int r=0;r<c.rank;++r){int bi=(seg*c.rank+r)*512+group*256+d;
                    k+=double(ak[coord*c.rank+r])*__half2float(sak[coord])*bk[bi]*__half2float(sbk[seg*c.rank+r]);
                    v+=double(av[coord*c.rank+r])*__half2float(sav[coord])*bv[bi]*__half2float(sbv[seg*c.rank+r]);}}
                else{k=__half2float(__float2half(tk[(tok-c.tail_start)*512+group*256+d]));v=__half2float(__float2half(tv[(tok-c.tail_start)*512+group*256+d]));}
                dot+=q[(row*24+h)*256+d]*k;values[j*256+d]=v;
            }logits[j]=dot/16;
        }
        double peak=*std::max_element(logits.begin(),logits.end()),mass=0;for(auto&x:logits){x=std::exp(x-peak);mass+=x;}
        for(int d=0;d<256;++d){double expected=0;for(size_t j=0;j<ids.size();++j)expected+=logits[j]*values[j*256+d]/mass;if(!std::isfinite(expected)||!std::isfinite(actual[(row*24+h)*256+d]))throw std::runtime_error("nonfinite attention");max_error=std::max(max_error,std::abs(expected-actual[(row*24+h)*256+d]));}
    }
    return max_error;
    };
    double max_error=oracle();
    std::printf("{\"rank\":%d,\"segments\":%d,\"tail\":%d,\"max_abs_error\":%.9g,\"passed\":%s}\n",c.rank,c.sealed,c.tail_rows,max_error,max_error<1e-6?"true":"false");
    // Seal an incomplete document, then append question tokens at an unaligned
    // absolute position. Replay a graph captured BEFORE this boundary existed.
    if(!svd_seal(c,nullptr,err))throw std::runtime_error(err);
    if(c.tail_start!=8209||c.sealed!=3)throw std::runtime_error("partial seal boundary mismatch");
    tk=random(3*512);tv=random(3*512);check(hipFree(dk));check(hipFree(dv));dk=upload(tk);dv=upload(tv);
    if(!svd_append(c,dk,dv,3,nullptr,err))throw std::runtime_error(err);
    ids[10]=8208;ids[11]=8211;all_ids.clear();
    for(int row=0;row<NQ;++row)all_ids.insert(all_ids.end(),ids.begin(),ids.end());
    check(hipMemcpy(di,all_ids.data(),all_ids.size()*4,hipMemcpyHostToDevice));
    check(hipGraphLaunch(executable,stream));check(hipStreamSynchronize(stream));actual=download(out,NQ*24*256);
    double partial_error=oracle();max_error=std::max(max_error,partial_error);
    std::printf("{\"test\":\"partial_document_seal_graph_replay\",\"tail_start\":%d,\"max_abs_error\":%.9g,\"passed\":%s}\n",c.tail_start,partial_error,partial_error<1e-6?"true":"false");
    check(hipGraphExecDestroy(executable));check(hipGraphDestroy(graph));check(hipStreamDestroy(stream));
    // Synthetic 1M attention timing: clone a sealed factor pair to all segments,
    // select 2048 uniformly spread cells. This is NOT a model accuracy result.
    if(c.segments==256){
        for(int segment=2;segment<c.segments;++segment){
            size_t ar=size_t(segment)*4096,br=size_t(segment)*c.rank;
            check(hipMemcpy(c.ak+ar*c.rank,c.ak,4096*c.rank,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.av+ar*c.rank,c.av,4096*c.rank,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.bk+br*512,c.bk,c.rank*512,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.bv+br*512,c.bv,c.rank*512,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.sak+ar,c.sak,4096*2,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.sav+ar,c.sav,4096*2,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.sbk+br,c.sbk,c.rank*2,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.sbv+br,c.sbv,c.rank*2,hipMemcpyDeviceToDevice));
        }
        std::vector<int> starts(c.segments+2);for(int i=0;i<(int)starts.size();++i)starts[i]=i*4096;
        check(hipMemcpy(c.starts,starts.data(),starts.size()*sizeof(int),hipMemcpyHostToDevice));
        c.sealed=256;check(hipMemcpy(c.sealed_device,&c.sealed,sizeof(int),hipMemcpyHostToDevice));
        std::vector<int32_t>spread;
        for(int row=0;row<NQ;++row)for(int i=0;i<2048;++i)spread.push_back(i*512);
        auto* spread_device=upload(spread);
        for(int row=0;row<NQ;++row)steps[row*kStepCount+kStepWidth]=2048;
        check(hipMemcpy(ds,steps.data(),steps.size()*4,hipMemcpyHostToDevice));
        hipEvent_t begin,end;check(hipEventCreate(&begin));check(hipEventCreate(&end));
        for(int repeat=0;repeat<2;++repeat)if(!svd_attend(c,dq,spread_device,ds,2048,NQ,out,nullptr,err))throw std::runtime_error(err);
        check(hipEventRecord(begin));
        for(int repeat=0;repeat<10;++repeat)if(!svd_attend(c,dq,spread_device,ds,2048,NQ,out,nullptr,err))throw std::runtime_error(err);
        check(hipEventRecord(end));check(hipEventSynchronize(end));float ms=0;check(hipEventElapsedTime(&ms,begin,end));
        std::printf("{\"test\":\"synthetic_1m_sparse_attention\",\"queries\":%d,\"selected\":2048,\"batch_ms\":%.6f,\"per_query_ms\":%.6f}\n",NQ,ms/10,ms/(10*NQ));
        check(hipEventDestroy(begin));check(hipEventDestroy(end));check(hipFree(spread_device));
    }
    svd_cache_free(c);for(void*p:{(void*)dk,(void*)dv,(void*)dq,(void*)di,(void*)ds,(void*)out})hipFree(p);
    return max_error<1e-6?0:1;
}catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 2;}}
