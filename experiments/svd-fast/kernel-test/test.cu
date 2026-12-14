#include "strata/kernels/kv_svd.hpp"
#include "strata/kernels/qsa.hpp"
#include "../../../engine/src/kernels/cuda/kv_svd_backend.cuh"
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
int tiny_test(){
    std::string err;SvdCache c;if(!svd_cache_init(c,8192,.16,err))throw std::runtime_error(err);
    std::vector<float> k(4096*512,.5f),v(4096*512,1.f);auto* dk=upload(k);auto* dv=upload(v);
    if(!svd_append(c,dk,dv,4096,nullptr,err)||!svd_seal(c,nullptr,err)||!svd_append(c,dk,dv,17,nullptr,err)||!svd_seal(c,nullptr,err)||!svd_append(c,dk,dv,4,nullptr,err))throw std::runtime_error(err);
    constexpr int nq=128;std::vector<float> q(nq*24*256,.1f);auto* dq=upload(q);std::vector<int32_t> ids,steps(nq*kStepCount,0);
    for(int i=0;i<nq;++i){for(int id:{0,4095,4096,4112,4113,4116})ids.push_back(id);steps[i*kStepCount+kStepWidth]=6;}
    auto* di=upload(ids);auto* ds=upload(steps);float* out=nullptr;check(hipMalloc((void**)&out,q.size()*4));
    if(!svd_attend(c,dq,di,ds,6,nq,out,nullptr,err))throw std::runtime_error(err);auto actual=download(out,q.size());double error=0;for(float x:actual){if(!std::isfinite(x))throw std::runtime_error("nonfinite tiny test");error=std::max(error,double(std::abs(x-1)));}
    double fraction=double(svd_capacity_bytes(c))/(8192.0*512*4);
    std::printf("{\"test\":\"tiny_capacity_two_partial_seals\",\"segment_tokens\":%d,\"packed_fraction\":%.9f,\"max_abs_error\":%.9g,\"passed\":%s}\n",kSvdChunk,fraction,error,fraction<=.16&&error<.005?"true":"false");
    svd_cache_free(c);for(void* p:{(void*)dk,(void*)dv,(void*)dq,(void*)di,(void*)ds,(void*)out})check(hipFree(p));return fraction<=.16&&error<.005?0:1;
}
int main(int argc,char** argv){try{
    constexpr int S=kSvdChunk;
    svd_set_balance(argc>1);
    if(argc>2&&std::strcmp(argv[2],"tiny")==0)return tiny_test();
    bool small=argc>2&&std::strcmp(argv[2],"small")==0;
    bool clustered=argc>2&&std::strcmp(argv[2],"clustered")==0;
    int groups=argc>2&&std::strcmp(argv[2],"groups8")==0?8:clustered?16:(argc>2&&std::strcmp(argv[2],"groups64")==0?64:1048576/S);
    groups=std::min(groups,1048576/S);
    std::string err; SvdCache c;
    if(!svd_cache_init(c,small?4*S:1048576,.16,err))throw std::runtime_error(err);
    std::printf("{\"segment_tokens\":%d,\"rank\":%d,\"packed_capacity_bytes\":%llu,\"coordinate_rows\":%lld,\"packed_fraction\":%.9f}\n",S,c.rank,(unsigned long long)svd_capacity_bytes(c),(long long)c.coordinate_rows,double(svd_capacity_bytes(c))/(4.0*c.coordinate_rows*512));
    SvdCache companion;if(!svd_cache_init(companion,4*S,.16,err))throw std::runtime_error(err);
    SvdCache* pair[2]={&c,&companion};
    std::mt19937 rng(42);std::normal_distribution<float> normal;
    auto random=[&](int n){std::vector<float>x(n);for(auto&v:x)v=normal(rng);return x;};
    double seal_ms=0;
    for(int segment=0;segment<2;++segment){auto k=random(S*512),v=random(S*512);float*dk=upload(k),*dv=upload(v);
        if(!svd_append(c,dk,dv,S,nullptr,err)||!svd_append(companion,dk,dv,S,nullptr,err))throw std::runtime_error(err);
        check(hipDeviceSynchronize());auto start=std::chrono::steady_clock::now();
        if(!svd_seal_many(pair,2,nullptr,err))throw std::runtime_error(err);
        check(hipDeviceSynchronize());seal_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        check(hipFree(dk));check(hipFree(dv));
    }
    std::printf("{\"test\":\"seal_pair_wall\",\"mean_pair_ms\":%.6f,\"twelve_layers_extrapolated_ms\":%.6f}\n",seal_ms/2,seal_ms*3);
    {std::vector<SvdCache> perf(12);auto x=random(S*512);auto* dx=upload(x);
    for(auto& v:perf){if(!svd_cache_init(v,S,.16,err)||!svd_append(v,dx,dx,S,nullptr,err))throw std::runtime_error(err);}
    check(hipDeviceSynchronize());auto begin=std::chrono::steady_clock::now();
    SvdCache* ptr[12];for(int i=0;i<12;++i)ptr[i]=&perf[i];
    if(!svd_seal_many(ptr,12,nullptr,err))throw std::runtime_error(err);
    check(hipDeviceSynchronize());double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    std::printf("{\"test\":\"steady_seal_12_layers\",\"wall_ms\":%.6f}\n",wall);
    for(auto& v:perf)svd_cache_free(v);check(hipFree(dx));}
    auto tk=random(17*512),tv=random(17*512);float*dk=upload(tk),*dv=upload(tv);
    if(!svd_append(c,dk,dv,17,nullptr,err))throw std::runtime_error(err);
    std::printf("fixture segment_tokens=%d selected_segments=%d full_segments=%d\n",S,groups,1048576/S);
    constexpr int NQ=128;
    auto q=random(NQ*24*256);float*dq=upload(q);
    std::vector<int32_t>ids={0,5,22,500,S-1,S,S+4,S+2904,2*S-1,2*S,2*S+5,2*S+16};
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
    for(size_t i=0;i<actual.size();++i)if(std::abs(actual[i]-captured[i])>0.005)throw std::runtime_error("graph replay exceeds tolerance");
    auto oracle=[&](){
    size_t stored_rows=S>4096?size_t(c.tail_start):size_t(c.sealed)*S;
    auto ak=download(c.ak,stored_rows*c.rank),av=download(c.av,stored_rows*c.rank);
    auto bk=download(c.bk,size_t(c.sealed)*c.rank*512),bv=download(c.bv,size_t(c.sealed)*c.rank*512);
    auto sak=download((__half*)c.sak,stored_rows),sav=download((__half*)c.sav,stored_rows);
    auto sbk=download((__half*)c.sbk,size_t(c.sealed)*c.rank),sbv=download((__half*)c.sbv,size_t(c.sealed)*c.rank);
    auto boundaries=download(c.starts,c.sealed+1);
    double coordinate_energy=0;for(size_t i=0;i<ak.size();++i){double x=ak[i]*__half2float(sak[i/c.rank]);coordinate_energy+=x*x;}
    if(!std::isfinite(coordinate_energy)||coordinate_energy<100)throw std::runtime_error("invalid/zero SVD coordinates");
    double max_error=0;
    for(int row=0;row<std::min(NQ,9);++row)for(int h=0;h<24;++h){int group=h/12;std::vector<double>logits(ids.size()),values(ids.size()*256);
        for(size_t j=0;j<ids.size();++j){int tok=ids[j],seg=int(std::upper_bound(boundaries.begin(),boundaries.end(),tok)-boundaries.begin())-1;
            size_t coord=(S>4096?size_t(boundaries[seg]):size_t(seg)*S)+tok-boundaries[seg];double dot=0;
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
    std::printf("{\"rank\":%d,\"segments\":%d,\"tail\":%d,\"max_abs_error\":%.9g,\"passed\":%s}\n",c.rank,c.sealed,c.tail_rows,max_error,max_error<0.005?"true":"false");
    // Seal an incomplete document, then append question tokens at an unaligned
    // absolute position. Replay a graph captured BEFORE this boundary existed.
    if(!svd_append(companion,dk,dv,17,nullptr,err)||!svd_seal_many(pair,2,nullptr,err))throw std::runtime_error(err);
    if(c.tail_start!=2*S+17||c.sealed!=3)throw std::runtime_error("partial seal boundary mismatch");
    tk=random(3*512);tv=random(3*512);check(hipFree(dk));check(hipFree(dv));dk=upload(tk);dv=upload(tv);
    if(!svd_append(c,dk,dv,3,nullptr,err))throw std::runtime_error(err);
    ids[10]=2*S+16;ids[11]=2*S+19;all_ids.clear();
    for(int row=0;row<NQ;++row)all_ids.insert(all_ids.end(),ids.begin(),ids.end());
    check(hipMemcpy(di,all_ids.data(),all_ids.size()*4,hipMemcpyHostToDevice));
    check(hipGraphLaunch(executable,stream));check(hipStreamSynchronize(stream));actual=download(out,NQ*24*256);
    double partial_error=oracle();max_error=std::max(max_error,partial_error);
    std::printf("{\"test\":\"partial_document_seal_graph_replay\",\"tail_start\":%d,\"max_abs_error\":%.9g,\"passed\":%s}\n",c.tail_start,partial_error,partial_error<0.005?"true":"false");
    // A second partial seal exercises packed coordinates whose start is not
    // segment*S, and appending to an exact tail after all base slots are used.
    if(!svd_append(companion,dk,dv,3,nullptr,err)||!svd_seal_many(pair,2,nullptr,err))throw std::runtime_error(err);
    tk=random(4*512);tv=random(4*512);check(hipFree(dk));check(hipFree(dv));dk=upload(tk);dv=upload(tv);
    if(!svd_append(c,dk,dv,4,nullptr,err))throw std::runtime_error(err);
    ids[10]=2*S+19;ids[11]=2*S+23;all_ids.clear();for(int row=0;row<NQ;++row)all_ids.insert(all_ids.end(),ids.begin(),ids.end());
    check(hipMemcpy(di,all_ids.data(),all_ids.size()*4,hipMemcpyHostToDevice));check(hipGraphLaunch(executable,stream));check(hipStreamSynchronize(stream));actual=download(out,NQ*24*256);
    double second_error=oracle();max_error=std::max(max_error,second_error);
    std::printf("{\"test\":\"two_partial_seals_graph_replay\",\"max_abs_error\":%.9g,\"passed\":%s}\n",second_error,second_error<0.005?"true":"false");
    check(hipGraphExecDestroy(executable));check(hipGraphDestroy(graph));check(hipStreamDestroy(stream));
    // Synthetic 1M attention timing: clone a sealed factor pair to all segments,
    // select 2048 uniformly spread cells. This is NOT a model accuracy result.
    if(!small){
        const int full_segments=1048576/S;
        for(int segment=2;segment<full_segments;++segment){
            size_t ar=size_t(segment)*S,br=size_t(segment)*c.rank;
            check(hipMemcpy(c.ak+ar*c.rank,c.ak,S*c.rank,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.av+ar*c.rank,c.av,S*c.rank,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.bk+br*512,c.bk,c.rank*512,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.bv+br*512,c.bv,c.rank*512,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.sak+ar,c.sak,S*2,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.sav+ar,c.sav,S*2,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.sbk+br,c.sbk,c.rank*2,hipMemcpyDeviceToDevice));
            check(hipMemcpy(c.sbv+br,c.sbv,c.rank*2,hipMemcpyDeviceToDevice));
        }
        std::vector<int> starts(c.segments+2);for(int i=0;i<(int)starts.size();++i)starts[i]=i*S;
        check(hipMemcpy(c.starts,starts.data(),starts.size()*sizeof(int),hipMemcpyHostToDevice));
        c.sealed=full_segments;check(hipMemcpy(c.sealed_device,&c.sealed,sizeof(int),hipMemcpyHostToDevice));
        std::vector<int32_t>spread;
        for(int row=0;row<NQ;++row)for(int i=0;i<2048;++i)spread.push_back((i/(2048/groups))*(1048576/groups)+(i%(2048/groups))*(S/(2048/groups)));
        auto* spread_device=upload(spread);
        for(int row=0;row<NQ;++row)steps[row*kStepCount+kStepWidth]=2048;
        check(hipMemcpy(ds,steps.data(),steps.size()*4,hipMemcpyHostToDevice));
        hipEvent_t begin,end;check(hipEventCreate(&begin));check(hipEventCreate(&end));
        for(int repeat=0;repeat<2;++repeat)if(!svd_attend(c,dq,spread_device,ds,2048,NQ,out,nullptr,err))throw std::runtime_error(err);
        check(hipEventRecord(begin));
        for(int repeat=0;repeat<10;++repeat)if(!svd_attend(c,dq,spread_device,ds,2048,NQ,out,nullptr,err))throw std::runtime_error(err);
        check(hipEventRecord(end));check(hipEventSynchronize(end));float ms=0;check(hipEventElapsedTime(&ms,begin,end));
        std::printf("{\"test\":\"synthetic_1m_sparse_attention\",\"queries\":%d,\"selected\":2048,\"batch_ms\":%.6f,\"per_query_ms\":%.6f}\n",NQ,ms/10,ms/(10*NQ));
        // Full prefill block at 1M. Shared selected coordinates, same 2048-cell
        // width as the engine. Allocation/upload is excluded from CUDA events.
        constexpr int BQ=4096;
        auto bq=random(BQ*24*256);auto* bqd=upload(bq);
        std::vector<int32_t> bi(BQ*2048),bs(BQ*kStepCount,0);
        for(int row=0;row<BQ;++row){for(int i=0;i<2048;++i)bi[row*2048+i]=(i/(2048/groups))*(1048576/groups)+(i%(2048/groups))*(S/(2048/groups));bs[row*kStepCount+kStepWidth]=2048;}
        auto* bid=upload(bi);auto* bsd=upload(bs);float* bo=nullptr;check(hipMalloc((void**)&bo,bq.size()*4));
        check(hipEventRecord(begin));
        if(!svd_attend(c,bqd,bid,bsd,2048,BQ,bo,nullptr,err))throw std::runtime_error(err);
        check(hipEventRecord(end));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms,begin,end));
        std::printf("{\"test\":\"synthetic_1m_prefill_block\",\"queries\":4096,\"selected\":2048,\"layer_ms\":%.6f,\"twelve_layers_ms\":%.6f}\n",ms,ms*12);
        double large_error=0;
        for(int row:{0,BQ/2-1,BQ-1}){auto fast=download(bo+size_t(row)*24*256,24*256);
            if(!svd_attend(c,bqd+size_t(row)*24*256,bid+size_t(row)*2048,bsd+row*kStepCount,2048,1,bo+size_t(row)*24*256,nullptr,err))throw std::runtime_error(err);
            auto reference=download(bo+size_t(row)*24*256,24*256);
            for(size_t i=0;i<fast.size();++i){if(!std::isfinite(fast[i]))throw std::runtime_error("nonfinite large attention");large_error=std::max(large_error,double(std::abs(fast[i]-reference[i])));}
        }
        max_error=std::max(max_error,large_error);
        std::printf("{\"test\":\"1m_first_middle_last_vs_float_reference\",\"max_abs_error\":%.9g,\"passed\":%s}\n",large_error,large_error<0.005?"true":"false");
        for(void* p:{(void*)bqd,(void*)bid,(void*)bsd,(void*)bo})check(hipFree(p));
        check(hipEventDestroy(begin));check(hipEventDestroy(end));check(hipFree(spread_device));
    }
    svd_cache_free(companion);svd_cache_free(c);for(void*p:{(void*)dk,(void*)dv,(void*)dq,(void*)di,(void*)ds,(void*)out})check(hipFree(p));
    return max_error<0.005?0:1;
}catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 2;}}
