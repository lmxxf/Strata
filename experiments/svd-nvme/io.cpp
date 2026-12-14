#include <string>
#include <random>
#include <chrono>
#include "../../engine/src/kernels/cuda/flash_io.hpp"
int main(int argc,char** argv){
    using namespace flashkv;
    if(argc!=2)return 2;
    constexpr int sectors=262144,N=8192;
    File f(argv[1],size_t(sectors)*sector);
    char* p=(char*)VirtualAlloc(nullptr,N*sector,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
    check(p!=nullptr,"allocate");
    std::mt19937 rng(391);
    for(int i=0;i<N*sector;i+=4)*reinterpret_cast<unsigned*>(p+i)=rng();
    for(int k=0;k<sectors;k+=N){
        for(int i=0;i<N;i++)*reinterpret_cast<int*>(p+i*sector)=k+i;
        f.batch(p,&k,1,1,true,N*sector);
    }
    FlushFileBuffers(f.file);
    for(int depth:{1,8,32,64}){
        std::vector<double> latency;
        for(int round=0;round<3;++round){
            int ids[N];for(int& i:ids)i=rng()%sectors;
            for(int i=0;i<N;i+=depth){
                auto t=std::chrono::steady_clock::now();
                f.batch(p+i*sector,ids+i,depth,depth);
                latency.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count());
            }
            for(int i=0;i<N;++i)check(*reinterpret_cast<int*>(p+i*sector)==ids[i],"tag");
        }
        std::sort(latency.begin(),latency.end());
        double us=0;for(auto v:latency)us+=v;us/=3*N;
        printf("QD=%d batch_p50_us=%.2f batch_p95_us=%.2f amort_us=%.3f IOPS=%.0f MiB/s=%.2f\n",depth,latency[latency.size()/2],latency[latency.size()*95/100],us,1e6/us,1e6/us/256);
    }
}
