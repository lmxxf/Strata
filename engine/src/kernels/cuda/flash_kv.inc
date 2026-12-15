// Included inside strata::kernels. Serial engine, one shared cache per process.
// Per 4096-byte sector: 12 rows of K codes, V codes, K scales, V scales.
__device__ inline size_t resident_row(const SvdCache& c,size_t row){
    if(!c.sector_map)return row;
    int off=int(row%4096);
    return c.sector_map[(row/4096)*342+off/12]*12+off%12;
}
#ifdef STRATA_FLASH_WIN
namespace flash {
using namespace flashkv;
constexpr int stage=8192, span=count*sector;
void gpu(hipError_t rc){if(rc!=hipSuccess){fprintf(stderr,"FlashKV GPU %s\n",hipGetErrorString(rc));abort();}}
__global__ void pack(SvdCache c,char* p){
    int s=blockIdx.x;
    for(int i=threadIdx.x;i<sector;i+=256){
        int row=i<3432?(i%1716)/143:((i-3432)%24)/2;
        int k=s*12+row;
        char b=0;
        if(k<4096 && i<3480){
            if(i<3432)b=(i<1716?c.ak:c.av)[k*143+i%143];
            else b=((char*)(i<3456?c.sak:c.sav))[k*2+i%2];
        }
        p[s*sector+i]=b;
    }
}
__global__ void install(const char* p,const int* dest,SvdCache c,int* table,int base){
    int j=blockIdx.x;
    p+=j*sector;
    // Read batches carry (local sector, slot) in otherwise unused padding.
    const int* meta=(const int*)(p+3480);
    int slot=dest?dest[j]:meta[1], row=slot*12;
    if(!threadIdx.x)table[dest?base+j:meta[0]]=slot;
    for(int i=threadIdx.x;i<1716;i+=256){
        c.ak[row*143+i]=p[i];c.av[row*143+i]=p[1716+i];
    }
    if(threadIdx.x<12){
        c.sak[row+threadIdx.x]=((const uint16_t*)(p+3432))[threadIdx.x];
        c.sav[row+threadIdx.x]=((const uint16_t*)(p+3456))[threadIdx.x];
    }
}
__device__ inline void mark_row(SvdCache c,const int* ids,const int* steps,unsigned* bits){
    int sealed=*c.sealed_device; // never freeze the document length in a graph
    int end=c.starts[sealed];
    for(int i=threadIdx.x;i<steps[kStepWidth];i+=256){
        int t=ids[i];
        if(t<0||t>=end)continue;
        int s=min(sealed-1,t/4096);
        while(s+1<sealed&&c.starts[s+1]<=t)++s;
        int ix=s*count+(t-c.starts[s])/12;
        atomicOr(bits+ix/32,1u<<(ix%32));
    }
}
// A single decode row fits in LDS. The existing segment sync is the host
// visibility barrier. Never perform atomics on a PCIe-mapped allocation.
__global__ void mark_mapped(SvdCache c,const int* ids,const int* steps,unsigned* out,int words){
    extern __shared__ unsigned bits[];
    for(int i=threadIdx.x;i<words;i+=256)bits[i]=0;
    __syncthreads();
    mark_row(c,ids,steps,bits);
    __syncthreads();
    for(int i=threadIdx.x;i<words;i+=256)out[i]=bits[i];
}
__global__ void mark(SvdCache c,const int* ids,const int* steps,int cap,unsigned* bits){
    int q=blockIdx.x;
    mark_row(c,ids+q*cap,steps+q*kStepCount,bits);
}
// Copy only question-selected rows into the decode pool. No host payload.
__global__ void warm_rows(SvdCache full,SvdCache pool,const int2* pairs,int* table){
    const int2 item=pairs[blockIdx.x];
    const int local=(item.x%count)*12;
    const int src=(item.x/count)*4096+local, dst=item.y*12;
    if(!threadIdx.x)table[item.x]=item.y;
    const int rows=min(12,4096-local);
    for(int j=threadIdx.x;j<rows*143;j+=256){
        pool.ak[dst*143+j]=full.ak[src*143+j];
        pool.av[dst*143+j]=full.av[src*143+j];
    }
    if(threadIdx.x<rows){
        pool.sak[dst+threadIdx.x]=full.sak[src+threadIdx.x];
        pool.sav[dst+threadIdx.x]=full.sav[src+threadIdx.x];
    }
}
// File order: segment, layer, sector. Rehydrate a contiguous prefix without
// admitting it to the decode clock or touching the resident bases and tail.
__global__ void restore_rows(const char* p,int8_t* loan,size_t rows,int first){
    int ix=first+blockIdx.x;
    int layer=(ix/count)%12, local=(ix%count)*12;
    int row=(ix/(count*12))*4096+local;
    int n=min(12,4096-local);
    auto ak=loan+size_t(layer)*rows*290;
    auto av=ak+rows*143;
    auto sak=(uint16_t*)(av+rows*143);
    p+=blockIdx.x*sector;
    for(int j=threadIdx.x;j<n*143;j+=256){
        ak[row*143+j]=p[j];av[row*143+j]=p[1716+j];
    }
    if(threadIdx.x<n){
        sak[row+threadIdx.x]=((const uint16_t*)(p+3432))[threadIdx.x];
        sak[rows+row+threadIdx.x]=((const uint16_t*)(p+3456))[threadIdx.x];
    }
}
// A single outstanding prediction per serial segment. The DMA node
// precedes this mapped, aligned word on the same stream. No host callback.
__global__ void publish_ready(volatile unsigned* word){
    __threadfence_system();
    *word=1;
}
struct Cache {
    uint16_t* projection=nullptr;
    unsigned char distance[12]={};
    unsigned *forecast=nullptr,*ready_dev=nullptr;
    volatile LONG* ready_host=nullptr;
    int forecast_layer=0;
    long long published=0,completed_early=0;
    void load_lens(){
        if(svd_lens.empty())return;
        auto f=std::fopen(svd_lens.c_str(),"rb");
        std::vector<uint16_t> v(size_t(12)*512*2560);
        check(f && fread(distance,1,12,f)==12 && fread(v.data(),2,v.size(),f)==v.size()
            && fgetc(f)==EOF,"invalid projection file");
        fclose(f);
        for(auto d:distance)check(d==1 || d==2,"invalid delay");
        gpu(hipMalloc(&projection,v.size()*2));
        gpu(hipMemcpy(projection,v.data(),v.size()*2,hipMemcpyHostToDevice));
        gpu(hipHostMalloc(&forecast,((stride+31)/32)*4,hipHostMallocDefault));
        void* host_word=nullptr;
        unsigned flags=hipHostMallocMapped;
#ifdef __HIPCC__
        // WDDM mapped doorbells must be coherent across GPU stores and CPU polling.
        flags|=hipHostMallocCoherent;
#endif
        gpu(hipHostMalloc(&host_word,64,flags));
        ready_host=(volatile LONG*)host_word;
        gpu(hipHostGetDevicePointer((void**)&ready_dev,host_word,0));
        pred.reserve(1024);
        fprintf(stderr,"FlashKV lens: 12 BF16 matrices, mapped notification, 13 graphs\n");
    }
    void forecast_read(){
        auto until=GetTickCount64()+15000;
        for(unsigned i=0;!InterlockedCompareExchange(ready_host,0,0);++i){
            if((i&4095)==0){
                check(GetTickCount64()<until,"forecast timeout");
                SwitchToThread();
            }else YieldProcessor();
        }
        // Only this worker writes pred/look. The CPU demand path does not
        // evict or publish map entries before wait() observes completion.
        const int base=forecast_layer*stride;
        for(int i=0;i<(stride+31)/32;++i)for(unsigned v=forecast[i];v;v&=v-1){
            unsigned long b;_BitScanForward(&b,v);
            int key=base+i*32+b;
            if(map[key]<0 && pred.size()<1024)pred.push_back(key);
        }
        stats[1].issued+=pred.size();
        ++published;
    }
    int8_t* loan=nullptr;
    long long full_calls=0,warmed=0,writes=0;
    // RAM metadata is layer-major; file is segment-major, matching seal_many.
    int physical(int key)const{
        int local=key%stride;
        return ((local/count)*12+key/stride)*count+local%count;
    }
    SvdCache resident(SvdCache c)const{
        size_t n=c.coordinate_rows;
        c.ak=loan+size_t(c.disk_layer)*290*n;
        c.av=c.ak+143*n;
        c.sak=(uint16_t*)(c.av+143*n);
        c.sav=c.sak+n;c.sector_map=nullptr;
        return c;
    }
    int stride,slots,users=0,hand=0;
    File disk;
    SvdCache pool;
    std::vector<int> map,owner,pred;
    std::vector<unsigned> age;
    unsigned epoch=0;
    char *host,*dev;
    int *dst,*table;
    unsigned *bits,*mask,*mapped_mask=nullptr;
    char* mapped_stage=nullptr;
    std::thread worker;
    std::mutex mutex;
    std::condition_variable wake;
    int job=-1; // -1 idle, -2 stop, -3 prediction, otherwise sector for write
    std::vector<int> keys,misses,read,targets,ready;

    void submit(int key){
        std::lock_guard<std::mutex> lock(mutex);
        job=key;wake.notify_one();
    }
    void service(){
        std::unique_lock<std::mutex> lock(mutex);
        for(;;){
            wake.wait(lock,[this]{return job!=-1;});
            int key=job;
            if(key==-2)return;
            lock.unlock();
            if(key==-4)forecast_read();
            if(key==-3 || key==-4){
                auto offsets=pred;
                for(auto& k:offsets)k=physical(k);
                if(!offsets.empty())disk.batch(look(),offsets.data(),int(offsets.size()));
            }
            else disk.batch(host+stage*sector,&key,1,1,true,span);
            lock.lock();job=-1;wake.notify_one();
        }
    }
    struct Stats {long long hit=0,miss=0,issued=0,useful=0,calls=0;} stats[2];
    explicit Cache(int segments):stride(segments*count),slots(svd_pool_mib*256),
        disk(svd_disk,size_t(stride)*12*sector),map(stride*12,-1),owner(slots,-1),age(slots){
        check(slots>=stride,"pool must fit one QSA layer");
        // 32 MiB reads, one segment write, and a separate 2 MiB lookahead.
        size_t bytes=(stage+count+1024)*sector;
        host=(char*)VirtualAlloc(nullptr,bytes,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
        check(host!=nullptr,"pinned staging");
#ifdef __HIPCC__
        gpu(hipHostRegister(host,bytes,hipHostRegisterDefault));
#else
        gpu(cudaHostRegister(host,bytes,cudaHostRegisterMapped));
#endif
        gpu(hipMalloc(&dev,stage*sector));gpu(hipMalloc(&dst,stage*sizeof(int)));
        gpu(hipMalloc(&table,12*stride*sizeof(int)));gpu(hipMalloc(&bits,((stride+31)/32)*4));
        // The 1M decode mask fits in shared memory. Large contexts retain
        // the batched copy path when the bitset exceeds 32 KiB.
        unsigned mask_flags=hipHostMallocDefault;
        if((stride+31)/32<=8192){
            mask_flags=hipHostMallocMapped;
#ifdef __HIPCC__
            mask_flags|=hipHostMallocCoherent;
#endif
        }
        gpu(hipHostGetDevicePointer((void**)&mapped_stage,host,0));
        gpu(hipHostMalloc(&mask,((stride+31)/32)*4,mask_flags));
        if(mask_flags)gpu(hipHostGetDevicePointer((void**)&mapped_mask,mask,0));
        if(mapped_mask||mapped_stage)fprintf(stderr,"FlashKV direct mask=%d install=%d\n",!!mapped_mask,!!mapped_stage);
        gpu(hipMalloc(&pool.ak,slots*1716));gpu(hipMalloc(&pool.av,slots*1716));
        gpu(hipMalloc(&pool.sak,slots*24));gpu(hipMalloc(&pool.sav,slots*24));
        keys.reserve(stride);misses.reserve(stride);
        read.reserve(stage);targets.reserve(stage);ready.reserve(stage);
        load_lens();
        worker=std::thread([this]{service();});
        fprintf(stderr,"FlashKV global slots=%d pinned=%zu bytes stride=%d\n",slots,bytes,stride);
    }
    void wait(){
        std::unique_lock<std::mutex> lock(mutex);
        wake.wait(lock,[this]{return job==-1;});
    }
    void report(){
        wait();
        if(projection)fprintf(stderr,"FlashKV lens published=%lld completed_before_resolve=%lld\n",published,completed_early);
        for(int i=0;i<2;++i){
            auto& a=stats[i];
            fprintf(stderr,"FlashKV %s calls=%lld hit=%lld miss=%lld predicted=%lld useful=%lld\n",
                i?"decode":"prompt",a.calls,a.hit,a.miss,a.issued,a.useful);
        }
    }
    ~Cache(){
        report();submit(-2);worker.join();
        if(projection){(void)hipFree(projection);(void)hipHostFree(forecast);(void)hipHostFree((void*)ready_host);}
        (void)hipFree(dev);(void)hipFree(dst);(void)hipFree(table);(void)hipFree(bits);(void)hipHostFree(mask);
        (void)hipFree(pool.ak);(void)hipFree(pool.av);(void)hipFree(pool.sak);(void)hipFree(pool.sav);
        (void)hipHostUnregister(host);VirtualFree(host,0,MEM_RELEASE);
    }
    int place(int key){
        if(map[key]>=0){age[map[key]]=epoch;return map[key];}
        // Second chance clock. Never evict a sector pinned by this request.
        for(;;){
            int j=hand;hand=(hand+1)%slots;
            if(age[j]==epoch)continue;
            if(age[j]){age[j]=0;continue;}
            if(owner[j]>=0)map[owner[j]]=-1;
            owner[j]=key;age[j]=epoch;return map[key]=j;
        }
    }
    void upload(SvdCache& c){c.sector_map=table+c.disk_layer*stride;c.ak=pool.ak;c.av=pool.av;c.sak=pool.sak;c.sav=pool.sav;}
    void seal(SvdCache c,hipStream_t cs){
        int key=c.disk_layer*stride+c.sealed*count;
        if(loan){
            auto f=resident(c);
            const size_t r=size_t(c.sealed)*4096;
            gpu(hipMemcpyAsync(f.ak+r*143,c.ak,4096*143,hipMemcpyDeviceToDevice,cs));
            gpu(hipMemcpyAsync(f.av+r*143,c.av,4096*143,hipMemcpyDeviceToDevice,cs));
            gpu(hipMemcpyAsync(f.sak+r,c.sak,8192,hipMemcpyDeviceToDevice,cs));
            gpu(hipMemcpyAsync(f.sav+r,c.sav,8192,hipMemcpyDeviceToDevice,cs));
        }
        ++epoch;
        pack<<<count,256,0,cs>>>(c,dev);
        std::vector<int> target(count);
        for(int i=0;i<count;++i)target[i]=place(key+i);
        gpu(hipMemcpyAsync(dst,target.data(),count*4,hipMemcpyHostToDevice,cs));
        install<<<count,256,0,cs>>>(dev,dst,pool,table,key);
        wait();pred.clear();
        char* p=host+stage*sector;
        gpu(hipMemcpyAsync(p,dev,span,hipMemcpyDeviceToHost,cs));gpu(hipStreamSynchronize(cs));
        ++writes;submit(physical(key));
    }
    void enqueue_mask(const SvdCache& c,const int* ids,const int* steps,int cap,int n,hipStream_t cs){
        int words=(stride+31)/32;
        if(mapped_mask && n==1 && cap==0){
            mark_mapped<<<1,256,words*4,cs>>>(c,ids,steps,mapped_mask,words);
            return;
        }
        gpu(hipMemsetAsync(bits,0,words*4,cs));
        mark<<<n,256,0,cs>>>(c,ids,steps,cap,bits);
        gpu(hipMemcpyAsync(mask,bits,words*4,hipMemcpyDeviceToHost,cs));
    }
    const std::vector<int>& select(const SvdCache& c,const int* ids,const int* steps,int cap,int n,hipStream_t cs){
        if(ids){enqueue_mask(c,ids,steps,cap,n,cs);gpu(hipStreamSynchronize(cs));}
        int words=(c.sealed*count+31)/32;
        keys.clear();
        for(int i=0;i<words;++i)for(unsigned v=mask[i];v;v&=v-1){
            unsigned long b;_BitScanForward(&b,v);keys.push_back(c.disk_layer*stride+i*32+b);
        }
        return keys;
    }
    char* look(){return host+(stage+count)*sector;}
    void predict(const SvdCache& c,const int* ids,const int* steps,hipStream_t cs){
        wait();pred.clear();
        for(int k:select(c,ids,steps,0,1,cs))if(map[k]<0&&pred.size()<1024)pred.push_back(k);
        stats[1].issued+=pred.size();
        if(!pred.empty())submit(-3);
    }
    void full_prompt(SvdCache& c,const int* ids,const int* steps,int cap,int n,hipStream_t cs){
        c=resident(c);++full_calls;
        if(!c.sealed || n>256)return;
        // Bound warmup by the most recent 16 queries of a short final chunk.
        int skip=std::max(0,n-16);
        select(c,ids+size_t(skip)*cap,steps+skip*kStepCount,cap,n-skip,cs);
        ++epoch;
        for(int k:keys)if(map[k]>=0)age[map[k]]=epoch;
        std::vector<int2> pairs;
        for(int k:keys)if(map[k]<0)pairs.push_back(make_int2(k%stride,place(k)));
        if(pairs.empty())return;
        warmed+=pairs.size();
        gpu(hipMemcpyAsync(dev,pairs.data(),pairs.size()*sizeof(int2),hipMemcpyHostToDevice,cs));
        warm_rows<<<int(pairs.size()),256,0,cs>>>(c,pool,(const int2*)dev,table+c.disk_layer*stride);
    }
    void resolve(SvdCache& c,const int* ids,const int* steps,int cap,int n,hipStream_t cs){
        if(!c.sealed)return;
        if(projection && !ids){
            std::lock_guard<std::mutex> lock(mutex);
            completed_early+=job==-1;
        }
        select(c,ids,steps,cap,n,cs);
        ++epoch;
        auto& a=stats[n==1];++a.calls;
        misses.clear();
        for(int k:keys)if(map[k]>=0){age[map[k]]=epoch;++a.hit;}else misses.push_back(k);
        a.miss+=misses.size();
        wait();
        for(size_t off=0;off<misses.size();off+=stage){
            int m=int(std::min<size_t>(stage,misses.size()-off));
            read.clear();targets.clear();ready.clear();
            for(int i=0;i<m;++i){
                int k=misses[off+i];auto it=std::lower_bound(pred.begin(),pred.end(),k);
                if(it!=pred.end()&&*it==k)ready.push_back(k);
                else {read.push_back(physical(k));targets.push_back(place(k));}
            }
            if(!read.empty())disk.batch(host,read.data(),int(read.size()),64,false,sector,n>1);
            for(int k:ready){
                size_t j=std::lower_bound(pred.begin(),pred.end(),k)-pred.begin();
                memcpy(host+targets.size()*sector,look()+j*sector,sector);
                targets.push_back(place(k));++a.useful;
            }
            for(int j=0;j<m;++j){
                int* meta=(int*)(host+j*sector+3480);
                meta[0]=owner[targets[j]]-c.disk_layer*stride;meta[1]=targets[j];
            }
            // This region is consumed before the next segment sync. The
            // IO worker has separate, non-overlapping lookahead storage.
            const bool direct=mapped_stage && !ids;
            if(!direct)gpu(hipMemcpyAsync(dev,host,m*sector,hipMemcpyHostToDevice,cs));
            install<<<m,256,0,cs>>>(direct?mapped_stage:dev,nullptr,pool,table+c.disk_layer*stride,0);
            if(off+stage<misses.size())gpu(hipStreamSynchronize(cs));
        }
        pred.clear();
        upload(c);
    }
};
static Cache* cache=nullptr;
}
const uint16_t* svd_lens_weights(int target,int d){
    auto& f=*flash::cache;
    return f.distance[target/4]==d ? f.projection+size_t(target/4)*2560*512 : nullptr;
}
void svd_lens_arm(const SvdCache& c){
    if(!c.sealed)return;
    auto& f=*flash::cache;
    f.wait();f.pred.clear();
    f.forecast_layer=c.disk_layer;
    InterlockedExchange(f.ready_host,0);
    f.submit(-4);
}
void svd_lens_publish(const SvdCache& c,const int* ids,const int* steps,void* stream){
    auto& f=*flash::cache;auto cs=(hipStream_t)stream;
    const size_t bytes=((f.stride+31)/32)*4;
    flash::gpu(hipMemsetAsync(f.bits,0,bytes,cs));
    flash::mark<<<1,256,0,cs>>>(c,ids,steps,0,f.bits);
    flash::gpu(hipMemcpyAsync(f.forecast,f.bits,bytes,hipMemcpyDeviceToHost,cs));
    flash::publish_ready<<<1,1,0,cs>>>(f.ready_dev);
}
void svd_mark_mask(const SvdCache& c,const int* ids,const int* steps,void* cs){
    flash::cache->enqueue_mask(c,ids,steps,0,1,(hipStream_t)cs);
}
void svd_resolve_mask(const SvdCache& source,void* cs){
    auto c=source;
    flash::cache->resolve(c,nullptr,nullptr,0,1,(hipStream_t)cs);
}
void svd_flush_writes(){
    auto& f=*flash::cache;f.wait();
    flashkv::check(FlushFileBuffers(f.disk.file),"flush");
}
void svd_borrow_coordinates(void* base,const SvdCache& layout){
    auto& f=*flash::cache;
    f.wait();f.loan=(int8_t*)base;f.full_calls=f.warmed=f.writes=0;
    int total=layout.sealed*12*flashkv::count;
    if(!total)return;
    auto start=std::chrono::steady_clock::now();
    flash::gpu(hipDeviceSynchronize());
    for(int first=0;first<total;first+=flash::stage){
        int n=std::min(flash::stage,total-first);
        f.disk.batch(f.host,&first,1,1,false,n*flashkv::sector);
        flash::gpu(hipMemcpy(f.dev,f.host,n*flashkv::sector,hipMemcpyHostToDevice));
        flash::restore_rows<<<n,256>>>(f.dev,f.loan,layout.coordinate_rows,first);
        flash::gpu(hipDeviceSynchronize());
    }
    fprintf(stderr,"FlashKV restore segments=%d bytes=%llu ms=%.3f\n",layout.sealed,
        (unsigned long long)total*flashkv::sector,
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
}
void svd_return_coordinates(){
    auto& f=*flash::cache;
    flash::gpu(hipDeviceSynchronize());
    svd_flush_writes();
    f.loan=nullptr;
    fprintf(stderr,"FlashKV resident calls=%lld writes=%lld warmed=%lld prompt_disk_misses_cumulative=%lld\n",
        f.full_calls,f.writes,f.warmed,f.stats[0].miss);
}
void svd_disk_report(){if(flash::cache)flash::cache->report();}
// Predict against the target layer's already published prefix, not a
// not-yet-pooled fourth token. The scratch is idle until the next install.
__global__ void previous_step(const int* in,int* out){
    int n=max(1,in[kStepNKv]-1);
    out[kStepPos]=n-1;out[kStepNKv]=n;out[kStepNBid]=n/4;out[kStepWidth]=min(n,2051);
}
const int* svd_previous_step(const int* in,void* stream){
    previous_step<<<1,1,0,(hipStream_t)stream>>>(in,flash::cache->dst);
    return flash::cache->dst;
}
void svd_predict_read(const SvdCache& c,const int* ids,const int* steps,void* cs){
    flash::cache->predict(c,ids,steps,(hipStream_t)cs);
}
#endif
