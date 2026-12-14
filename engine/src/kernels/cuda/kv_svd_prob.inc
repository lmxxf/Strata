// Two bounded passes over selected cells avoid materializing and reweighting a
// [query,head,segment,rank] FP32 tensor. Softmax uses a small CTA reduction;
// probabilities live only in the current PB-query scratch, never in the KV cache.
template<bool Tail> struct alignas(32) SvdScoreShared {
    static constexpr int Stride=Tail?264:152;
    __half q[16][Stride],coord[16][Stride],b[256];float score[256];
};
template<bool Tail>
__global__ void sparse_scores(SvdCache c,const float* q,const __half* projected,const int32_t* ids,const int32_t* steps,int cap,int n,float* scores){
    __shared__ SvdScoreShared<Tail> sm;
    constexpr int width=Tail?HD:PR,stride=SvdScoreShared<Tail>::Stride;
    int qi=blockIdx.x,group=blockIdx.y,seg=Tail?*c.sealed_device:int(blockIdx.z),t=threadIdx.x,lane=t&31,warp=t/32;
    int count=steps[qi*kStepCount+kStepWidth],start=c.starts[seg];const int32_t* selected=ids+size_t(qi)*cap;
    int lo=lower_bound_id(selected,count,start),hi=Tail?count:lower_bound_id(selected,count,c.starts[seg+1]);if(lo==hi)return;
    size_t base=(size_t(seg)*2+group)*n*12+qi*12;
    for(int i=t;i<16*width;i+=128){int h=i/width,r=i%width;sm.q[h][r]=h<12?(Tail?__float2half(q[(size_t(qi)*H+group*12+h)*HD+r]):projected[(base+h)*PR+r]):__float2half(0.f);}
    __syncthreads();
    for(int first=lo;first<hi;first+=16){int m=min(16,hi-first);
        for(int i=t;i<16*width;i+=128){int row=i/width,r=i%width;float v=0;if(row<m){int local=selected[first+row]-start;size_t cr=coordinate_base(seg,start)+local;v=Tail?__half2float(((__half*)c.tail_k)[local*D+group*HD+r]):(r<c.rank?float(c.ak[resident_row(c,cr)*c.rank+r])*__half2float(((__half*)c.sak)[resident_row(c,cr)]):0.f);}sm.coord[row][r]=__float2half(v);}
        __syncthreads();
        if(warp==0){SvdMmaTile acc;acc.clear();for(int r0=0;r0<width;r0+=16){for(int i=lane;i<256;i+=32)sm.b[i]=sm.coord[i%16][r0+i/16];
#ifdef __HIPCC__
            __builtin_amdgcn_wave_barrier();
#else
            __syncwarp();
#endif
            acc.madd(&sm.q[0][r0],stride,sm.b,16);
        }acc.store(sm.score,16);}
        __syncthreads();
        for(int i=t;i<12*m;i+=128){int h=i/m,j=i%m;scores[(size_t(qi)*H+group*12+h)*cap+first+j]=sm.score[h*16+j]*.0625f;}
        __syncthreads();
    }
}
__global__ void sparse_probabilities(float* scores,const int32_t* steps,int cap,float* mass){
    __shared__ float red[256];int qi=blockIdx.x,head=blockIdx.y,t=threadIdx.x,count=steps[qi*kStepCount+kStepWidth];float* row=scores+(size_t(qi)*H+head)*cap;
    float peak=-INFINITY;for(int i=t;i<count;i+=256)peak=fmaxf(peak,row[i]);red[t]=peak;__syncthreads();
    for(int d=128;d;d/=2){if(t<d)red[t]=fmaxf(red[t],red[t+d]);__syncthreads();}peak=red[0];__syncthreads();
    float sum=0;for(int i=t;i<count;i+=256){float p=expf(row[i]-peak);row[i]=p;sum+=p;}red[t]=sum;__syncthreads();
    for(int d=128;d;d/=2){if(t<d)red[t]+=red[t+d];__syncthreads();}if(t==0)mass[size_t(qi)*H+head]=red[0];
}
template<bool Tail> struct alignas(32) SvdValueShared {static constexpr int Stride=Tail?264:152;__half p[16][24],coord[16][Stride];float result[4][256];};
template<bool Tail>
__global__ void sparse_values(SvdCache c,const float* probabilities,const int32_t* ids,const int32_t* steps,int cap,int n,int active,__half* latent,float* tail){
    __shared__ SvdValueShared<Tail> sm;
    constexpr int width=Tail?HD:PR,stride=SvdValueShared<Tail>::Stride,tiles=Tail?4:3;
    int qi=blockIdx.x,group=blockIdx.y,seg=Tail?*c.sealed_device:int(blockIdx.z),t=threadIdx.x,lane=t&31,warp=t/32;
    int count=steps[qi*kStepCount+kStepWidth],start=c.starts[seg];const int32_t* selected=ids+size_t(qi)*cap;
    int lo=lower_bound_id(selected,count,start),hi=Tail?count:lower_bound_id(selected,count,c.starts[seg+1]);
    SvdMmaTile acc[tiles];for(int k=0;k<tiles;++k)acc[k].clear();
    for(int first=lo;first<hi;first+=16){int m=min(16,hi-first);
        for(int i=t;i<256;i+=128){int h=i/16,j=i%16;sm.p[h][j]=__float2half(h<12&&j<m?probabilities[(size_t(qi)*H+group*12+h)*cap+first+j]:0.f);}
        for(int i=t;i<16*width;i+=128){int row=i/width,r=i%width;float v=0;if(row<m){int local=selected[first+row]-start;size_t cr=coordinate_base(seg,start)+local;v=Tail?__half2float(((__half*)c.tail_v)[local*D+group*HD+r]):(r<c.rank?float(c.av[resident_row(c,cr)*c.rank+r])*__half2float(((__half*)c.sav)[resident_row(c,cr)]):0.f);}sm.coord[row][r]=__float2half(v);}
        __syncthreads();
        for(int k=0;k<tiles;++k){int r0=warp*16+k*64;if(r0<width)acc[k].madd(&sm.p[0][0],24,&sm.coord[0][r0],stride);}
        __syncthreads();
    }
    for(int k=0;k<tiles;++k){int r0=warp*16+k*64;if(r0>=width)continue;acc[k].store(sm.result[warp],16);
#ifdef __HIPCC__
        __builtin_amdgcn_wave_barrier();
#else
        __syncwarp();
#endif
        for(int i=lane;i<12*16;i+=32){int h=i/16,r=r0+i%16;float v=sm.result[warp][i];
            if(Tail)tail[(size_t(qi)*H+group*12+h)*(HD+2)+r]=v;
            else latent[((size_t(group)*n+qi)*12+h)*active*PR+seg*PR+r]=__float2half(v);
        }
    }
}
__global__ void finish_probabilities(const float* values,const float* mass,const float* tail,int n,int parts,float* out){
    int qi=blockIdx.x,head=blockIdx.y,d=threadIdx.x,group=head/12,h=head%12;float value=tail[(size_t(qi)*H+head)*(HD+2)+d];
    for(int p=0;p<parts;++p)value+=values[((size_t(group)*parts+p)*n*12+qi*12+h)*HD+d];float m=mass[size_t(qi)*H+head];out[(size_t(qi)*H+head)*HD+d]=m>0?value/m:0;
}
