#include "kv_svd_small.inc"
struct alignas(32) SvdLatentShared {
    __half lq[16][152],coord[16][152],p[16][24],b[256];
    float pv[16][152],score[256],peak[16],mass[16],alpha[16];
};
__global__ void batch_latent_attention(SvdCache c,const __half* projected,const int32_t* ids,const int32_t* steps,int cap,int n,__half* latent,float* meta){
    __shared__ SvdLatentShared sm;
    int qi=blockIdx.x,group=blockIdx.y,seg=blockIdx.z,t=threadIdx.x,lane=t&31,warp=t/32;
    int count=steps[qi*kStepCount+kStepWidth],start=c.starts[seg],end=c.starts[seg+1];
    const int32_t* selected=ids+size_t(qi)*cap;
    int lo=lower_bound_id(selected,count,start),hi=lower_bound_id(selected,count,end);
    if(hi-lo<=16)return;
    size_t base=(size_t(seg)*2+group)*n*12+qi*12;
    if(lo==hi){for(int i=t;i<12*PR;i+=128)latent[base*PR+i]=__float2half(0.f);for(int h=t;h<12;h+=128){meta[(base+h)*2]=-INFINITY;meta[(base+h)*2+1]=0;}return;}
    for(int i=t;i<16*PR;i+=128){int h=i/PR,r=i%PR;sm.lq[h][r]=h<12?projected[(base+h)*PR+r]:__float2half(0.f);sm.pv[h][r]=0;}
    if(t<16){sm.peak[t]=-INFINITY;sm.mass[t]=0;}
    __syncthreads();
    for(int first=lo;first<hi;first+=16){int m=min(16,hi-first);
        for(int i=t;i<16*PR;i+=128){int row=i/PR,r=i%PR;float value=0;if(row<m&&r<c.rank){size_t cr=coordinate_base(seg,start)+selected[first+row]-start;value=float(c.ak[resident_row(c,cr)*c.rank+r])*__half2float(((__half*)c.sak)[resident_row(c,cr)]);}sm.coord[row][r]=__float2half(value);}
        __syncthreads();
        if(warp==0){SvdMmaTile acc;acc.clear();for(int r0=0;r0<PR;r0+=16){for(int i=lane;i<256;i+=32)sm.b[i]=sm.coord[i%16][r0+i/16];
#ifdef __HIPCC__
            __builtin_amdgcn_wave_barrier();
#else
            __syncwarp();
#endif
            acc.madd(&sm.lq[0][r0],152,sm.b,16);
        }acc.store(sm.score,16);}
        __syncthreads();
        if(t<16){float peak=sm.peak[t];for(int j=0;j<m;++j)peak=fmaxf(peak,sm.score[t*16+j]*.0625f);float alpha=sm.mass[t]>0?expf(sm.peak[t]-peak):0.f,mass=sm.mass[t]*alpha;
            for(int j=0;j<16;++j){float p=j<m?expf(sm.score[t*16+j]*.0625f-peak):0.f;sm.p[t][j]=__float2half(p);mass+=p;}sm.peak[t]=peak;sm.mass[t]=mass;sm.alpha[t]=alpha;}
        __syncthreads();
        for(int i=t;i<16*PR;i+=128){int row=i/PR,r=i%PR;sm.pv[row][r]*=sm.alpha[row];float value=0;if(row<m&&r<c.rank){size_t cr=coordinate_base(seg,start)+selected[first+row]-start;value=float(c.av[resident_row(c,cr)*c.rank+r])*__half2float(((__half*)c.sav)[resident_row(c,cr)]);}sm.coord[row][r]=__float2half(value);}
        __syncthreads();
        for(int r0=warp*16;r0<PR;r0+=64){SvdMmaTile acc;acc.load(&sm.pv[0][r0],152);acc.madd(&sm.p[0][0],24,&sm.coord[0][r0],152);acc.store(&sm.pv[0][r0],152);}
        __syncthreads();
    }
    for(int i=t;i<12*PR;i+=128)latent[base*PR+i]=__float2half(sm.pv[i/PR][i%PR]);
    if(t<12){meta[(base+t)*2]=sm.peak[t];meta[(base+t)*2+1]=sm.mass[t];}
}
__global__ void merge_batch_latent(const float* values,const float* meta,const float* tail,int active,int n,float* out){
    int qi=blockIdx.x,head=blockIdx.y,d=threadIdx.x,group=head/12,h=head%12;
    const float* tp=tail+(size_t(qi)*H+head)*(HD+2);
    float maximum=tp[HD];
    for(int seg=0;seg<active;++seg){size_t i=(size_t(seg)*2+group)*n*12+qi*12+h;maximum=fmaxf(maximum,meta[i*2]);}
    float tw=tp[HD+1]>0?expf(tp[HD]-maximum):0.f,value=tw*tp[d],mass=tw*tp[HD+1];
    for(int seg=0;seg<active;++seg){size_t i=(size_t(seg)*2+group)*n*12+qi*12+h;float w=meta[i*2+1]>0?expf(meta[i*2]-maximum):0.f;value+=w*values[i*HD+d];mass+=w*meta[i*2+1];}
    out[(size_t(qi)*H+head)*HD+d]=mass>0?value/mass:0;
}

// Transpose [segment,group,query,head,rank] to a single long K dimension
// [group,query,head,segment*rank]. Weight before GEMM, without dividing by mass
// yet: keeps small balanced coordinates out of half's underflow range.
__global__ void weight_latent(const __half* latent,float* meta,const float* tail,int active,int n,__half* weighted){
    int qi=blockIdx.x,head=blockIdx.y,t=threadIdx.x,group=head/12,h=head%12;
    __shared__ float peak,mass;
    size_t local=(size_t(group)*n+qi)*12+h;
    const float* tp=tail+(size_t(qi)*H+head)*(HD+2);
    if(t==0){peak=tp[HD];for(int seg=0;seg<active;++seg){size_t i=(size_t(seg)*2+group)*n*12+qi*12+h;peak=fmaxf(peak,meta[i*2]);}
        mass=tp[HD+1]>0?tp[HD+1]*expf(tp[HD]-peak):0;
        for(int seg=0;seg<active;++seg){size_t i=(size_t(seg)*2+group)*n*12+qi*12+h;if(meta[i*2+1]>0)mass+=meta[i*2+1]*expf(meta[i*2]-peak);}
        size_t stats=size_t(active)*2*n*12*2+local*2;meta[stats]=peak;meta[stats+1]=mass;
    }
    __syncthreads();
    for(int i=t;i<active*PR;i+=128){int seg=i/PR,r=i%PR;size_t src=(size_t(seg)*2+group)*n*12+qi*12+h;float w=meta[src*2+1]>0?expf(meta[src*2]-peak):0;weighted[local*active*PR+i]=__float2half(w*__half2float(latent[src*PR+r]));}

}
__global__ void finish_weighted(const float* values,const float* meta,const float* tail,int active,int n,int parts,float* out){
    int qi=blockIdx.x,head=blockIdx.y,d=threadIdx.x,group=head/12,h=head%12;size_t local=(size_t(group)*n+qi)*12+h,stats=size_t(active)*2*n*12*2+local*2;
    const float* tp=tail+(size_t(qi)*H+head)*(HD+2);float w=tp[HD+1]>0?expf(tp[HD]-meta[stats]):0,mass=meta[stats+1];
    float value=0;for(int p=0;p<parts;++p)value+=values[((size_t(group)*parts+p)*n*12+qi*12+h)*HD+d];
    out[(size_t(qi)*H+head)*HD+d]=mass>0?(value+w*tp[d])/mass:0;
}
