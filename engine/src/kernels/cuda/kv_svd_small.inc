// A far-history segment usually contributes <=16 selected cells. Avoid the
// online accumulator's full shared-memory image when a single tile suffices.
struct alignas(32) SmallLatentShared {
    union { __half q[16][152]; float result[4][256]; } reuse;
    __half coord[16][152],p[16][24],b[256];
    float score[256],peak[16],mass[16];
};
__global__ void small_latent_attention(SvdCache c,const __half* projected,const int32_t* ids,const int32_t* steps,int cap,int n,__half* latent,float* meta){
    __shared__ SmallLatentShared sm;
    int qi=blockIdx.x,group=blockIdx.y,seg=blockIdx.z,t=threadIdx.x,lane=t&31,warp=t/32;
    int count=steps[qi*kStepCount+kStepWidth],start=c.starts[seg];const int32_t* selected=ids+size_t(qi)*cap;
    int lo=lower_bound_id(selected,count,start),hi=lower_bound_id(selected,count,c.starts[seg+1]),m=hi-lo;
    if(m>16)return;size_t base=(size_t(seg)*2+group)*n*12+qi*12;
    if(m==0){for(int i=t;i<12*PR;i+=128)latent[base*PR+i]=__float2half(0.f);if(t<12){meta[(base+t)*2]=-INFINITY;meta[(base+t)*2+1]=0;}return;}
    for(int i=t;i<16*PR;i+=128){int row=i/PR,r=i%PR;sm.reuse.q[row][r]=row<12?projected[(base+row)*PR+r]:__float2half(0.f);float v=0;if(row<m&&r<c.rank){size_t cr=coordinate_base(seg,start)+selected[lo+row]-start;v=float(c.ak[resident_row(c,cr)*c.rank+r])*__half2float(((__half*)c.sak)[resident_row(c,cr)]);}sm.coord[row][r]=__float2half(v);}
    __syncthreads();
    if(warp==0){SvdMmaTile acc;acc.clear();for(int r0=0;r0<PR;r0+=16){for(int i=lane;i<256;i+=32)sm.b[i]=sm.coord[i%16][r0+i/16];
#ifdef __HIPCC__
        __builtin_amdgcn_wave_barrier();
#else
        __syncwarp();
#endif
        acc.madd(&sm.reuse.q[0][r0],152,sm.b,16);
    }acc.store(sm.score,16);}
    __syncthreads();
    if(t<16){float peak=-INFINITY;for(int j=0;j<m;++j)peak=fmaxf(peak,sm.score[t*16+j]*.0625f);float mass=0;for(int j=0;j<16;++j){float p=j<m?expf(sm.score[t*16+j]*.0625f-peak):0;sm.p[t][j]=__float2half(p);mass+=p;}sm.peak[t]=peak;sm.mass[t]=mass;}
    for(int i=t;i<16*PR;i+=128){int row=i/PR,r=i%PR;float v=0;if(row<m&&r<c.rank){size_t cr=coordinate_base(seg,start)+selected[lo+row]-start;v=float(c.av[resident_row(c,cr)*c.rank+r])*__half2float(((__half*)c.sav)[resident_row(c,cr)]);}sm.coord[row][r]=__float2half(v);}
    __syncthreads();
    for(int r0=warp*16;r0<PR;r0+=64){SvdMmaTile acc;acc.clear();acc.madd(&sm.p[0][0],24,&sm.coord[0][r0],152);acc.store(sm.reuse.result[warp],16);
#ifdef __HIPCC__
        __builtin_amdgcn_wave_barrier();
#else
        __syncwarp();
#endif
        for(int i=lane;i<12*16;i+=32)latent[(base+i/16)*PR+r0+i%16]=__float2half(sm.reuse.result[warp][i]);
    }
    if(t<12){meta[(base+t)*2]=sm.peak[t];meta[(base+t)*2+1]=sm.mass[t];}
}
