// Compact the actually selected query/segment pairs on-device. A persistent
// grid visits only these pairs; no per-query all-segment Q/B projection occurs.
__global__ void make_sparse_pairs(SvdCache c,const int32_t* ids,const int32_t* steps,int cap,int n,int4* temp,int4* pairs,int* meta){
    int qi=blockIdx.x*blockDim.x+threadIdx.x;if(qi>=n)return;
    int count=steps[qi*kStepCount+kStepWidth],sealed=*c.sealed_device,num=0;const int32_t* selected=ids+size_t(qi)*cap;
    for(int lo=0;lo<count;){int token=selected[lo],left=0,right=sealed+1;while(left<right){int mid=(left+right)/2;if(c.starts[mid]<=token)left=mid+1;else right=mid;}
        int seg=left-1,hi=seg==sealed?count:lower_bound_id(selected,count,c.starts[seg+1]);temp[size_t(qi)*(c.segments+1)+num++]=make_int4(qi,seg,lo,hi);lo=hi;
    }
    int base=atomicAdd(meta,num);meta[1+qi*2]=base;meta[2+qi*2]=num;
    for(int i=0;i<num;++i)pairs[base+i]=temp[size_t(qi)*(c.segments+1)+i];
}
struct alignas(32) SvdSealedShared {
    __half lq[16][152],coord[16][152],p[16][24],a[4][256],b[4][256];
    float pv[16][152],tmp[4][256];
    float peak[16],mass[16],global_peak[16],global_mass[16],alpha[16],beta[16];
};
__device__ __forceinline__ void sparse_one_pair(SvdCache c,const float* q,const int32_t* ids,const int32_t* steps,int cap,float* out,int4 record,int task){
    __shared__ SvdSealedShared sm;
    int qi=record.x,group=blockIdx.y,t=threadIdx.x,lane=t&31,warp=t/32;
    int count=steps[qi*kStepCount+kStepWidth],sealed=*c.sealed_device;
    const int32_t* selected=ids+size_t(qi)*cap;
    const float* query=q+(size_t(qi)*H+group*12)*HD;
    float final[4][8]={};
    if(t<16){sm.global_peak[t]=-INFINITY;sm.global_mass[t]=0;}
    __syncthreads();
    for(int lo=record.z;lo<record.w;){
        int seg=record.y,start=c.starts[seg];bool tail=false;
        int hi=record.w;
        int width=tail?HD:144;
        // Project all twelve heads using matrix units; basis stays in the GPU's
        // cache across CTAs rather than per-head scalar dot products.
        if(tail){for(int i=t;i<16*HD;i+=128)sm.lq[i/HD][i%HD]=__float2half(i/HD<12?query[(i/HD)*HD+i%HD]:0.f);}
        else{
            for(int r0=warp*16;r0<144;r0+=64){
                SvdMmaTile acc;acc.clear();
                for(int d0=0;d0<HD;d0+=16){
                    for(int i=lane;i<256;i+=32){int row=i/16,col=i%16,r=r0+col;
                        sm.a[warp][i]=__float2half(row<12?query[row*HD+d0+col]:0.f);
                        sm.b[warp][i]=__float2half(r<c.rank?float(c.bk[(size_t(seg)*c.rank+r)*D+group*HD+d0+row])*__half2float(((__half*)c.sbk)[seg*c.rank+r]):0.f);
                    }
#ifdef __HIPCC__
                    __builtin_amdgcn_wave_barrier();
#else
                    __syncwarp();
#endif
                    acc.madd(sm.a[warp],16,sm.b[warp],16);
                }
                acc.store(sm.tmp[warp],16);
#ifdef __HIPCC__
                __builtin_amdgcn_wave_barrier();
#else
                __syncwarp();
#endif
                for(int i=lane;i<256;i+=32)sm.lq[i/16][r0+i%16]=__float2half(sm.tmp[warp][i]);
            }
        }
        for(int i=t;i<16*144;i+=128)sm.pv[i/144][i%144]=0;
        if(t<16){sm.peak[t]=-INFINITY;sm.mass[t]=0;}
        __syncthreads();
        for(int first=lo;first<hi;first+=16){
            int n=min(16,hi-first);
            for(int i=t;i<16*width;i+=128){int row=i/width,r=i%width;float v=0;
                if(row<n){int local=selected[first+row]-start;size_t cr=coordinate_base(seg,start)+local;
                    v=tail?__half2float(((__half*)c.tail_k)[local*D+group*HD+r]):(r<c.rank?float(c.ak[resident_row(c,cr)*c.rank+r])*__half2float(((__half*)c.sak)[resident_row(c,cr)]):0.f);
                }sm.coord[row][r]=__float2half(v);
            }
            __syncthreads();
            if(warp==0){
                SvdMmaTile score;score.clear();
                for(int r0=0;r0<width;r0+=16){
                    for(int i=lane;i<256;i+=32)sm.b[0][i]=sm.coord[i%16][r0+i/16];
#ifdef __HIPCC__
                    __builtin_amdgcn_wave_barrier();
#else
                    __syncwarp();
#endif
                    score.madd(&sm.lq[0][r0],152,sm.b[0],16);
                }
                score.store(sm.tmp[0],16);
            }
            __syncthreads();
            if(t<16){
                float peak=sm.peak[t];for(int j=0;j<n;++j)peak=fmaxf(peak,sm.tmp[0][t*16+j]*.0625f);
                float alpha=sm.mass[t]>0?expf(sm.peak[t]-peak):0.f,mass=sm.mass[t]*alpha;
                for(int j=0;j<16;++j){float p=j<n?expf(sm.tmp[0][t*16+j]*.0625f-peak):0.f;sm.p[t][j]=__float2half(p);mass+=p;}
                sm.peak[t]=peak;sm.mass[t]=mass;sm.alpha[t]=alpha;
            }
            __syncthreads();
            for(int i=t;i<16*width;i+=128){int row=i/width,r=i%width;sm.pv[row][r]*=sm.alpha[row];float v=0;
                if(row<n){int local=selected[first+row]-start;size_t cr=coordinate_base(seg,start)+local;
                    v=tail?__half2float(((__half*)c.tail_v)[local*D+group*HD+r]):(r<c.rank?float(c.av[resident_row(c,cr)*c.rank+r])*__half2float(((__half*)c.sav)[resident_row(c,cr)]):0.f);
                }sm.coord[row][r]=__float2half(v);
            }
            __syncthreads();
            for(int r0=warp*16;r0<width;r0+=64){SvdMmaTile val;val.load(&sm.pv[0][r0],152);val.madd(&sm.p[0][0],24,&sm.coord[0][r0],152);val.store(&sm.pv[0][r0],152);}
            __syncthreads();
        }
        if(t<16){float peak=fmaxf(sm.global_peak[t],sm.peak[t]);sm.alpha[t]=sm.global_mass[t]>0?expf(sm.global_peak[t]-peak):0.f;sm.beta[t]=sm.mass[t]>0?expf(sm.peak[t]-peak):0.f;sm.global_mass[t]=sm.global_mass[t]*sm.alpha[t]+sm.mass[t]*sm.beta[t];sm.global_peak[t]=peak;}
        __syncthreads();
        for(int tile=0;tile<4;++tile){int d0=warp*64+tile*16;
            if(tail){for(int i=lane;i<256;i+=32)sm.tmp[warp][i]=sm.pv[i/16][d0+i%16];}
            else{
                SvdMmaTile val;val.clear();
                for(int r0=0;r0<144;r0+=16){
                    for(int i=lane;i<256;i+=32){int row=i/16,col=i%16,r=r0+row;
                        sm.a[warp][i]=__float2half(sm.pv[row][r0+col]);
                        sm.b[warp][i]=__float2half(r<c.rank?float(c.bv[(size_t(seg)*c.rank+r)*D+group*HD+d0+col])*__half2float(((__half*)c.sbv)[seg*c.rank+r]):0.f);
                    }
#ifdef __HIPCC__
                    __builtin_amdgcn_wave_barrier();
#else
                    __syncwarp();
#endif
                    val.madd(sm.a[warp],16,sm.b[warp],16);
                }
                val.store(sm.tmp[warp],16);
            }
#ifdef __HIPCC__
            __builtin_amdgcn_wave_barrier();
#else
            __syncwarp();
#endif
            for(int i=lane,j=0;i<256;i+=32,++j){int row=i/16;final[tile][j]=final[tile][j]*sm.alpha[row]+sm.tmp[warp][i]*sm.beta[row];}
        }
        __syncthreads();lo=hi;
    }
    for(int tile=0;tile<4;++tile)for(int i=lane,j=0;i<256;i+=32,++j){int row=i/16;if(row<12){size_t base=(size_t(task)*H+group*12+row)*(true?HD+2:HD);out[base+warp*64+tile*16+i%16]=true?final[tile][j]:(sm.global_mass[row]>0?final[tile][j]/sm.global_mass[row]:0.f);}}
    if(true&&t<12){size_t base=(size_t(task)*H+group*12+t)*(HD+2);out[base+HD]=sm.global_peak[t];out[base+HD+1]=sm.global_mass[t];}
}
__device__ __forceinline__ void sparse_one_tail(SvdCache c,const float* q,const int32_t* ids,const int32_t* steps,int cap,float* out,int4 record,int task){
    __shared__ SvdPromptShared sm;
    int qi=record.x,group=blockIdx.y,t=threadIdx.x,lane=t&31,warp=t/32;
    int count=steps[qi*kStepCount+kStepWidth],sealed=*c.sealed_device;
    const int32_t* selected=ids+size_t(qi)*cap;
    const float* query=q+(size_t(qi)*H+group*12)*HD;
    float final[4][8]={};
    if(t<16){sm.global_peak[t]=-INFINITY;sm.global_mass[t]=0;}
    __syncthreads();
    for(int lo=record.z;lo<record.w;){
        int seg=record.y,start=c.starts[seg];bool tail=true;
        int hi=record.w;
        int width=tail?HD:144;
        // Project all twelve heads using matrix units; basis stays in the GPU's
        // cache across CTAs rather than per-head scalar dot products.
        if(tail){for(int i=t;i<16*HD;i+=128)sm.lq[i/HD][i%HD]=__float2half(i/HD<12?query[(i/HD)*HD+i%HD]:0.f);}
        else{
            for(int r0=warp*16;r0<144;r0+=64){
                SvdMmaTile acc;acc.clear();
                for(int d0=0;d0<HD;d0+=16){
                    for(int i=lane;i<256;i+=32){int row=i/16,col=i%16,r=r0+col;
                        sm.a[warp][i]=__float2half(row<12?query[row*HD+d0+col]:0.f);
                        sm.b[warp][i]=__float2half(r<c.rank?float(c.bk[(size_t(seg)*c.rank+r)*D+group*HD+d0+row])*__half2float(((__half*)c.sbk)[seg*c.rank+r]):0.f);
                    }
#ifdef __HIPCC__
                    __builtin_amdgcn_wave_barrier();
#else
                    __syncwarp();
#endif
                    acc.madd(sm.a[warp],16,sm.b[warp],16);
                }
                acc.store(sm.tmp[warp],16);
#ifdef __HIPCC__
                __builtin_amdgcn_wave_barrier();
#else
                __syncwarp();
#endif
                for(int i=lane;i<256;i+=32)sm.lq[i/16][r0+i%16]=__float2half(sm.tmp[warp][i]);
            }
        }
        for(int i=t;i<16*HD;i+=128)sm.pv[i/HD][i%HD]=0;
        if(t<16){sm.peak[t]=-INFINITY;sm.mass[t]=0;}
        __syncthreads();
        for(int first=lo;first<hi;first+=16){
            int n=min(16,hi-first);
            for(int i=t;i<16*width;i+=128){int row=i/width,r=i%width;float v=0;
                if(row<n){int local=selected[first+row]-start;size_t cr=coordinate_base(seg,start)+local;
                    v=tail?__half2float(((__half*)c.tail_k)[local*D+group*HD+r]):(r<c.rank?float(c.ak[resident_row(c,cr)*c.rank+r])*__half2float(((__half*)c.sak)[resident_row(c,cr)]):0.f);
                }sm.coord[row][r]=__float2half(v);
            }
            __syncthreads();
            if(warp==0){
                SvdMmaTile score;score.clear();
                for(int r0=0;r0<width;r0+=16){
                    for(int i=lane;i<256;i+=32)sm.b[0][i]=sm.coord[i%16][r0+i/16];
#ifdef __HIPCC__
                    __builtin_amdgcn_wave_barrier();
#else
                    __syncwarp();
#endif
                    score.madd(&sm.lq[0][r0],264,sm.b[0],16);
                }
                score.store(sm.tmp[0],16);
            }
            __syncthreads();
            if(t<16){
                float peak=sm.peak[t];for(int j=0;j<n;++j)peak=fmaxf(peak,sm.tmp[0][t*16+j]*.0625f);
                float alpha=sm.mass[t]>0?expf(sm.peak[t]-peak):0.f,mass=sm.mass[t]*alpha;
                for(int j=0;j<16;++j){float p=j<n?expf(sm.tmp[0][t*16+j]*.0625f-peak):0.f;sm.p[t][j]=__float2half(p);mass+=p;}
                sm.peak[t]=peak;sm.mass[t]=mass;sm.alpha[t]=alpha;
            }
            __syncthreads();
            for(int i=t;i<16*width;i+=128){int row=i/width,r=i%width;sm.pv[row][r]*=sm.alpha[row];float v=0;
                if(row<n){int local=selected[first+row]-start;size_t cr=coordinate_base(seg,start)+local;
                    v=tail?__half2float(((__half*)c.tail_v)[local*D+group*HD+r]):(r<c.rank?float(c.av[resident_row(c,cr)*c.rank+r])*__half2float(((__half*)c.sav)[resident_row(c,cr)]):0.f);
                }sm.coord[row][r]=__float2half(v);
            }
            __syncthreads();
            for(int r0=warp*16;r0<width;r0+=64){SvdMmaTile val;val.load(&sm.pv[0][r0],264);val.madd(&sm.p[0][0],24,&sm.coord[0][r0],264);val.store(&sm.pv[0][r0],264);}
            __syncthreads();
        }
        if(t<16){float peak=fmaxf(sm.global_peak[t],sm.peak[t]);sm.alpha[t]=sm.global_mass[t]>0?expf(sm.global_peak[t]-peak):0.f;sm.beta[t]=sm.mass[t]>0?expf(sm.peak[t]-peak):0.f;sm.global_mass[t]=sm.global_mass[t]*sm.alpha[t]+sm.mass[t]*sm.beta[t];sm.global_peak[t]=peak;}
        __syncthreads();
        for(int tile=0;tile<4;++tile){int d0=warp*64+tile*16;
            if(tail){for(int i=lane;i<256;i+=32)sm.tmp[warp][i]=sm.pv[i/16][d0+i%16];}
            else{
                SvdMmaTile val;val.clear();
                for(int r0=0;r0<144;r0+=16){
                    for(int i=lane;i<256;i+=32){int row=i/16,col=i%16,r=r0+row;
                        sm.a[warp][i]=__float2half(sm.pv[row][r0+col]);
                        sm.b[warp][i]=__float2half(r<c.rank?float(c.bv[(size_t(seg)*c.rank+r)*D+group*HD+d0+col])*__half2float(((__half*)c.sbv)[seg*c.rank+r]):0.f);
                    }
#ifdef __HIPCC__
                    __builtin_amdgcn_wave_barrier();
#else
                    __syncwarp();
#endif
                    val.madd(sm.a[warp],16,sm.b[warp],16);
                }
                val.store(sm.tmp[warp],16);
            }
#ifdef __HIPCC__
            __builtin_amdgcn_wave_barrier();
#else
            __syncwarp();
#endif
            for(int i=lane,j=0;i<256;i+=32,++j){int row=i/16;final[tile][j]=final[tile][j]*sm.alpha[row]+sm.tmp[warp][i]*sm.beta[row];}
        }
        __syncthreads();lo=hi;
    }
    for(int tile=0;tile<4;++tile)for(int i=lane,j=0;i<256;i+=32,++j){int row=i/16;if(row<12){size_t base=(size_t(task)*H+group*12+row)*(true?HD+2:HD);out[base+warp*64+tile*16+i%16]=true?final[tile][j]:(sm.global_mass[row]>0?final[tile][j]/sm.global_mass[row]:0.f);}}
    if(true&&t<12){size_t base=(size_t(task)*H+group*12+t)*(HD+2);out[base+HD]=sm.global_peak[t];out[base+HD+1]=sm.global_mass[t];}
}

__global__ void __launch_bounds__(128) sparse_pair_attention(SvdCache c,const float* q,const int32_t* ids,const int32_t* steps,int cap,const int4* pairs,const int* meta,float* out){
    int count=*meta;for(int task=blockIdx.x;task<count;task+=gridDim.x){if(pairs[task].y<*c.sealed_device)sparse_one_pair(c,q,ids,steps,cap,out,pairs[task],task);__syncthreads();}
}
__global__ void __launch_bounds__(128) sparse_tail_attention(SvdCache c,const float* q,const int32_t* ids,const int32_t* steps,int cap,const int4* pairs,const int* meta,float* out){
    int qi=blockIdx.x,count=meta[2+qi*2];if(count==0)return;int task=meta[1+qi*2]+count-1;int4 rec=pairs[task];if(rec.y!=*c.sealed_device)return;sparse_one_tail(c,q,ids,steps,cap,out,rec,task);
}
__global__ void merge_sparse_pairs(const float* partial,const int* meta,float* out){
    int qi=blockIdx.x,head=blockIdx.y,d=threadIdx.x,base=meta[1+qi*2],count=meta[2+qi*2];float peak=-INFINITY;
    for(int s=0;s<count;++s)peak=fmaxf(peak,partial[(size_t(base+s)*H+head)*(HD+2)+HD]);
    float value=0,mass=0;
    for(int s=0;s<count;++s){const float* p=partial+(size_t(base+s)*H+head)*(HD+2);float w=p[HD+1]>0?expf(p[HD]-peak):0;value+=w*p[d];mass+=w*p[HD+1];}
    out[(size_t(qi)*H+head)*HD+d]=mass>0?value/mass:0;
}
