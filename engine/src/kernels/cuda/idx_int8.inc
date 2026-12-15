// Pooled indexer only. FP32 raw tail, spare, queries and KV payload are unchanged.
// Layout is [rows,128] signed bytes followed by a separate FP32 scale plane.
namespace idx8 {
__global__ void pack(float* pooled,int8_t* codes,float* scales,int first,const int* steps,bool writeback){
    const int i=threadIdx.x;
    int b=first+blockIdx.x;
    if(steps){
        int pos=steps[blockIdx.x*kStepCount+kStepPos];
        if(pos<0 || (pos&3)!=3)return;
        b=pos/4;
    }
    int j=b*128+i;
    float x=pooled[j];
    __shared__ float v[128];
    v[i]=fabsf(x);
    __syncthreads();
    for(int n=64;n;n/=2){
        if(i<n)v[i]=fmaxf(v[i],v[i+n]);
        __syncthreads();
    }
    float s=v[0]>0.f?v[0]/127.f:1.f;
    int q=__float2int_rn(fmaxf(-127.f,fminf(127.f,x/s)));
    if(!i)scales[b]=s;
    codes[j]=int8_t(q);
    if(writeback)pooled[j]=float(q)*s;
}
__global__ void expand(float* pooled,const int8_t* codes,const float* scales,const float* dead,int rows){
    int b=blockIdx.x,j=b*128+threadIdx.x;
    pooled[j]=b==rows?dead[threadIdx.x]:float(codes[j])*scales[b];
}
// Eight adjacent lanes fetch the 128-byte row as eight aligned int4s.
// Query stays FP32. No second quantization of the four heads.
__global__ void score(const int8_t* codes,const float* scales,const float* dead,
                      const float* query,const int* steps,int max_blocks,float* out){
    int t=threadIdx.x,lane=t%8,b=blockIdx.x*32+t/8;
    int qi=blockIdx.y;
    const int* st=steps+qi*kStepCount;
    int end=st[kStepNBid];
    if(b>end || b>=max_blocks)return;
    float4 k[4];
    if(b<end){
        int4 v=reinterpret_cast<const int4*>(codes)[b*8+lane];
        int z[4]={v.x,v.y,v.z,v.w};
        float scale=scales[b];
        #pragma unroll
        for(int i=0;i<4;++i){
            unsigned u=unsigned(z[i]);
            k[i]=make_float4(int8_t(u)*scale,int8_t(u>>8)*scale,int8_t(u>>16)*scale,int8_t(u>>24)*scale);
        }
    }else{
        for(int i=0;i<4;++i)k[i]=reinterpret_cast<const float4*>(dead)[lane*4+i];
    }
    float sum=0;
    #pragma unroll
    for(int h=0;h<4;++h){
        float d=0;
        #pragma unroll
        for(int i=0;i<4;++i){
            auto q=reinterpret_cast<const float4*>(query+qi*512+h*128)[lane*4+i];
            d+=k[i].x*q.x+k[i].y*q.y+k[i].z*q.z+k[i].w*q.w;
        }
        #pragma unroll
        for(int o=4;o;o/=2){
#ifdef __HIPCC__
            d+=__shfl_xor(d,o,8);
#else
            d+=__shfl_xor_sync(__activemask(),d,o,8);
#endif
        }
        sum+=fmaxf(0.f,d);
    }
    if(!lane)out[qi*max_blocks+b]=sum+(b==end && st[kStepNKv]%4?1.e9f:0.f);
}
}
void idx8_expand(const SvdCache& c,float* pooled,const float* dead,int rows,void* stream){
    idx8::expand<<<rows+1,128,0,(hipStream_t)stream>>>(pooled,c.idx_codes,c.idx_scales,dead,rows);
}
void idx8_pack(const SvdCache& c,float* pooled,int first,int n,const int* steps,void* stream){
    if(n>0)idx8::pack<<<n,128,0,(hipStream_t)stream>>>(pooled,c.idx_codes,c.idx_scales,first,steps,!steps);
}
void idx8_scores(const SvdCache& c,const float* dead,const float* q,const int* steps,int n,int blocks,float* out,void* stream){
    idx8::score<<<dim3((blocks+31)/32,n),256,0,(hipStream_t)stream>>>(c.idx_codes,c.idx_scales,dead,q,steps,blocks,out);
}

// Audit on FP32 runs. Use the idle shared attention buffer without changing
// any FP32 row. At least 8*24*258 floats per 4096-token segment are available.
SvdCache idx8_shadow(const SvdCache& c,float* pooled,int rows,void* stream){
    auto shadow=c;
    shadow.idx_codes=(int8_t*)c.attention_scratch;
    shadow.idx_scales=c.attention_scratch+size_t(rows)*32;
    idx8::pack<<<rows,128,0,(hipStream_t)stream>>>(pooled,shadow.idx_codes,shadow.idx_scales,0,nullptr,false);
    return shadow;
}
