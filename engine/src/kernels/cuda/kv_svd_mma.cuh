#pragma once
#ifndef __HIPCC__
#include <mma.h>
#endif
// 16x16x16, FP16 operands and FP32 accumulation. Shared memory is row-major.
struct SvdMmaTile {
#ifdef __HIPCC__
    typedef _Float16 half8 __attribute__((ext_vector_type(8)));
    typedef float float8 __attribute__((ext_vector_type(8)));
    float8 v;
    __device__ void clear(){v=float8{};}
    __device__ void load(const float* p,int stride){int lane=threadIdx.x&31;for(int i=0;i<8;++i)v[i]=p[(i+(lane/16)*8)*stride+lane%16];}
    __device__ void store(float* p,int stride){int lane=threadIdx.x&31;for(int i=0;i<8;++i)p[(i+(lane/16)*8)*stride+lane%16]=v[i];}
    __device__ void madd(const __half* a,int as,const __half* b,int bs){
        int lane=threadIdx.x&31;half8 x,y;
        for(int i=0;i<8;++i){int k=lane/16*8+i;x[i]=(_Float16)__half2float(a[(lane%16)*as+k]);y[i]=(_Float16)__half2float(b[k*bs+lane%16]);}
#if defined(__gfx1200__) || defined(__gfx1201__)
        v=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x,y,v);
#else
        __builtin_trap();
#endif
    }
#else
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator,16,16,16,float> v;
    __device__ void clear(){nvcuda::wmma::fill_fragment(v,0.f);}
    __device__ void load(const float* p,int stride){nvcuda::wmma::load_matrix_sync(v,p,stride,nvcuda::wmma::mem_row_major);}
    __device__ void store(float* p,int stride){nvcuda::wmma::store_matrix_sync(p,v,stride,nvcuda::wmma::mem_row_major);}
    __device__ void madd(const __half* a,int as,const __half* b,int bs){
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,16,16,16,__half,nvcuda::wmma::row_major> x;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,16,16,16,__half,nvcuda::wmma::row_major> y;
        nvcuda::wmma::load_matrix_sync(x,a,as);nvcuda::wmma::load_matrix_sync(y,b,bs);nvcuda::wmma::mma_sync(v,x,y,v);
    }
#endif
};
