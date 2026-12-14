#pragma once
#ifndef __HIPCC__
#include <mma.h>
#else
#include "strata/kernels/hip_unsloth_wmma.hpp"
#endif
// 16x16x16, FP16 operands and FP32 accumulation. Shared memory is row-major.
struct SvdMmaTile {
#ifdef __HIPCC__
    using Wave = strata::kernels::hip_unsloth::WmmaWave32<_Float16>;
    using Float8 = strata::kernels::hip_unsloth::f32x8_t;
    Float8 v;
    __device__ static int row(int i, int lane) {
        return strata::kernels::hip_unsloth::wmma_d_row(i, lane >> 4);
    }
    __device__ void clear() { v = Float8{}; }
    __device__ void load(const float* p, int stride) {
        const int lane = threadIdx.x & 31;
        for (int i = 0; i < 8; ++i) v[i] = p[row(i, lane)*stride + lane%16];
    }
    __device__ void store(float* p, int stride) {
        const int lane = threadIdx.x & 31;
        for (int i = 0; i < 8; ++i) p[row(i, lane)*stride + lane%16] = v[i];
    }
    __device__ void madd(const __half* a, int as, const __half* b, int bs) {
        const int lane = threadIdx.x & 31;
#if STRATA_HIP_UNSLOTH_HAS_WMMA
        // gfx11 duplicates K=0..15 in both half-waves; gfx12 splits K in two.
        const int first = strata::kernels::hip_unsloth::wmma_k_offset(lane >> 4);
        Wave::frag_t x, y;
#pragma unroll
        for (int i = 0; i < Wave::kFragElems; ++i) {
            x[i] = (_Float16)__half2float(a[(lane%16)*as + first+i]);
            y[i] = (_Float16)__half2float(b[(first+i)*bs + lane%16]);
        }
        v = Wave::mma(x, y, v);
#else
        // Wave32 fallback for non-WMMA targets in multi-architecture builds.
        for (int i = 0; i < 8; ++i)
            for (int k = 0; k < 16; ++k)
                v[i] = fmaf(__half2float(a[row(i,lane)*as+k]), __half2float(b[k*bs+lane%16]), v[i]);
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
