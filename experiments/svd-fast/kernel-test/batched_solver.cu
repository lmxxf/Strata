#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cstdio>
#include <vector>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <random>
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(){try{cusolverDnHandle_t solver;cusolverDnCreate(&solver);cusolverDnParams_t params;cusolverDnCreateParams(&params);
for(int batch:{1,2,24}){float *a,*w,*source;int* info;size_t size=size_t(batch)*512*512;ck(cudaMalloc(&a,size*4));ck(cudaMalloc(&source,size*4));ck(cudaMalloc(&w,batch*512*4));ck(cudaMalloc(&info,batch*4));
std::vector<float> cpu(size);std::mt19937 rng(42);std::normal_distribution<float> normal;for(int b=0;b<batch;++b)for(int j=0;j<512;++j)for(int i=0;i<=j;++i){float v=(i==j?512.f:0.f)+.1f*normal(rng);cpu[(size_t(b)*512+j)*512+i]=cpu[(size_t(b)*512+i)*512+j]=v;}ck(cudaMemcpy(source,cpu.data(),size*4,cudaMemcpyHostToDevice));
size_t device_bytes=0,host_bytes=0;auto status=cusolverDnXsyevBatched_bufferSize(solver,params,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,512,CUDA_R_32F,a,512,CUDA_R_32F,w,CUDA_R_32F,&device_bytes,&host_bytes,batch);if(status!=CUSOLVER_STATUS_SUCCESS)throw std::runtime_error("buffer query failed");void* work;ck(cudaMalloc(&work,device_bytes));std::vector<char> host(host_bytes);
for(int rep=0;rep<3;++rep){ck(cudaMemcpy(a,source,size*4,cudaMemcpyDeviceToDevice));auto start=std::chrono::steady_clock::now();status=cusolverDnXsyevBatched(solver,params,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,512,CUDA_R_32F,a,512,CUDA_R_32F,w,CUDA_R_32F,work,device_bytes,host.data(),host_bytes,info,batch);ck(cudaDeviceSynchronize());double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();std::vector<int> codes(batch);ck(cudaMemcpy(codes.data(),info,batch*4,cudaMemcpyDeviceToHost));int errors=0;for(int c:codes)errors+=c!=0;std::printf("batch=%d repeat=%d wall_ms=%.6f device_work=%zu host_work=%zu status=%d errors=%d\n",batch,rep,ms,device_bytes,host_bytes,int(status),errors);std::fflush(stdout);}
ck(cudaFree(a));ck(cudaFree(w));ck(cudaFree(source));ck(cudaFree(work));ck(cudaFree(info));}
cusolverDnDestroyParams(params);cusolverDnDestroy(solver);return 0;}catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
