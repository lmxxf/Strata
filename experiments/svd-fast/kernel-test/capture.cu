#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cstdio>
#include <vector>
int main(){cudaStream_t stream;cudaStreamCreate(&stream);cusolverDnHandle_t solver;cusolverDnCreate(&solver);cusolverDnSetStream(solver,stream);
float *gram,*eval,*work;int* info;cudaMalloc(&gram,512*512*4);cudaMalloc(&eval,512*4);cudaMalloc(&info,4);syevjInfo_t params;cusolverDnCreateSyevjInfo(&params);cusolverDnXsyevjSetTolerance(params,1e-7);int count=0;cusolverDnSsyevj_bufferSize(solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,512,gram,512,eval,&count,params);cudaMalloc(&work,count*4);
std::vector<float>a(512*512,0);for(int i=0;i<512;++i){a[i*512+i]=2; if(i+1<512)a[i*512+i+1]=a[(i+1)*512+i]=.1f;}
cudaMemcpy(gram,a.data(),a.size()*4,cudaMemcpyHostToDevice);
auto warm=cusolverDnSsyevj(solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,512,gram,512,eval,work,count,info,params);cudaStreamSynchronize(stream);
auto begin=cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal);auto solve=cusolverDnSsyevj(solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,512,gram,512,eval,work,count,info,params);cudaGraph_t graph=nullptr;auto end=cudaStreamEndCapture(stream,&graph);
std::printf("warm=%d begin=%d solver=%d end=%d graph=%p\n",int(warm),int(begin),int(solve),int(end),(void*)graph);
if(end==cudaSuccess){cudaGraphExec_t exec;auto inst=cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0);auto launch=cudaGraphLaunch(exec,stream);auto sync=cudaStreamSynchronize(stream);std::printf("instantiate=%d launch=%d sync=%d\n",int(inst),int(launch),int(sync));cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);}
cudaFree(work);cudaFree(gram);cudaFree(eval);cudaFree(info);cusolverDnDestroy(solver);cudaStreamDestroy(stream);return end==cudaSuccess?0:1;}
