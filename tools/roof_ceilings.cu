// minimal ceilings: DP FMA peak and global-memory bandwidth (read / triad), best of 10
#include <cstdio>
#include <algorithm>
#include <cuda_runtime.h>
__global__ void fma_k(double*out,double a){double x[8];for(int i=0;i<8;i++)x[i]=threadIdx.x*1e-9+i;
 for(int r=0;r<512;r++){
#pragma unroll
  for(int i=0;i<8;i++)x[i]=fma(x[i],a,0.5);}
 double s=0;for(int i=0;i<8;i++)s+=x[i]; if(s==123.456)out[0]=s;}
__global__ void rd_k(const double*in,double*out,size_t n){double s=0;for(size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x)s+=in[i]; if(s==123.456)out[0]=s;}
__global__ void triad_k(double*a,const double*b,const double*c,size_t n){for(size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x)a[i]=b[i]+3.0*c[i];}
template<class F> double best(F f){double b=1e9;cudaEvent_t s,e;cudaEventCreate(&s);cudaEventCreate(&e);for(int k=0;k<10;k++){cudaEventRecord(s);f();cudaEventRecord(e);cudaEventSynchronize(e);float ms;cudaEventElapsedTime(&ms,s,e);b=std::min(b,(double)ms);}return b/1e3;}
int main(){size_t n=(size_t)1<<26;double*a,*b,*c;cudaMalloc(&a,n*8);cudaMalloc(&b,n*8);cudaMalloc(&c,n*8);cudaMemset(a,0,n*8);cudaMemset(b,0,n*8);cudaMemset(c,0,n*8);
 int B=24*64; double t=best([&]{fma_k<<<B,256>>>(a,0.999);}); printf("peak DP %.1f GFLOP/s\n",2.0*8*512*256*B/t/1e9);
 t=best([&]{rd_k<<<24*64,256>>>(b,a,n);}); printf("read %.1f GB/s\n",8.0*n/t/1e9);
 t=best([&]{triad_k<<<24*64,256>>>(a,b,c,n);}); printf("triad %.1f GB/s\n",24.0*n/t/1e9);
 double*m;cudaMallocManaged(&m,(size_t)8<<21);cudaMemset(m,0,(size_t)8<<21); t=best([&]{rd_k<<<24*8,256>>>(m,a,(size_t)1<<21);}); printf("read managed 16MB (never touched by CPU) %.1f GB/s\n",8.0*(1<<21)/t/1e9);
 t=best([&]{rd_k<<<24*8,256>>>(b,a,(size_t)1<<21);}); printf("read device 16MB %.1f GB/s\n",8.0*(1<<21)/t/1e9);
 double*h;cudaMallocHost(&h,(size_t)8<<21); t=best([&]{rd_k<<<24*8,256>>>(h,a,(size_t)1<<21);}); printf("read pinned host 16MB %.1f GB/s\n",8.0*(1<<21)/t/1e9);
 cudaError_t e=cudaGetLastError(); printf("%s\n",cudaGetErrorString(e));}
