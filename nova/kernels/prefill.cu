// SM86, NemoChonk's three residual streams. One CTA per 3072-element token.
// Keep the old state in registers for the shortcut. Update the three lanes
// before forming the second projection. Accumulate in the same order as RMSNorm.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
namespace {
constexpr int W=3072, T=W/4;
struct __align__(8) Weights { __nv_bfloat16 v[4]; };
struct __align__(8) Result { half v[4]; };
struct __align__(16) Quad { float v[4]; };
__device__ __forceinline__ float dot3(float a,float b,float c,const float* u) {
    return __fadd_rn(__fadd_rn(__fmul_rn(a,u[0]),__fmul_rn(b,u[1])),__fmul_rn(c,u[2]));
}
__device__ __forceinline__ float update(float a,float y,const float g,const float w) {
    return __fadd_rn(__fmul_rn(a,g),__fmul_rn(y,w));
}
__device__ __forceinline__ float reduce(float x){
    #pragma unroll
    for(int i=16;i;i>>=1)x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
__device__ __forceinline__ float normsum(Quad x){
    float s=0.f;
    #pragma unroll
    for(int i=0;i<4;i++)s=__fmaf_rn(x.v[i],x.v[i],s);
    return reduce(s);
}
__device__ __forceinline__ Result norm(Quad x,const Weights *w,float eps,const float *s){
    int t=threadIdx.x, lane=t&31;
    Weights gamma=w[t];
    float f=rsqrtf(reduce(lane<T/32?s[lane]:0.f)/float(W)+eps);
    Result r;
    #pragma unroll
    for(int i=0;i<4;i++)r.v[i]=__float2half_rn(x.v[i]*__bfloat162float(gamma.v[i])*f);
    return r;
}
template<bool Alt>
__global__ __launch_bounds__(T,2) void update_and_norm(Quad *__restrict__ x,
 const Quad *__restrict__ y, const float *w,const float *g,const float *alpha,
 const Weights *weight, Result *out,float eps,const float *reader,const Weights *router,Result *pre){
    const int row=blockIdx.x, t=threadIdx.x, elem=row*T+t, j=row*3*T+t;
    __shared__ float s[2][T/32];
    Quad a=x[j], b=x[j+T], c=x[j+2*T], v=y[elem], r, h;
    #pragma unroll
    for(int i=0;i<4;i++){
        if constexpr(Alt)h.v[i]=dot3(a.v[i],b.v[i],c.v[i],reader);
        a.v[i]=update(a.v[i],v.v[i],g[0],w[0]);
        b.v[i]=update(b.v[i],v.v[i],g[1],w[1]);
        c.v[i]=update(c.v[i],v.v[i],g[2],w[2]);
        r.v[i]=dot3(a.v[i],b.v[i],c.v[i],alpha);
    }
    x[j]=a; x[j+T]=b; x[j+2*T]=c;
    float ss=normsum(r), ss_alt=0;
    if constexpr(Alt)ss_alt=normsum(h);
    if(!(t&31)){
        s[0][t>>5]=ss;
        if constexpr(Alt)s[1][t>>5]=ss_alt;
    }
    __syncthreads();
    out[elem]=norm(r,weight,eps,s[0]);
    if constexpr(Alt)pre[elem]=norm(h,router,eps,s[1]);
}
}
extern "C" __attribute__((visibility("default"))) int prefill(cudaStream_t stream,int n,
 Quad *x,const Quad *y,const float *w,const float *g,const float *alpha,const Weights *weight,
 Result *out,float eps,const float *reader,const Weights *router,Result *pre) {
    if(n<1||n>32768||!x||!y||!w||!g||!alpha||!weight||!out||(pre&&(!reader||!router)))return -1;
    if(((uintptr_t(x)|uintptr_t(y))&15)||((uintptr_t(weight)|uintptr_t(out)|uintptr_t(router)|uintptr_t(pre))&7))return -2;
    #define RUN(A) update_and_norm<A><<<n,T,0,stream>>>(x,y,w,g,alpha,weight,out,eps,reader,router,pre)
    if(pre){RUN(true);}else{RUN(false);}
    return int(cudaPeekAtLastError());
}
