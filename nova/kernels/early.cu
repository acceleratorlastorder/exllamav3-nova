// SM86 NemoChonk single-sequence decode, width 3072, three FP32 streams.
// Preserve the original separately rounded stream updates. Norm uses the
// same 4-element partial sums and XOR order as ExLlamaV3's norm.cu.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
namespace {
constexpr int W=3072, T=W/4;
__device__ __forceinline__ float blend(float a,float b,float c,const float *u){
    return __fadd_rn(__fadd_rn(__fmul_rn(a,u[0]), __fmul_rn(b,u[1])),__fmul_rn(c,u[2]));
}
__device__ __forceinline__ float update(float a, float y,float g,float w) {
    return __fadd_rn(__fmul_rn(a,g),__fmul_rn(y,w));
}
__device__ __forceinline__ void norm4(float (&x)[4],const __nv_bfloat16 *weight, half *out,
                                       float eps,float *partial) {
    float acc=0.f;
    #pragma unroll
    for(int i=0;i<4;i++) acc=__fmaf_rn(x[i],x[i],acc);
    int t=threadIdx.x, lane=t&31;
    #pragma unroll
    for(int i=16;i;i>>=1) acc+=__shfl_xor_sync(0xffffffff,acc,i);
    if(lane==0) partial[t>>5]=acc;
    __syncthreads();
    acc=lane<T/32 ? partial[lane] : 0.f;
    #pragma unroll
    for(int i=16;i;i>>=1) acc+=__shfl_xor_sync(0xffffffff,acc,i);
    float scale=rsqrtf(acc/float(W)+eps);
    #pragma unroll
    for(int i=0;i<4;i++) out[t*4+i]=__float2half_rn(x[i]*__bfloat162float(weight[t*4+i])*scale);
}
template<bool Add,bool Shortcut,bool SumFromZero=false>
__global__ __launch_bounds__(T) void collapse(
    float *x,const float *y,const float *write,const float *gain,const float *alpha,
    const __nv_bfloat16 *weight,half *out,float eps,const float *prealpha,
    const __nv_bfloat16 *preweight,half *pre) {
    int row=blockIdx.x, c=threadIdx.x*4, k=row*3*W+c;
    float r[4],before[4];
    __shared__ float p[2][T/32];
    #pragma unroll
    for(int i=0;i<4;i++) {
        float a=x[k+i], b=x[k+W+i], d=x[k+2*W+i];
        if constexpr(Shortcut) before[i]=blend(a,b,d,prealpha);
        if constexpr(Add) {
            float v=y[row*W+c+i];
            x[k+i]=a=update(a,v,gain[0],write[0]);
            x[k+W+i]=b=update(b,v,gain[1],write[1]);
            x[k+2*W+i]=d=update(d,v,gain[2],write[2]);
        }
        r[i]=blend(a,b,d,alpha);
        // The native attention-only read sums from positive zero. Match the
        // sign even when every product is -0, before applying the norm weight.
        if constexpr(SumFromZero) r[i]=__fadd_rn(0.f,r[i]);
    }
    if constexpr(Shortcut) norm4(before,preweight,pre+row*W,eps,p[1]);
    norm4(r,weight,out+row*W,eps,p[0]);
}
__global__ void write_back(float *x,const float *y,const float *w,const float *g) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int j=tid/W%3;
    x[tid]=update(x[tid],y[tid/(3*W)*W+tid%W],g[j],w[j]);
}
}
#define EX extern "C" __attribute__((visibility("default")))
EX int combine(cudaStream_t stream,int n,float*x,const float*y,const float*w,const float*g,
    const float*alpha,const __nv_bfloat16 *weight,half*out,float eps,const float*reader,
    const __nv_bfloat16*router,half*pre){
    if(n<1||n>8||!x||!out||!weight||!alpha||(y&&(!w||!g))||(pre&&(!reader||!router)))return -1;
    #define RUN(A,B) collapse<A,B><<<n,T,0,stream>>>(x,y,w,g,alpha,weight,out,eps,reader,router,pre)
    if(pre && !y){ RUN(false,true); } else if(pre){ RUN(true,true); } else if(y){ RUN(true,false); } else { RUN(false,false); }
    return int(cudaPeekAtLastError());
}
EX int write_out(cudaStream_t stream,int n,float*x,const float*y,const float*w,const float*g){
    if(n<1||n>8||!x||!y||!w||!g)return -1;
    write_back<<<n*3*(W/256),256,0,stream>>>(x,y,w,g);
    return int(cudaPeekAtLastError());
}

EX int read_attention(cudaStream_t stream,int n,float*x,const float*alpha,
                      const __nv_bfloat16*weight,half*out,float eps){
    if(n<2||n>5||!x||!alpha||!weight||!out)return -1;
    collapse<false,false,true><<<n,T,0,stream>>>(x,nullptr,nullptr,nullptr,alpha,
                                                 weight,out,eps,nullptr,nullptr,nullptr);
    return int(cudaPeekAtLastError());
}
