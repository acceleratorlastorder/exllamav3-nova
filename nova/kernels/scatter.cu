// Padded streamed experts only. Every valid row contributes exactly once.
// Mirror multiply followed by FP32 index_add_, without materializing source
// row indices, gathered weights or the weighted intermediate matrix.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
__global__ __launch_bounds__(192)
void weighted_rows(const int64_t *__restrict__ token, const half *__restrict__ weights,
                   const int64_t *offsets, const int64_t *counts, const float4 *__restrict__ down,
                   float *__restrict__ out, int span) {
    int b=blockIdx.y, row=blockIdx.x, t=threadIdx.x;
    if(row>=counts[b])return;
    int64_t src=offsets[b]+row;
    int dest=int(token[src])*768+4*t;
    float scale=__half2float(weights[src]);
    float4 v=down[(b*span+row)*192+t];
    atomicAdd(out+dest+0,__fmul_rn(v.x,scale));
    atomicAdd(out+dest+1,__fmul_rn(v.y,scale));
    atomicAdd(out+dest+2,__fmul_rn(v.z,scale));
    atomicAdd(out+dest+3,__fmul_rn(v.w,scale));
}
}
extern "C" __attribute__((visibility("default"))) int accumulate(
    const int64_t *token, const half *weights,const int64_t *offsets,const int64_t *counts,
    const float4 *down, float *out, int B, int span, cudaStream_t stream) {
    if(!token||!weights||!offsets||!counts||!down||!out||B<1||B>256||span<1||span>32768||
        (uintptr_t(down)&15))return cudaErrorInvalidValue;
    weighted_rows<<<dim3(span,B),192,0,stream>>>(token,weights,offsets,counts,down,out,span);
    return int(cudaPeekAtLastError());
}
