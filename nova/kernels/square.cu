// The clamped ReLU squared in NemoChonk. FP32 intermediates with final FP16 rounding.
// Use the same tanhf as torch.tanh on CUDA. Do not compile with --use_fast_math.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
namespace {
__device__ __forceinline__ half activate(const half h) {
    const float u = __half2float(h);
    const float x = tanhf(u * 0.0625f) * 16.0f;
    const float y = x < 0.f ? 0.f : x;
    return __float2half_rn(y*y);
}
__global__ void small(const half * __restrict__ x, half * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = activate(x[i]);
}
__global__ void wide(const uint4 * __restrict__ x, uint4 * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 src = x[i];
    const auto *s = reinterpret_cast<const half *>(&src);
    uint4 res;
    auto *d = reinterpret_cast<half *>(&res);
    #pragma unroll
    for (int j=0; j<8; ++j) d[j]=activate(s[j]);
    out[i] = res;
}
}
extern "C" __attribute__((visibility("default"))) int sq16(
    const half *x, half *out, int n, cudaStream_t stream) {
    if (n < 128 || (n%128) != 0 || !x || !out || x==out) return cudaErrorInvalidValue;
    if (n >= 65536 && (n%2048)==0 && !((uintptr_t(x)|uintptr_t(out))&15)) {
        wide<<<n/2048,256,0,stream>>>(reinterpret_cast<const uint4*>(x),reinterpret_cast<uint4*>(out));
    } else {
        small<<<n/128,128,0,stream>>>(x,out);
    }
    return cudaGetLastError();
}
