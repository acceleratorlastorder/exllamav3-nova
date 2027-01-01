// Flash shortcut. The router and attention independently read
// three FP32 streams. Only the shared experts need the attention update.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "export.h"

namespace {
constexpr int width = 5632, threads = 1024;
using bf16 = __nv_bfloat16;

__device__ __forceinline__ float update(float x, float y, float gain, float weight)
{
    return __fadd_rn(__fmul_rn(x, gain), __fmul_rn(y, weight));
}

// One or two blocks per row on entry, one on the attention update. Match
// norm.cu's four adjacent elements per thread, then four 4096 columns on.
template<bool add>
__global__ __launch_bounds__(threads) void mix(float* x, const float* y, const float* w, const float* gain,
                                               const float* alpha, const bf16* weight, half* out, float eps,
                                               const float* alt, const bf16* alt_weight, half* pre)
{
    if (blockIdx.x)
    {
        alpha = alt;
        weight = alt_weight;
        out = pre;
    }
    x += blockIdx.y * (3 * width);
    out += blockIdx.y * width;
    if constexpr (add) y += blockIdx.y * width;
    const int t = threadIdx.x, lane = t & 31;
    float v[8], sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        int c = (t + (j / 4) * threads) * 4 + j % 4;
        if (c >= width) continue;
        float s = 0.f;
        #pragma unroll
        for (int stream = 0; stream < 3; ++stream)
        {
            int i = c + stream * width;
            float r = x[i];
            if constexpr (add) x[i] = r = update(r, y[c], gain[stream], w[stream]);
            s = __fadd_rn(s, __fmul_rn(r, alpha[stream]));
        }
        v[j] = s;
        sum = __fmaf_rn(s, s, sum);
    }
    __shared__ float partial[32];
    #pragma unroll
    for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, i);
    if (!lane) partial[t / 32] = sum;
    __syncthreads();
    sum = partial[lane];
    #pragma unroll
    for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, i);
    float scale = rsqrtf(sum / float(width) + eps);
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        int c = (t + (j / 4) * threads) * 4 + j % 4;
        if (c < width) out[c] = __float2half_rn(v[j] * __bfloat162float(weight[c]) * scale);
    }
}

__global__ void finish(float* x, const float* y, const float* w, const float* gain)
{
    x += blockIdx.y * (3 * width);
    y += blockIdx.y * width;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stream = i / width;
    x[i] = update(x[i], y[i % width], gain[stream], w[stream]);
}
}

NOVA_EXPORT int nova_flash_read(cudaStream_t stream, float* x, const float* alpha, const bf16* weight,
                                half* out, float eps, const float* alt, const bf16* alt_weight, half* pre)
{
    if (!x || !alpha || !weight || !out || !alt || !alt_weight || !pre) return -1;
    mix<false><<<2, threads, 0, stream>>>(x, nullptr, nullptr, nullptr, alpha, weight, out, eps, alt, alt_weight, pre);
    return cudaPeekAtLastError();
}

NOVA_EXPORT int nova_flash_update(cudaStream_t stream, float* x, const float* y, const float* w, const float* gain,
                                  const float* alpha, const bf16* weight, half* out, float eps)
{
    if (!x || !y || !w || !gain || !alpha || !weight || !out) return -1;
    mix<true><<<1, threads, 0, stream>>>(x, y, w, gain, alpha, weight, out, eps, nullptr, nullptr, nullptr);
    return cudaPeekAtLastError();
}

NOVA_EXPORT int nova_flash_write(cudaStream_t stream, float* x, const float* y, const float* w, const float* gain)
{
    if (!x || !y || !w || !gain) return -1;
    finish<<<3 * width / 256, 256, 0, stream>>>(x, y, w, gain);
    return cudaPeekAtLastError();
}

// Keep the original single-token ABI for the captured MoE path and older hosts.
NOVA_EXPORT int nova_flash_rows_read(cudaStream_t stream, float* x, const float* alpha, const bf16* weight,
                                     half* out, float eps, const float* alt, const bf16* alt_weight,
                                     half* pre, int rows)
{
    if (!x || !alpha || !weight || !out || rows <= 0 || rows > 65535) return -1;
    if ((alt || alt_weight || pre) && !(alt && alt_weight && pre)) return -1;
    mix<false><<<dim3(pre ? 2 : 1, rows), threads, 0, stream>>>(
        x, nullptr, nullptr, nullptr, alpha, weight, out, eps, alt, alt_weight, pre);
    return cudaPeekAtLastError();
}

NOVA_EXPORT int nova_flash_rows_update(cudaStream_t stream, float* x, const float* y, const float* w, const float* gain,
                                       const float* alpha, const bf16* weight, half* out, float eps, int rows)
{
    if (!x || !y || !w || !gain || !alpha || !weight || !out || rows <= 0 || rows > 65535) return -1;
    mix<true><<<dim3(1, rows), threads, 0, stream>>>(
        x, y, w, gain, alpha, weight, out, eps, nullptr, nullptr, nullptr);
    return cudaPeekAtLastError();
}

NOVA_EXPORT int nova_flash_rows_write(cudaStream_t stream, float* x, const float* y, const float* w,
                                      const float* gain, int rows)
{
    if (!x || !y || !w || !gain || rows <= 0 || rows > 65535) return -1;
    finish<<<dim3(3 * width / 256, rows), 256, 0, stream>>>(x, y, w, gain);
    return cudaPeekAtLastError();
}
