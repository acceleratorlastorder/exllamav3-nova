// Mistral 5 Flash. One warp ranks 512 logits and normalizes ten unbiased scores.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "export.h"

namespace {
constexpr unsigned full = 0xffffffffu;
constexpr int E = 512, K = 10, warps = 4;

__device__ __forceinline__ unsigned ordered(float x)
{
    // Reserve zero for removed candidates. Equal keys prefer the lower id.
    unsigned u = __float_as_uint(x == 0.f ? 0.f : x);
    return isnan(x) ? full : ((u & 0x80000000u) ? ~u : (u ^ 0x80000000u));
}

__global__ void flash_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                           int64_t* __restrict__ ids, half* __restrict__ weights, float scale, int rows)
{
    const int row = blockIdx.x * warps + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    logits += row * E;
    unsigned keys[E / 32];
    #pragma unroll
    for (int i = 0; i < E / 32; ++i)
    {
        int e = i * 32 + lane;
        keys[i] = ordered(logits[e] + bias[e]);
    }

    int id = 0;
    #pragma unroll 1
    for (int rank = 0; rank < K; ++rank)
    {
        unsigned best = 0;
        #pragma unroll
        for (int i = 0; i < E / 32; ++i) best = max(best, keys[i]);
        best = __reduce_max_sync(full, best);
        int first = E;
        #pragma unroll
        for (int i = 0; i < E / 32; ++i)
            if (keys[i] == best) first = min(first, i * 32 + lane);
        const int chosen = __reduce_min_sync(full, first);
        if (rank == lane) id = chosen;
        #pragma unroll
        for (int i = 0; i < E / 32; ++i)
            if (chosen == i * 32 + lane) keys[i] = 0;
    }
    float score = lane < K ? 1.f / (1.f + expf(-logits[id])) : 0.f;
    float sum = score;
    #pragma unroll
    for (int step = 8; step; step /= 2) sum += __shfl_down_sync(full, sum, step);
    sum = __shfl_sync(full, sum, 0);
    if (lane < K)
    {
        ids[row * K + lane] = id;
        weights[row * K + lane] = __float2half_rn((score / sum) * scale);
    }
}
} // namespace

NOVA_EXPORT int nova_flash_route(cudaStream_t stream, int rows, const float* logits, const float* bias,
                                 int64_t* ids, half* weights, float scale)
{
    if (!logits || !bias || !ids || !weights || rows <= 0 || rows > 1048576) return -1;
    flash_topk<<<(rows + warps - 1) / warps, warps * 32, 0, stream>>>(logits, bias, ids, weights, scale, rows);
    return cudaPeekAtLastError();
}

// Ragged reconstruction writes each expert's rows consecutively. Walk the
// short list of segment lengths instead of building token and weight tensors.
namespace {
__global__ void flash_scatter(const int64_t* __restrict__ tokens, const half* __restrict__ weights,
                              const int64_t* starts, const int64_t* counts, const float4* __restrict__ down,
                              float* __restrict__ out, int experts)
{
    int row = blockIdx.x;
    int i = 0;
    while (i < experts && row >= counts[i])
    {
        row -= static_cast<int>(counts[i]);
        ++i;
    }
    if (i == experts) return;
    const int64_t pos = starts[i] + row;
    const int64_t dst = tokens[pos] * 1536 + threadIdx.x * 4;
    const float w = __half2float(weights[pos]);
    const float4 v = down[blockIdx.x * 384 + threadIdx.x];
    atomicAdd(out + dst, __fmul_rn(w, v.x));
    atomicAdd(out + dst + 1, __fmul_rn(w, v.y));
    atomicAdd(out + dst + 2, __fmul_rn(w, v.z));
    atomicAdd(out + dst + 3, __fmul_rn(w, v.w));
}
}

NOVA_EXPORT int nova_flash_scatter(cudaStream_t stream, int rows, int experts,
                                    const int64_t* tokens, const half* weights, const int64_t* starts,
                                    const int64_t* counts, const float4* down, float* out)
{
    if (!tokens || !weights || !starts || !counts || !down || !out || (uintptr_t(down) & 15)
        || rows < 1 || rows > 1048576 || experts < 1 || experts > 32) return -1;
    flash_scatter<<<rows, 384, 0, stream>>>(tokens, weights, starts, counts, down, out, experts);
    return cudaPeekAtLastError();
}
