#if !defined(USE_ROCM)

#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <ATen/cuda/CUDAContext.h>
#include "nova_gdn5.cuh"
#include "../util.h"
#include "../util.cuh"
#include "../graph.cuh"
#include "hadamard_inner.cuh"
#include "exl3_gemm_inner.cuh"

namespace {
using bf = __nv_bfloat16;
constexpr int rows = 5, width = 3072, slice = 1536, slices = 12;
constexpr int raw = 16896, step = 7680, blocks = 6, threads = 256;
static_assert(blocks * threads == slice);
constexpr int shared_bytes = exl3_gemm_smem_bytes(16, 16, 512, 4, 3, 6, false, false);

// One thread owns one channel of the causal window. Emit the three GDP
// steps directly, including the two leading zero queries at every token.
__device__ __forceinline__ void filter5(
    const float* data, int stride, int d, bf* state, const int* slots,
    const bf* weight, const bf* bias, bf* out, int state_size, bool history)
{
    const int slot = slots[0];
    bf* h = state + ((size_t) slot * raw + d) * state_size;
    const float b = bias ? __bfloat162float(bias[d]) : 0.f;
    float w[4], vals[9];
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        w[i] = __bfloat162float(weight[4 * d + i]);
        vals[i] = __bfloat162float(h[i]);
    }
    #pragma unroll
    for (int r = 0; r < rows; r++) vals[4 + r] = data[r * stride];

    const bool q = d < 3072;
    const bool k = d < 12288;
    const int col = k ? d - 3072 : d - 12288;
    const int head = k ? col / 128 : col / 64;
    const int offset = q ? 2 * step + d :
        (head % 3) * step + (k ? 3072 + (head / 3) * 128 + (col % 128)
                              : 6144 + (head / 3) * 64 + (col % 64));
    #pragma unroll
    for (int r = 0; r < rows; r++)
    {
        float sum = b;
        #pragma unroll
        for (int i = 0; i < 4; i++) sum = fmaf(w[i], vals[1 + r + i], sum);
        const int base = r * 3 * step;
        if (q)
        {
            out[base + d] = __float2bfloat16_rn(0.f);
            out[base + step + d] = __float2bfloat16_rn(0.f);
        }
        out[base + offset] = __float2bfloat16_rn(sum * (1.f / (1.f + __expf(-sum))));
    }
    // With history keep the suffix of [old four, new five] at the right
    // edge, so rollback to any accepted prefix sees the same state.
    if (history)
    {
        #pragma unroll
        for (int i = 0; i < 9; ++i)
            if (state_size >= 9 - i) h[state_size - 9 + i] = __float2bfloat16_rn(vals[i]);
    }
    else
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = __float2bfloat16_rn(vals[5 + i]);
    }
}

__global__ __launch_bounds__(threads) void nova_gdn5_kernel(
    const half* x, bf* state, const int* slots,
    const uintptr_t* trellis, const uintptr_t* suh, const uintptr_t* svh,
    half* xh, const uintptr_t* output, const int* strides, const int* sources, const int* offsets,
    const bf* weight, const bf* bias, bf* expanded, int state_size, bool history, int* locks)
{
    auto grid = cooperative_groups::this_grid();
    constexpr int warps = threads / 32;
    constexpr float scale = 0.088388347648f;
    const int warp = threadIdx.x / 32;
    const int z = blockIdx.z;
    const int w = (z * blocks + blockIdx.x) * warps + warp;
    constexpr int chunk = rows * width / 128;
    // 576 warps can cover all four input transforms (480 warps).
    if (w < 4 * chunk)
    {
        const int start = (w % chunk) * 128;
        const half* s = (const half*) suh[w / chunk];
        had_hf_r_128_inner<true, false>(x + start, xh + w * 128, s + start % width, scale);
    }
    grid.sync();

    // Keep the native SM86 6-bit mul1 tile, K partitions and reduction order.
    float* c = (float*) output[z];
    const int stride = strides[z];
    exl3_gemm_kernel_inner<6, false, true, 2, 16, 16, 512, 4, 3, false>(
        xh + sources[z] * rows * width, (const uint16_t*) trellis[z], c,
        rows, width, slice, locks + z * (slice / 128), nullptr, stride);
    grid.sync();

    // Each block finishes two aligned Hadamard groups in all five rows.
    // This ownership makes a block barrier sufficient before convolution.
    const int base = blockIdx.x * threads;
    for (int t = warp; t < rows * 2; t += warps)
    {
        const int col = base + (t % 2) * 128;
        float* dst = c + (t / 2) * stride + col;
        had_ff_r_128_inner<false, true>(dst, dst, (const half*) svh[z] + col, scale);
    }
    __syncthreads();
    const int d = offsets[z];
    if (d >= 0)
        filter5(c + base + threadIdx.x, stride, d + base + threadIdx.x, state, slots,
                weight, bias, expanded, state_size, history);
}
} // namespace

bool nova_gdn5_launch(
    const half* x, void* state, const int* slots,
    const uintptr_t* trellis, const uintptr_t* suh, const uintptr_t* svh,
    half* xh, const uintptr_t* output, const int* strides, const int* sources, const int* offsets,
    const void* weight, const void* bias, void* expanded, int state_size, bool history,
    int device, cudaStream_t stream, Graph* graph)
{
    const auto* prop = at::cuda::getDeviceProperties(device);
    if (prop->major != 8 || prop->minor != 6 || !prop->cooperativeLaunch ||
        prop->multiProcessorCount < blocks * slices || prop->sharedMemPerBlockOptin < shared_bytes)
        return false;
    void* fn = (void*) nova_gdn5_kernel;
    cuda_check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    int active = 0;
    cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, shared_bytes));
    if (active < 1) return false;
    int* locks = DevCtx::instance().get_locks(device);
    void* args[] = {&x, &state, &slots, &trellis, &suh, &svh, &xh, &output, &strides,
                    &sources, &offsets, &weight, &bias, &expanded, &state_size, &history, &locks};
    cuda_check(cudaLaunchCooperativeKernel(fn, dim3(blocks, 1, slices), dim3(threads), args, shared_bytes, stream));
    if (graph)
    {
        graph->record_param(fn, GP_mgemm_A, 0);
        graph->record_param(fn, GP_conv1d_state, 1);
        graph->record_param(fn, GP_conv1d_slots, 2);
        graph->record_param(fn, GP_end, 0);
    }
    return true;
}
#endif
