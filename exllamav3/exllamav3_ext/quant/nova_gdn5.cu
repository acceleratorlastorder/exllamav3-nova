#if !defined(USE_ROCM)

#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <ATen/cuda/CUDAContext.h>
#include "nova_gdn5.cuh"
#include "nova_gdp_filter.cuh"
#include "../util.h"
#include "../util.cuh"
#include "../graph.cuh"
#include "hadamard_inner.cuh"
#include "exl3_gemm_inner.cuh"

namespace {
constexpr int rows = 5, width = 3072, slice = 1536, slices = 12;
constexpr int blocks = 6, threads = 256;
static_assert(blocks * threads == slice);
constexpr int shared_bytes = exl3_gemm_smem_bytes(16, 16, 512, 4, 3, 6, false, false);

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
        nova_gdp_filter<rows>(c + base + threadIdx.x, stride, d + base + threadIdx.x, state, slots,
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
