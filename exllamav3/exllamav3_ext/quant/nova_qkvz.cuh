#pragma once

// Included from exl3_gemv_fp32.cu after the native decoding and split helpers.
namespace exl3_gemv_fp32_ns {

constexpr int nova_tiles = 12 * (1536 / 128);
constexpr int nova_columns = nova_tiles * 128;

template <int M>
constexpr int nova_splits = M == 2 ? 3 : M == 3 ? 2 : 5;

// Reuse the native FP32 Hadamard transforms and six-bit mul1 decoder.
// A block reduces 128 columns over one K partition. The last block for
// each tile applies the output transform and emits the expanded GDP data.
template <int M>
__global__ __launch_bounds__(THREADS) void nova_qkvz_kernel(
    const half* x, bf* state, const int* slots,
    const uintptr_t* trellis, const uintptr_t* suh, const uintptr_t* svh,
    const uintptr_t* output, const int* strides, const int* sources, const int* offsets,
    const bf* weight, const bf* bias, bf* expanded, int state_size, bool history, int* ws)
{
    constexpr int splits = nova_splits<M>;
    constexpr int width = 3072, chunks = width / 128;
    constexpr int pitch = ((chunks + splits - 1) / splits) * 128;
    constexpr int pair_words = 2 * 8 * 6;
    static_assert(splits * M * nova_columns <= PARTIALS_CAP && nova_tiles <= COUNTERS_CAP);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    // For two and three rows keep a tile's partitions adjacent. Four
    // rows run in multiple waves and benefit from traversing N first.
    const int part = M == 4 ? blockIdx.x / nova_tiles : blockIdx.x % splits;
    const int tile = M == 4 ? blockIdx.x % nova_tiles : blockIdx.x / splits;
    const int mat = tile / 12, nb = tile % 12;
    const int k0 = chunks * part / splits, k1 = chunks * (part + 1) / splits;
    const int stride = strides[mat], offset = offsets[mat];
    const half* left = (const half*) suh[sources[mat]];
    const half* right = (const half*) svh[mat] + nb * 128;
    const int row_words = (stride / 16) * (8 * 6);
    const uint32_t* codes = (const uint32_t*) trellis[mat] +
                            k0 * 8 * row_words + (nb * 4 + warp) * pair_words;

    extern __shared__ uint32_t smem[];
    float* a = (float*) smem;
    uint32_t* extra = smem + pitch * M;
    float sum[M], ia0[M], ia1[M], ib0[M], ib1[M];
    stage_input_had_m<M>(x, left, a, (float*) extra, width, k0, k1 - k0, pitch, warp, lane, sum);
    gemv_pair_accum_m<6, M, 4>(codes, row_words, a, pitch, extra + warp * D_PIPE * pair_words,
                                (k1 - k0) * 8, lane, ia0, ia1, ib0, ib1);

    float* partial = (float*) (ws + COUNTERS_CAP) + tile * 128;
    if ((lane & 3) == 0)
    {
        const int col = warp * 32 + (lane >> 2);
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            float* p = partial + (part * M + m) * nova_columns + col;
            const float aff = K_RESID * sum[m];
            p[0]  = fmaf(K_INV, ia0[m], aff);
            p[8]  = fmaf(K_INV, ia1[m], aff);
            p[16] = fmaf(K_INV, ib0[m], aff);
            p[24] = fmaf(K_INV, ib1[m], aff);
        }
        __threadfence();
    }
    __syncthreads();
    if (!__syncthreads_or(tid == 0 && atomicAdd(ws + tile, 1) == splits - 1)) return;

    // Read partitions in increasing order regardless of block completion order.
    #pragma unroll
    for (int m = 0; m < M; ++m)
    {
        float value = 0.f;
        #pragma unroll
        for (int s = 0; s < splits; ++s)
            value += __ldcg(partial + (s * M + m) * nova_columns + tid);
        a[m * 128 + tid] = value;
    }
    if (tid == 0) ws[tile] = 0;
    __syncthreads();

    // Z bypasses convolution. Q, K and V stay in shared memory until
    // each thread has all input rows for its channel's four-tap filter.
    if (offset < 0)
    {
        if (warp < M)
            store_had128_out<true>(a + warp * 128, right, (float*) output[mat] + warp * stride + nb * 128,
                                   lane * 4, lane);
        return;
    }
    if (warp < M)
    {
        float4* p = (float4*) (a + warp * 128) + lane;
        float4 v = *p;
        had128_reg(v.x, v.y, v.z, v.w, lane);
        const half* s = right + lane * 4;
        *p = make_float4(v.x * __half2float(s[0]), v.y * __half2float(s[1]),
                         v.z * __half2float(s[2]), v.w * __half2float(s[3]));
    }
    __syncthreads();
    nova_gdp_filter<M>(a + tid, 128, offset + nb * 128 + tid, state, slots,
                       weight, bias, expanded, state_size, history);
}
} // namespace exl3_gemv_fp32_ns

bool nova_qkvz_launch(
    const half* x, void* state, const int* slots,
    const uintptr_t* trellis, const uintptr_t* suh, const uintptr_t* svh,
    const uintptr_t* output, const int* strides, const int* sources, const int* offsets,
    const void* weight, const void* bias, void* expanded, int state_size, bool history,
    int rows, int device, cudaStream_t stream, Graph* graph)
{
    using namespace exl3_gemv_fp32_ns;
    if (rows < 2 || rows > 4 || !exl3_gemv_fp32_enabled()) return false;
    const auto* prop = at::cuda::getDeviceProperties(device);
    if (prop->major != 8 || prop->minor != 6) return false;
    void* native = select_mgemm_fp32_conv1d_kernel(6, rows);
    set_carveout(device, native);
    const int split = pick_ksplit_wave(device, native, 24, nova_tiles, 6, prop->multiProcessorCount,
                                       PARTIALS_CAP / (rows * nova_columns), rows);
    // A different split changes FP32 rounding. Keep the native implementation in that case.
    const int expected = rows == 2 ? nova_splits<2> : rows == 3 ? nova_splits<3> : nova_splits<4>;
    if (split != expected) return false;
    void* fn = rows == 2 ? (void*) nova_qkvz_kernel<2> :
               rows == 3 ? (void*) nova_qkvz_kernel<3> : (void*) nova_qkvz_kernel<4>;
    set_carveout(device, fn);
    const size_t smem = gemv_fp32_smem(CEIL_DIVIDE(24, split), 6, rows);
    int* ws = get_ws(device);
    void* args[] = {&x, &state, &slots, &trellis, &suh, &svh, &output, &strides, &sources, &offsets,
                    &weight, &bias, &expanded, &state_size, &history, &ws};
    cuda_check(cudaLaunchKernel(fn, dim3(nova_tiles * split), dim3(THREADS), args, smem, stream));
    if (graph)
    {
        graph->record_param(fn, GP_mgemm_A, 0);
        graph->record_param(fn, GP_conv1d_state, 1);
        graph->record_param(fn, GP_conv1d_slots, 2);
        graph->record_param(fn, GP_end, 0);
    }
    return true;
}
