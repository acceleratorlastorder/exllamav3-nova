#pragma once

#if !defined(USE_ROCM)

#include "exl3_gemm_splitk.cuh"

// A short M dimension fits in the eight columns of m16n8k16. Feed the
// decoded weight tile to the left operand, and two 8x8 input tiles to
// the right. Keep the original 128-K folds and the autotuned K partition.
namespace nova_splitk
{

template<int bits, int tile>
constexpr int smem_bytes()
{
    return 2 * 8 * 128 * sizeof(half) + 2 * 64 * tile * bits / 8;
}

template<int bits, bool fp32, int K, int splits, int tile = 128>
__global__ __launch_bounds__(tile, 512 / tile)
void short_splitk_kernel(EXL3_GEMM_ARGS)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    static_assert(tile == 128 || tile == 256);
    static_assert(bits == 3 || bits == 4 || bits == 6);
    static_assert(K % 128 == 0 && splits <= K / 128);
    static_assert(smem_bytes<bits, tile>() >= 8 * tile * sizeof(float));
    constexpr int row_i4 = tile / 16 * (bits * 2);
    constexpr int stage_i4 = row_i4 * 4;
    constexpr int chunks = K / 128;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slice = blockIdx.z;
    const int start = (chunks * slice) / splits;
    const int count = (chunks * (slice + 1)) / splits - start;
    const int col = blockIdx.x * tile;
    extern __shared__ uint4 storage[];
    int4* weights = reinterpret_cast<int4*>(storage + 2 * 8 * 16);

    // Keep two 64-K stages in flight. One stage covers four 16-K tiles.
    const int stride = size_n / 16 * (bits * 2);
    const int4* base = reinterpret_cast<const int4*>(B) + start * 8 * stride + blockIdx.x * row_i4;
    auto prefetch = [&](int step, int slot)
    {
        const int4* src = base + step * 4 * stride;
        #pragma unroll
        for (int i = 0; i < stage_i4; i += tile)
        {
            int index = i + tid;
            if (index < stage_i4)
                cp_async(weights + slot * stage_i4 + index, src + (index / row_i4) * stride + index % row_i4);
        }
        cp_async_fence();
    };

    const DqLaneMeta<bits, false> meta(lane);
    float sum[2][4] = {};
    prefetch(0, 0);
    #pragma unroll 2
    for (int c = 0; c < count; ++c)
    {
        const int offset = (start + c) * 128;
        uint4* a = storage + (c & 1) * 8 * 16;
        if (warp < 4)
        {
            const int row = 2 * warp + (lane >> 4);
            const int x = lane & 15;
            uint4 data = row < size_m ? reinterpret_cast<const uint4*>(A + row * K + offset)[x]
                                     : make_uint4(0, 0, 0, 0);
            data = had_mul_u4_h2(data, reinterpret_cast<const uint4*>(suh + offset)[x]);
            a[row * 16 + (x ^ row)] = had_mma_128_tile(data, had_sylvester_mma_ps_128<true>(lane),
                had_sylvester_mma_ps_128<false>(lane), 0.088388347648f * 4.0f);
        }

        FragC_h accum[2] = {};
        #pragma unroll
        for (int slot = 0; slot < 2; ++slot)
        {
            cp_async_wait<0>();
            __syncthreads();
            if (slot == 0 || c + 1 < count)
                prefetch(c * 2 + slot + 1, 1 - slot);

            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int row = lane & 7;
                const int x = slot * 8 + 2 * j + ((lane >> 3) & 1);
                const uint32_t address = (uint32_t)__cvta_generic_to_shared(a + row * 16 + (x ^ row));
                FragB rhs;
                auto r = reinterpret_cast<uint32_t*>(&rhs);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(r[0]), "=r"(r[1]) : "r"(address));

                #pragma unroll
                for (int n = 0; n < 2; ++n)
                {
                    const int idx = slot * stage_i4 + j * row_i4 + (2 * warp + n) * (bits * 2);
                    FragB first, second;
                    dq_dispatch_pre<bits, 2, false>(reinterpret_cast<const uint32_t*>(weights + idx),
                                                    meta, first, second);
                    FragA lhs;
                    lhs[0] = first[0]; lhs[1] = second[0];
                    lhs[2] = first[1]; lhs[3] = second[1];
                    ptx_mma_m16n8k16(lhs, rhs, accum[n]);
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n)
        {
            float2 lo = __half22float2(accum[n][0]);
            float2 hi = __half22float2(accum[n][1]);
            sum[n][0] += lo.x; sum[n][1] += lo.y;
            sum[n][2] += hi.x; sum[n][3] += hi.y;
        }
    }

    // Undo the transpose into the same row-major FP32 partials as Split-K.
    __syncthreads();
    float* rows = reinterpret_cast<float*>(storage);
    #pragma unroll
    for (int n = 0; n < 2; ++n)
    {
        int i = (lane & 3) * 2 * tile + warp * 32 + n * 16 + (lane >> 2);
        rows[i] = sum[n][0];
        rows[i + tile] = sum[n][1];
        rows[i + 8] = sum[n][2];
        rows[i + tile + 8] = sum[n][3];
    }
    __syncthreads();

    if constexpr (splits > 1)
    {
        const int length = size_m * tile / 4;
        float4* partials = reinterpret_cast<float4*>(locks + EXL3_SLOT_OFFSET) + blockIdx.x * splits * length;
        float4* local = reinterpret_cast<float4*>(rows);
        for (int i = tid; i < length; i += tile)
            __stcg(partials + slice * length + i, local[i]);
        // Publish all writers through one device-scope release per block.
        // The acquire on the last arrival observes the preceding releases.
        __syncthreads();
        __shared__ int last;
        if (tid == 0)
        {
            cuda::atomic_ref<int, cuda::thread_scope_device> counter(locks[blockIdx.x]);
            last = counter.fetch_add(1, cuda::memory_order_acq_rel) == splits - 1;
            if (last) counter.store(0, cuda::memory_order_relaxed);
        }
        __syncthreads();
        if (!last) return;
        for (int i = tid; i < length; i += tile)
        {
            // Match the ordinary Split-K reduction even when a different
            // block arrives last. Only the source of its own slice differs.
            const float4 own = local[i];
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int s = 0; s < splits; ++s)
            {
                float4 v = own;
                if (s != slice) v = __ldcg(partials + s * length + i);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            local[i] = acc;
        }
    }

    // Each lane reads exactly the float4 it reduced above.
    constexpr int columns = tile / 128;
    for (int w = warp; w < size_m * columns; w += tile / 32)
    {
        int row = w / columns;
        int x = (w % columns) * 128;
        int dest = row * size_n + col + x;
        const float* src = rows + row * tile + x;
        const half* scales = svh + col + x;
        if constexpr (fp32)
            had_ff_r_128_inner<false, true>(src, reinterpret_cast<float*>(C) + dest, scales, 0.088388347648f);
        else
            had_fh_r_128_inner<false, true>(src, reinterpret_cast<half*>(C) + dest, scales, 0.088388347648f);
    }
#endif
}

struct Launch
{
    fp_exl3_gemm_kernel kernel;
    int smem;
};

template<int bits, bool fp32, int K, int splits, int tile = 128>
inline Launch select()
{
    return {short_splitk_kernel<bits, fp32, K, splits, tile>, smem_bytes<bits, tile>()};
}

// Preserve the tuner's partition and the partial-buffer bound. Other
// layouts, tile choices and split counts keep the selected kernel.
inline Launch choose(int m, int k, int n, int bits, bool fp32, int cb, bool half_k,
                     int tag, int threads, int tiles, int splits)
{
    if (m < 2 || m > 5 || cb != 2 || half_k ||
        (threads != 128 && threads != 256) || n % threads || n / threads != tiles)
        return {};

    if (tag == 101 && threads == 128)
    {
        if (bits == 3 && !fp32 && k == 3072 && n == 262144 && splits == 1)
            return select<3, false, 3072, 1>();
        if (bits == 4 && !fp32 && k == 3072)
        {
            if (n == 4096 && splits == 5) return select<4, false, 3072, 5>();
            if (n == 12288 && splits == 2) return select<4, false, 3072, 2>();
            if (n == 12288 && splits == 3) return select<4, false, 3072, 3>();
        }
        if (bits == 4 && fp32 && n == 3072)
        {
            if (k == 4096 && splits == 8) return select<4, true, 4096, 8>();
            if (k == 4096 && splits == 10) return select<4, true, 4096, 10>();
            if (k == 12288 && splits == 11) return select<4, true, 12288, 11>();
            if (k == 12288 && splits == 13) return select<4, true, 12288, 13>();
        }
        if (bits == 6 && fp32 && n == 3072)
        {
            if (k == 768 && splits == 3) return select<6, true, 768, 3>();
            if (k == 1536 && splits == 3) return select<6, true, 1536, 3>();
            if (k == 1536 && splits == 6) return select<6, true, 1536, 6>();
            if (k == 4096 && splits == 10) return select<6, true, 4096, 10>();
        }
    }
    if (tag == 103 && threads == 256)
    {
        if (bits == 4 && !fp32 && k == 3072 && n == 12288 && splits == 3)
            return select<4, false, 3072, 3, 256>();
        if (bits == 6 && fp32 && n == 3072)
        {
            if (k == 768 && splits == 6) return select<6, true, 768, 6, 256>();
            if (k == 1536 && splits == 6) return select<6, true, 1536, 6, 256>();
            if (k == 4096 && splits == 12) return select<6, true, 4096, 12, 256>();
            if (k == 4096 && splits == 13) return select<6, true, 4096, 13, 256>();
        }
    }
    return {};
}

} // namespace nova_splitk
#endif
