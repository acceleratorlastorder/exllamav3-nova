#pragma once

#include <cuda_bf16.h>

namespace {
using bf = __nv_bfloat16;

// One thread owns one channel of the causal window. Emit the three GDP
// steps directly, including the two leading zero queries at every token.
template<int rows>
__device__ __forceinline__ void nova_gdp_filter(
    const float* data, int stride, int d, bf* state, const int* slots,
    const bf* weight, const bf* bias, bf* out, int state_size, bool history)
{
    constexpr int raw = 16896, step = 7680;
    const int slot = slots[0];
    bf* h = state + ((size_t) slot * raw + d) * state_size;
    const float b = bias ? __bfloat162float(bias[d]) : 0.f;
    float w[4], vals[4 + rows];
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
    // With history keep the suffix of [old four, new rows] at the right
    // edge, so rollback to any accepted prefix sees the same state.
    if (history)
    {
        #pragma unroll
        for (int i = 0; i < 4 + rows; ++i)
            if (state_size >= 4 + rows - i) h[state_size - 4 - rows + i] = __float2bfloat16_rn(vals[i]);
    }
    else
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = __float2bfloat16_rn(vals[rows + i]);
    }
}
} // namespace
