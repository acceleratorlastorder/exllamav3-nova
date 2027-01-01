#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include "det_gemm.cuh"
#include "reduction.cuh"

// Shared by the main extension and the SM86 companion for legacy wheels.
#define MAX_NUM_EXPERTS 512

// Deterministic (FMA-only exp, correctly rounded division): the selection scores must agree
// bit for bit across tensor-parallel ranks of different architectures
__device__ __forceinline__
float sigmoid_stable_hf(float xf)
{
    float ez = exp_det(-fabsf(xf));
    float base = __fdiv_rn(ez, __fadd_rn(1.0f, ez));
    return (xf >= 0.0f) ? 1.0f - base : base;
}

// Score activations for the nogroup top-k kernels. Both are strictly increasing, so sorting
// by the raw logit when there is no selection bias remains valid for either
#define ROUTING_ACT_SIGMOID 0
#define ROUTING_ACT_SQRTSP 1

template <int ACT>
__device__ __forceinline__
float routing_act(float xf)
{
    if constexpr (ACT == ROUTING_ACT_SQRTSP)
    {
        // sqrt(softplus(x)), matching torch F.softplus(beta = 1, threshold = 20)
        return __fsqrt_rn(softplus_det(xf));
    }
    else
        return sigmoid_stable_hf(xf);
}


__device__ __forceinline__
void warp_reduce_best_f32(float& key, float& payload, int& idx)
{
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(USE_ROCM)
        // Monotonic unsigned encoding of the float key, hardware max-reduce, then fetch the
        // winner's values from the lowest tied lane
        unsigned int ku = __float_as_uint(key);
        ku = (ku & 0x80000000u) ? ~ku : (ku | 0x80000000u);
        unsigned int m = __reduce_max_sync(0xffffffffu, ku);
        int src = __ffs(__ballot_sync(0xffffffffu, ku == m)) - 1;
        key = __shfl_sync(0xffffffffu, key, src);
        payload = __shfl_sync(0xffffffffu, payload, src);
        idx = __shfl_sync(0xffffffffu, idx, src);
    #else
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other_key = __shfl_down_sync(0xffffffffu, key, offset);
            float other_payload = __shfl_down_sync(0xffffffffu, payload, offset);
            int other_idx = __shfl_down_sync(0xffffffffu, idx, offset);
            if (other_key > key)
            {
                key = other_key;
                payload = other_payload;
                idx = other_idx;
            }
        }

        key = __shfl_sync(0xffffffffu, key, 0);
        payload = __shfl_sync(0xffffffffu, payload, 0);
        idx = __shfl_sync(0xffffffffu, idx, 0);
    #endif
}


// Top-K selection by one warp over num_candidates (<= MAX_NUM_EXPERTS) keys in shared memory.
// Each lane keeps its strided share of the keys in registers (at most MAX_NUM_EXPERTS / 32),
// every round picks the lane-local best, the warp reduces the round's winner and the owning
// lane retires it. Lane k ends up holding the round-k winner (payload, position). Ties: lowest
// position within a lane, lowest lane across the warp. One pass of K rounds replaces the
// per-warp pre-selection plus multi-warp merge stages: each stage cost K block-wide rounds, and
// for K > 16 a stage that keeps K of every 32 candidates could not shrink the field at all
__device__ __forceinline__
void warp_topk_shared
(
    const float* sh_key,
    const float* sh_payload,
    const int num_candidates,
    const int K,
    float& out_payload,
    int& out_idx
)
{
    constexpr int MAXC = MAX_NUM_EXPERTS / 32;
    int lane_id = threadIdx.x % 32;
    float ck[MAXC];
    #pragma unroll
    for (int j = 0; j < MAXC; ++j)
    {
        int pos = lane_id + 32 * j;
        ck[j] = pos < num_candidates ? sh_key[pos] : -1.0e30f;
    }
    out_payload = 0.0f;
    out_idx = -1;
    for (int k = 0; k < K; ++k)
    {
        float best_key = -1.0e30f;
        int best_j = -1;
        #pragma unroll
        for (int j = 0; j < MAXC; ++j)
            if (ck[j] > best_key) { best_key = ck[j]; best_j = j; }
        int my_pos = best_j >= 0 ? lane_id + 32 * best_j : -1;
        float best_payload = my_pos >= 0 ? (sh_payload ? sh_payload[my_pos] : best_key) : 0.0f;
        int best_idx = my_pos;
        warp_reduce_best_f32(best_key, best_payload, best_idx);
        if (my_pos >= 0 && my_pos == best_idx)
        {
            // Retire the winner (unrolled select: no dynamic register indexing)
            #pragma unroll
            for (int j = 0; j < MAXC; ++j)
                if (j == best_j) ck[j] = -1.0e30f;
        }
        if (lane_id == k)
        {
            out_payload = best_payload;
            out_idx = best_idx;
        }
    }
}

// Group-limited DS3 routing (DeepSeek-V3 noaux_tc, Ling 3.x): selection keys use logits or
// activated scores plus the expert bias, each group of E / n_group experts scores as the sum of its two
// best keys, the topk_group best groups stay eligible and the final top-K runs over them. The
// mixing weights are the activations without the bias, normalized over the selection. Logits
// arrive in fp32: with hundreds of experts the selection margins sit below fp16 resolution, so
// the router projection is kept in fp32 for this path (routing_gemv_f32 for single rows).
// One block per row, one thread per expert; warp w scores groups w, w + warps, ...
template <int ACT, bool LOGIT_BIAS = false>
__launch_bounds__(MAX_NUM_EXPERTS)
__global__ void routing_ds3_group_topk_kernel
(
    const float* __restrict__ scores,
    const float* __restrict__ bias,
    int64_t* __restrict__ topk_indices,
    half* __restrict__ topk_weights,
    const float scaling_factor,
    const int num_experts,
    const int K,
    const int n_group,
    const int topk_group
)
{
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int num_warps = blockDim.x / 32;
    bool mask = t < num_experts;
    const int group_size = num_experts / n_group;

    scores += num_experts * row;
    topk_indices += K * row;
    topk_weights += K * row;

    extern __shared__ unsigned char sh[];
    float* sh_key = reinterpret_cast<float*>(sh);
    float* sh_payload = sh_key + num_experts;
    float* sh_gscore = sh_payload + num_experts;
    int* sh_gsel = reinterpret_cast<int*>(sh_gscore + n_group);

    if (mask)
    {
        float logit = scores[t];
        float act = routing_act<ACT>(logit);
        float key = LOGIT_BIAS ? logit : act;
        sh_key[t] = bias ? key + bias[t] : key;
        sh_payload[t] = act;
    }
    if (t < n_group) sh_gsel[t] = 0;
    __syncthreads();

    // Group scores: top-2 sum over the group's keys, one warp per group (a group of one expert
    // scores as that expert alone)
    for (int g = warp_id; g < n_group; g += num_warps)
    {
        const float* gk = sh_key + g * group_size;
        float b1 = -1.0e30f, b2 = -1.0e30f;
        for (int j = lane_id; j < group_size; j += 32)
        {
            float v = gk[j];
            if (v > b1) { b2 = b1; b1 = v; }
            else if (v > b2) { b2 = v; }
        }
        // Merge lanes: the warp maximum, then the maximum of what remains
        float m1 = b1;
        for (int offset = 16; offset > 0; offset >>= 1)
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, offset));
        // The lane holding m1 (lowest lane on ties) drops it and offers its second best
        unsigned int holders = __ballot_sync(0xffffffffu, b1 == m1);
        int holder = __ffs(holders) - 1;
        float rest = (lane_id == holder) ? b2 : b1;
        float m2 = rest;
        for (int offset = 16; offset > 0; offset >>= 1)
            m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, offset));
        if (lane_id == 0)
            sh_gscore[g] = m1 + (m2 > -1.0e29f ? m2 : 0.0f);
    }
    __syncthreads();

    // Keep the topk_group best groups (lowest index on ties, like the expert selection)
    if (warp_id == 0)
    {
        for (int k = 0; k < topk_group; ++k)
        {
            float best = -1.0e30f;
            int best_g = -1;
            for (int g = lane_id; g < n_group; g += 32)
            {
                float v = sh_gsel[g] ? -1.0e30f : sh_gscore[g];
                if (v > best) { best = v; best_g = g; }
            }
            float dummy = 0.0f;
            warp_reduce_best_f32(best, dummy, best_g);
            if (lane_id == 0 && best_g >= 0) sh_gsel[best_g] = 1;
            __syncwarp();
        }
    }
    __syncthreads();

    if (mask && !sh_gsel[t / group_size])
        sh_key[t] = -1.0e30f;
    __syncthreads();

    if (warp_id == 0)
    {
        float o;
        int out_idx;
        warp_topk_shared(sh_key, sh_payload, num_experts, K, o, out_idx);
        float sum = warp_reduce_sum_first_k(o, K) + 1e-20f;
        if (lane_id < K)
        {
            topk_indices[lane_id] = (int64_t) out_idx;
            topk_weights[lane_id] = __float2half_rn(o * scaling_factor / sum);
        }
    }
}
